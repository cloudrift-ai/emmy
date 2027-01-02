"""The Hopper warp-group GEMM's K loop and store.

Under ``STAGE`` ``/p2`` a ``wgmma`` drain leaves each chunk's group running while the next one is
issued: it waits for all but one group, and the ring slot the running group reads is refilled one
chunk later, past the barrier after the next chunk's issue. ``/p1`` waits every chunk out. At the
end, four adjacent accumulator cells are stored as one 16-byte row per lane, the quad trading its
column pairs through shuffles. Source shape on any machine; the answer on an H100.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from emmy.commands.trace import graph_from_code
from emmy.compiler.backend.cuda import ptxas
from emmy.compiler.backend.cuda.backend import CudaBackend
from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.expression import Literal
from emmy.compiler.ir.kernel.ir import Cond, CpAsyncCopy, CpAsyncWait, MbarrierArrive, RegStore, Sync, WgmmaCommit, WgmmaMma, WgmmaWait
from emmy.compiler.ir.stmt import Body, Loop
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, requires_cuda, requires_hopper, statements

_N128 = "wgmma_m64n128k16_f16_f32/f1x16/k4"
_HOPPER = Context.from_target((9, 0))


def _code(n: int, k: int, epilogue: str = "") -> str:
    mm = f"torch.matmul(torch.randn((256, {k}), dtype=torch.float16), torch.randn(({k}, {n}), dtype=torch.float16))"
    return f"{epilogue}({mm})" if epilogue else mm


def _compile(code: str, pins: dict, ctx: Context):
    graph = graph_from_code(code)[0]
    with pinned_knobs({"RASTER": "gm8", "REDUCE": "", **pins}):
        return graph, Pipeline.build(CUDA_PASSES).run(graph, ctx=ctx)


def _kernel(code: str, pins: dict):
    graph = graph_from_code(code)[0]
    with pinned_knobs({"RASTER": "gm8", "REDUCE": "", **pins}):
        compiled, kernels = compile_with_kernels(graph, ctx=_HOPPER)
    (kernel,) = kernels.values()
    return compiled, kernel


def _chunk_loops(kernel, extent: int = 1024) -> list[Loop]:
    """The K chunk loops: ``extent`` in steps of a 64-wide chunk (the consumer's, and a producer band's own)."""
    return [loop for loop in statements(kernel, Loop) if loop.axis.extent == Dim(extent) and loop.step == Literal(64, "int")]


def _bodies(kernel) -> list[list]:
    """The statement lists of ``kernel``, each scope's own."""
    return [list(body) for stmt in kernel.body.iter() for body in stmt.nested()]


def _waits(stmts) -> list[int]:
    """The ``wgmma`` group waits among ``stmts``, nested ones included, by how many groups each leaves running."""
    return [wait.group for wait in Body(tuple(stmts)).iter() if isinstance(wait, WgmmaWait)]


def test_p2_keeps_one_group_in_flight_and_refills_past_the_barrier() -> None:
    _, kernel = _kernel(_code(256, 1024), {"WORK": "w4x1", "TILE": _N128, "STAGE": "d4/smem-async/p2"})
    (chunk,) = _chunk_loops(kernel, 960)
    loop = list(chunk.body)
    (drain,) = [i for i, stmt in enumerate(loop) if _waits([stmt])]
    assert _waits(loop) == [1], "every chunk but the last waits for all groups but its own"
    barrier = next(i for i in range(drain, len(loop)) if isinstance(loop[i], Sync))
    (refill,) = [i for i, stmt in enumerate(loop) if Body((stmt,)).iter_of_type(CpAsyncCopy)]
    assert drain < barrier < refill, "the refill waits for the barrier"
    assert str(loop[refill].cond) == f"{chunk.axis.name} + 192 < 1024", "no chunk past the last is fetched"
    assert [wait.group for wait in loop if isinstance(wait, CpAsyncWait)] == [2], "one fewer chunk in flight at the wait (four slots)"


@pytest.mark.parametrize("work", ["w8x1", "w4x1+p1"])
def test_the_wait_for_all_groups_closes_the_last_chunk_behind_the_loop(work: str) -> None:
    _, kernel = _kernel(_code(256, 1024, "torch.relu"), {"WORK": work, "TILE": _N128, "STAGE": "d4/smem-tma/p2"})
    (block,) = [body for body in _bodies(kernel) if any(isinstance(stmt, WgmmaMma) for stmt in body) and _waits(body)[-1] == 0]
    products = [i for i, stmt in enumerate(block) if isinstance(stmt, WgmmaMma)]
    (wait,) = [i for i, stmt in enumerate(block) if isinstance(stmt, WgmmaWait)]
    assert len(products) == 4 and isinstance(block[products[-1] + 1], WgmmaCommit) and wait == products[-1] + 2
    held = [stmt for stmt in statements(kernel) if isinstance(stmt, (WgmmaMma, WgmmaWait, RegStore))]
    assert [stmt.group for stmt in held if isinstance(stmt, WgmmaWait)] == [1, 0]
    assert all(isinstance(stmt, RegStore) for stmt in held[held.index(block[wait]) + 1 :]), "nothing but the store follows"


@pytest.mark.parametrize("work", ["w8x1", "w4x1+p1"])
def test_ptxas_overlaps_the_groups_and_reads_them_waited_out(work: str) -> None:
    """The two faults of ptxas a wait for all groups in another place met: it waited for all of them in every round, or
    it read the accumulator ahead of the wait (``_stage._last_round``)."""
    if ptxas.ptxas_path() is None or not (disassembler := Path(ptxas.ptxas_path()).with_name("nvdisasm")).exists():
        pytest.skip("needs ptxas and nvdisasm")
    compiled, _ = _kernel(_code(256, 1024, "torch.relu"), {"WORK": work, "TILE": _N128, "STAGE": "d4/smem-tma/p2"})
    (kernel,) = [node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    cubin = ptxas.compile_to_cubin(kernel.kernel_source, kernel.kernel_name)
    text = subprocess.run([disassembler, "-c", cubin], check=True, capture_output=True, text=True).stdout.splitlines()
    products = [i for i, line in enumerate(text) if "HGMMA" in line]
    waits = [(i, int(group, 16)) for i, line in enumerate(text) for group in re.findall(r"WARPGROUP\.DEPBAR\.LE gsb0, (0x\d+)", line)]
    assert [group for _, group in waits] == [1, 0]
    ((one, _), (every, _)) = waits
    assert products[3] < one < products[4] and products[-1] < every
    first = int(re.search(r"HGMMA\S* R(\d+)", text[products[0]])[1])
    states = {f"R{first + at}" for at in range(64)}
    reads = [i for i, line in enumerate(text) if "HGMMA" not in line and states & set(re.findall(r"\bR\d+", line.partition(",")[2]))]
    assert reads and min(reads) > every


def test_p1_waits_every_chunk_out() -> None:
    _, kernel = _kernel(_code(256, 1024), {"WORK": "w4x1", "TILE": _N128, "STAGE": "d4/smem-async"})
    (chunk,) = _chunk_loops(kernel)
    loop = list(chunk.body)
    assert 1 not in _waits(loop)
    refill = next(i for i, stmt in enumerate(loop) if isinstance(stmt, CpAsyncCopy))
    assert refill < next(i for i, stmt in enumerate(loop) if _waits([stmt]) == [0]), "the refill leads the chunk"


def test_the_producer_band_releases_the_previous_slot_under_p2() -> None:
    _compiled, kernel = _kernel(_code(256, 1024), {"WORK": "w4x1+p1", "TILE": _N128, "STAGE": "d4/smem-tma/p2"})
    assert 1 in _waits(statements(kernel))
    # The release waits for a previous slot: from the second chunk on.
    (release,) = [
        guard
        for guard in statements(kernel, Cond)
        if any(isinstance(stmt, MbarrierArrive) and stmt.mbar == "_mbar_empty" for stmt in guard.body)
    ]
    (arrive,) = release.body
    (consumer,) = [loop for loop in _chunk_loops(kernel, 960) if release in loop.body]
    chunk = consumer.axis.name
    first_thread = dict.fromkeys(release.cond.free_vars(), 0)
    assert [bool(release.cond.eval({**first_thread, chunk: 64 * at})) for at in range(6)] == [at >= 1 for at in range(6)], release.cond
    assert [arrive.slot.eval({chunk: 64 * at}) for at in range(6)] == [(at + 3) % 4 for at in range(6)], arrive.slot


def test_four_cells_store_as_one_run() -> None:
    _compiled, kernel = _kernel(_code(256, 256, "torch.relu"), {"WORK": "w4x1", "TILE": _N128, "STAGE": "d2/smem-tma"})
    (grid,) = kernel.body
    stores = [stmt for stmt in grid.body if isinstance(stmt, RegStore)]
    assert [len(store.run) for store in stores] == [3] * (16 // 4), "the sixteen cells store as runs of four"


@requires_cuda
@requires_hopper
@pytest.mark.parametrize(
    ("n", "k", "pins", "epilogue"),
    [
        (256, 1024, {"WORK": "w4x1", "TILE": _N128, "STAGE": "d4/smem-async/p2"}, ""),
        (256, 1024, {"WORK": "w4x1", "TILE": _N128, "STAGE": "d8/smem-tma/p2"}, ""),
        (256, 192, {"WORK": "w4x1+p1", "TILE": _N128, "STAGE": "d2/smem-tma/p2"}, ""),
        (256, 1024, {"WORK": "w8x1", "TILE": _N128, "STAGE": "d4/smem-tma/p2"}, "torch.relu"),
        (256, 1024, {"WORK": "w4x1+p1", "TILE": _N128, "STAGE": "d4/smem-tma/p2"}, ""),
    ],
)
def test_the_warp_group_gemm_computes_the_right_answer(n: int, k: int, pins: dict, epilogue: str) -> None:
    graph, compiled = _compile(_code(n, k, epilogue), pins, Context.probe())
    rng = np.random.default_rng(0)
    a = rng.standard_normal((256, k)).astype(np.float16)
    b = rng.standard_normal((k, n)).astype(np.float16)
    result = CudaBackend().run(compiled, input_data=dict(zip(graph.inputs, (a, b), strict=True)))[0]
    (out,) = graph.outputs
    expected = a.astype(np.float32) @ b.astype(np.float32)
    if epilogue:
        expected = np.maximum(expected, 0)
    np.testing.assert_allclose(result.outputs[out].astype(np.float32), expected, rtol=2e-2, atol=5e-1)


@pytest.mark.parametrize(
    ("dtype", "m", "epilogue"),
    [("float16", 256, ""), ("bfloat16", 256, ""), ("float16", 256, "torch.relu"), ("float16", 250, "")],
)
def test_a_planned_row_is_written_as_one_store(dtype: str, m: int, epilogue: str) -> None:
    """The sixteen cells of a tile are eight stores a lane, four cells of a row in each: 16 bytes. Where the output ends
    inside a tile, a store past its rows is not made, and nothing but the store is left out. The columns never end
    inside one: no copy feeds such a tile."""
    tile = _N128.replace("f16_f32", "bf16_f32") if dtype == "bfloat16" else _N128
    code = _code(256, 1024, epilogue).replace("float16", dtype).replace("(256, 1024)", f"({m}, 1024)")
    compiled, _ = _kernel(code, {"WORK": "w4x1", "TILE": tile, "STAGE": "d4/smem-tma"})
    (kernel,) = [node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    assert re.findall(r"\bst\.global\S*", kernel.kernel_source) == ["st.global.v4.b32"] * 8
    # A bound skips the store alone: every lane takes part in the exchange ahead of it.
    guarded = re.findall(r"@!%p\d+ bra (L\d+);\n\tst\.global[^\n]*\n\1:", kernel.kernel_source)
    assert len(guarded) == (0 if m == 256 else 4), "a warp's first eight rows are always inside 250"
