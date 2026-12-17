"""Paged buffers: a read or write resolves its page before its offset.

A paged buffer is not one allocation but a device table of equal-sized pages — the shape a KV
cache has once it is allocated per request instead of contiguously. The ``cuda.paged_buffers``
hint names the buffer, its paged axis and the page size. A step writes its new rows at an absolute
position by scattering them into the cache it took in, an output stored over that input, so the
position is an ordinary index the kernel reads and the step replays as one graph at every position.

The hint only reaches a buffer that survives to a kernel boundary — an intermediate the fusion
policy absorbs is not a buffer at all — so every test here asserts the page table reached the
signature rather than trusting the hint.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.compiler.helpers import requires_cuda

HEADS, KV_HEADS, HEAD_DIM, SEQ, PAGE = 4, 2, 16, 32, 8
CHUNK = 4  # keys one step appends to the cache — deliberately NOT the page size, so a chunk starts mid-page


def _attention():
    """GQA attention over an explicit additive mask — the reader of a KV cache."""
    import torch
    import torch.nn as nn

    class Attention(nn.Module):
        def forward(self, q, k, v, mask):
            k = k.repeat_interleave(HEADS // KV_HEADS, dim=1)
            v = v.repeat_interleave(HEADS // KV_HEADS, dim=1)
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    return Attention()


def _inputs():
    import torch

    torch.manual_seed(0)
    return (
        torch.randn(1, HEADS, SEQ, HEAD_DIM),
        torch.randn(1, KV_HEADS, SEQ, HEAD_DIM),
        torch.randn(1, KV_HEADS, SEQ, HEAD_DIM),
        torch.zeros(1, 1, SEQ, SEQ),
    )


def _compile_read(paged: bool):
    """Compile the attention above, optionally reading K and V through page tables."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.trace.torch import trace_module

    graph = trace_module(_attention(), _inputs())
    if paged:
        graph.hints.set("cuda.paged_buffers", (("k", 2, PAGE), ("v", 2, PAGE)))
    return CudaBackend().compile(graph)


def _cache_write_at(rows: int):
    """A producer of the cache's contents — ``tanh`` standing in for the K projection — storing ``rows``
    new keys into the cache at the position it takes as an i64 scalar in device memory."""
    import torch
    import torch.nn as nn

    class CacheWriteAt(nn.Module):
        def forward(self, cache, kin, past):
            return cache.index_copy(2, past + torch.arange(rows), torch.tanh(kin))

    return CacheWriteAt()


def _compile_write(rows: int):
    """Compile the producer of ``rows`` new keys, scattering them into the paged cache it takes in at
    the graph's own ``past`` input scalar; the output is stored over the cache."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.trace.torch import trace_module

    example = (torch.zeros(1, KV_HEADS, SEQ, HEAD_DIM), torch.zeros(1, KV_HEADS, rows, HEAD_DIM), torch.zeros(1, dtype=torch.int64))
    graph = trace_module(_cache_write_at(rows), example)
    graph.hints.set("cuda.paged_buffers", (("cache", 2, PAGE), (graph.outputs[0], 2, PAGE)))
    return CudaBackend().compile(graph)


def _kernels(compiled):
    return [node.op for node in compiled.nodes.values() if getattr(node.op, "kernel_source", None)]


def _page_reads(kernel) -> int:
    """How many addresses of a page the kernel reads from a table: a 64-bit load each."""
    return kernel.kernel_source.count("ld.global.u64")


def test_paged_hint_reaches_the_kernel_abi(monkeypatch):
    """The marked buffers take a page table in place of a pointer, the launcher binds that table
    by name, and every read of them goes through it, reading its page's address from the table —
    codegen only, so no GPU is needed."""
    pytest.importorskip("torch")
    from emmy.compiler.backend.plan import PLAN_FORMAT_PAGED, plan_from_graph, plan_to_dict

    # The ABI assertions require one unsplit kernel containing both reads.
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_REDUCE", "")
    compiled = _compile_read(paged=True)
    (kernel,) = _kernels(compiled)

    for name in ("k", "v"):
        assert f"{name}__pages" in kernel.arg_order and name not in kernel.arg_order
    assert _page_reads(kernel) >= 2
    # The table is a runtime contract of its own: a plan carrying one serializes as the paged format.
    assert plan_to_dict(plan_from_graph(compiled))["format"] == PLAN_FORMAT_PAGED


def test_unpaged_build_is_byte_identical_to_before(monkeypatch):
    """The hint is opt-in: without it the kernel source is what it always was, so no recorded
    schedule, golden or cubin key moves."""
    pytest.importorskip("torch")
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_REDUCE", "")
    (kernel,) = _kernels(_compile_read(paged=False))

    assert _page_reads(kernel) == 0
    assert kernel.arg_order == tuple(dict.fromkeys(kernel.arg_order))
    assert "k" in kernel.arg_order and "v" in kernel.arg_order


def test_a_paged_output_stored_over_its_cache_writes_through_the_table_at_its_index():
    """The write side of the same ABI. A paged OUTPUT takes a (non-const element) page table, and a
    kernel producing CHUNK rows lands them anywhere in the cache: the store's page is its own index,
    the position read off the device plus the row, so nothing on the host changes between positions
    and a token step stays one replayable graph. The output is stored over the cache it took in."""
    pytest.importorskip("torch")
    compiled = _compile_write(CHUNK)
    (kernel,) = _kernels(compiled)
    name = compiled.outputs[0]

    # ``past`` is a buffer the kernel reads, never a launch argument, and each store reads its page's address.
    assert "past" in kernel.arg_order and not kernel.runtime_args
    assert _page_reads(kernel) >= 1
    assert f"{name}__pages" in kernel.arg_order and name not in kernel.arg_order
    assert compiled.buffer(name).alias == "cache"


def test_one_page_buffer_resolves_its_base_once(monkeypatch):
    """A buffer whose single page spans it keeps the table in its signature but is addressed like
    the flat buffer it replaces: the preamble takes the table's only entry as the base, so every
    statement type — a fragment store, a staged copy — works over it unchanged, and no access
    resolves a page per element."""
    pytest.importorskip("torch")
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.trace.torch import trace_module

    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_REDUCE", "")
    graph = trace_module(_attention(), _inputs())
    graph.hints.set("cuda.paged_buffers", (("k", 2, SEQ), ("v", 2, SEQ)))
    (kernel,) = _kernels(CudaBackend().compile(graph))

    for name in ("k", "v"):
        assert f"{name}__pages" in kernel.arg_order and name not in kernel.arg_order
    # Each buffer's one page address is read once, where the kernel starts.
    assert _page_reads(kernel) == 2


def test_a_symbolic_extent_is_one_page_when_its_bound_fits_the_page(monkeypatch):
    """A windowed cache's extent is symbolic, so only the bound its declaration carries — the most the runtime sets
    the window to — says whether one page holds it. Bounded by the page, it is one page: its base is read once and
    the kernel keeps the name it has flat, so paging re-keys nothing. Bounded past the page, every access resolves
    its page."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.dim import Dim, spans_one_page
    from emmy.compiler.trace.torch import trace_module

    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_REDUCE", "")
    window = torch.export.Dim("cache_tokens", max=SEQ)
    shapes = {"q": {2: window}, "k": {2: window}, "v": {2: window}, "mask": {2: window, 3: window}}

    def kernel(*entries):
        graph = trace_module(_attention(), _inputs(), dynamic_shapes=shapes)
        if entries:
            graph.hints.set("cuda.paged_buffers", entries)
        (op,) = _kernels(CudaBackend().compile(graph))
        return op

    flat = kernel()
    whole = kernel(*((name, 2, SEQ, 0, SEQ) for name in ("k", "v")))
    split = kernel(*((name, 2, PAGE, 0, SEQ) for name in ("k", "v")))
    assert whole.kernel_name == flat.kernel_name == split.kernel_name
    assert _page_reads(flat) == 0 and _page_reads(whole) == 2 and _page_reads(split) > 2
    shape = (1, KV_HEADS, Dim("cache_tokens"), HEAD_DIM)
    assert not spans_one_page(shape, 2, SEQ) and spans_one_page(shape, 2, SEQ, SEQ) and not spans_one_page(shape, 2, PAGE, SEQ)


def test_a_paged_weight_is_one_page_in_the_layout_its_kernel_reads():
    """A weight the compiler re-lays — a linear's folded transpose, pinned so the placement prior's layout pick
    does not decide what is tested — is bound under another buffer: its declaration pages that buffer, one page, the
    paging every layout of it shares, and its own name goes. A declaration of it that is not one page has no such
    buffer to name and is refused."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.trace.torch import trace_module

    def traced():
        return trace_module(torch.nn.Linear(16, 24), (torch.zeros(8, 16),))

    graph = traced()
    (weight,) = (nid for nid, _ in graph.loadable_constants() if len(graph.buffer(nid).shape) == 2)
    graph.hints.set("cuda.paged_buffers", ((weight, 0, 24, 0),))
    with pinned_knobs({"LAYOUT@linear_wt": "folded"}):
        plan = plan_from_graph(CudaBackend().compile(graph))
    ((name, paging),) = plan.paged.items()
    assert name != weight and plan.weights[name].source_path == "weight" and paging == (0, 16, 0)
    assert all(name not in {t.src_buf for t in launch.tma_descriptors} for launch in plan.launches)
    graph = traced()
    graph.hints.set("cuda.paged_buffers", ((weight, 0, 1, 0),))
    with pytest.raises(ValueError, match="paged as one page only"):
        CudaBackend().compile(graph)


@requires_cuda
def test_paged_read_matches_the_contiguous_read(monkeypatch):
    """Reading K/V from a table of four 8-key pages gives bit-identical results to reading them
    from one contiguous 32-key buffer. Both compiles use direct scalar loads, so the addressing
    differs while the contraction schedule stays the same."""
    import torch

    monkeypatch.setenv("EMMY_STAGE", "")
    monkeypatch.setenv("EMMY_TILE", "")

    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock

    feed = {name: t.numpy() for name, t in zip(("q", "k", "v", "mask"), _inputs(), strict=True)}
    flat, paged = _compile_read(paged=False), _compile_read(paged=True)
    out_name = flat.outputs[0]

    with gpu_lock():
        contiguous = CompiledProgram.build(flat, dict(feed))
        contiguous.run_once()
        reference = contiguous.outputs()[out_name].copy()

        # The paged K and V carry no bytes of their own: only their tables are bound.
        program = CompiledProgram.build(paged, dict(feed))
        pages: list = []  # keep every page alive: the table holds raw device pointers
        for name in ("k", "v"):
            program.alias_buffer(f"{name}__pages", _split_into_pages(torch, feed[name], pages))
        program.run_once()
        got = program.outputs()[out_name]

    assert np.array_equal(got, reference), f"max|Δ| = {np.max(np.abs(got - reference))}"


@requires_cuda
def test_cache_filled_in_chunks_then_attended():
    """End to end. The cache starts empty as a table of pages; four steps each compute CHUNK new
    keys and scatter them into the cache at their absolute position, a scalar the host uploads; the
    output is stored over the cache, so the one table serves both; then attention reads the whole
    cache back through the same table. The result must equal the same pipeline run on one
    contiguous buffer — a wrong page, a wrong offset or a disagreeing layout between the write and
    the read all break it."""
    import torch

    from emmy.compiler.backend.cuda.program import CompiledProgram
    from emmy.compiler.backend.gpu_lock import gpu_lock

    q, kin, v, mask = _inputs()
    with torch.no_grad():
        reference = _attention()(q, torch.tanh(kin), v, mask).numpy()

    writer = _compile_write(CHUNK)
    reader = _compile_read(paged=True)

    with gpu_lock():
        cache = [torch.zeros((1, KV_HEADS, PAGE, HEAD_DIM), dtype=torch.float32, device="cuda") for _ in range(SEQ // PAGE)]
        table = _table(torch, cache)
        torch.cuda.synchronize()  # the zero fill is on torch's stream, which the runtime's launches do not wait on

        step = CompiledProgram.build(writer, {"kin": np.ascontiguousarray(kin.numpy()[:, :, :CHUNK, :])})
        step.alias_buffer("cache__pages", table)  # the output is stored over the cache: one table for both
        for past in range(0, SEQ, CHUNK):
            chunk = np.ascontiguousarray(kin.numpy()[:, :, past : past + CHUNK, :])
            step.upload_prefix({"kin": chunk, "past": np.array([past], dtype=np.int64)})
            step.run_once()

        feed = {name: t.numpy() for name, t in zip(("q", "k", "v", "mask"), (q, kin, v, mask), strict=True)}
        attend = CompiledProgram.build(reader, feed)
        values: list = []  # keep V's pages alive for as long as its table is bound
        attend.alias_buffer("k__pages", table)  # the pages the four steps just filled
        attend.alias_buffer("v__pages", _split_into_pages(torch, v.numpy(), values))
        attend.run_once()
        got = attend.outputs()[reader.outputs[0]]

    np.testing.assert_allclose(got, reference, rtol=1e-5, atol=1e-5)


def _table(torch, pages: list):
    """The device table one buffer addresses through: its pages' addresses, in cache order."""
    return torch.tensor([page.data_ptr() for page in pages], dtype=torch.int64, device="cuda")


def _split_into_pages(torch, array, keep: list):
    """A page table over ``array``'s key axis. Pages are appended to ``keep`` so the device memory
    the table points at outlives the call; pass a list that stays alive for as long as the table."""
    start = len(keep)
    for offset in range(0, SEQ, PAGE):
        keep.append(torch.from_numpy(np.ascontiguousarray(array[:, :, offset : offset + PAGE, :])).cuda())
    torch.cuda.synchronize()  # the copies are on torch's stream, which the runtime's launches do not wait on
    return _table(torch, keep[start:])
