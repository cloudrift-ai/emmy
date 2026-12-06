"""The fused-edge e2e coverage — a producer fused into its matmul consumer, ONE kernel.

Black-box (the rebuild's recovery contract): build the graph, compile through ``CudaBackend``,
assert the kernel count + accuracy vs a numpy reference. One combinatorial test covers the MAP
producer × tier matrix (``f(x, …) @ w`` — the demoted-cone shapes a real model emits before a
linear); the MONOID producer (RMSNorm → Linear) is the one special case (its staged-shared-row
structural pin lives with ``test_fused_prologue_compiles_in_budget``).

The **warp tier** engages under a warp ``TILE`` pin: the demoted cone nodifies to a computed-A
bilinear ``Fold`` (the demoted warp option) and the producer COMPUTE-FILLS the A slab the
``ldmatrix`` drain reads (the mma tier's ``sync`` transport). The MONOID (rmsnorm) cone is
recognize-nodified (``010_recognize``'s ``bind_prologue_contraction`` merge): its statistic reduce
rides the A cone as a per-row prologue (``sync_stat_fill``), the warp rows are real fork siblings
of the coop ``Map`` form (exercised unpinned below), and a masked / symbolic M clamp-reads.
"""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler import dtype as _dt
from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.frontend.ir import LinearOp, MatmulOp, ReshapeOp, RmsNormOp, SdpaOp, TransposeOp
from emmy.compiler.ir.kernel.ir import CpAsyncCopy, LdmatrixLoad, MbarrierWait, MmaSyncPtx, TmaLoad
from emmy.compiler.ir.stmt import Load, Loop, Write
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from tests.compiler.helpers import compile_with_kernels, requires_cuda, requires_sm, requires_sm90, statements


def _mma(kernels) -> bool:
    """Whether a kernel of ``kernels`` (the kernels of a compile, or one) holds a tensor-core product."""
    return bool(statements(kernels, MmaSyncPtx))


F16 = _dt.get("f16")
_M, _K, _N = 32, 64, 32  # M != K so the row / col broadcasts are unambiguous

# The site-local TILE value + the ONE worker inventory its unit widths read off (the step-7
# split — a TILE value never spells a worker token): one warp, tile 32x16, bk 32 — an exact
# cover of the 32x64x32 shape.
_WARP_TILE = "mma_m16n8k16_f16_f32/f2x2/k2"
_WARP_WORK = "w1x1"


@requires_sm(8)
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("stage", ["d1/smem", "d2/smem"])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("columns", [13, 16])
def test_interleaved_weight_channels_use_gathers_before_mma(stage, channels, columns):
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.expression import placeholder
    from emmy.compiler.ir.tensor.ir import IndexMapOp, IndexSource
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (32, 64), F16), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (64, 2 * columns), F16), node_id="b")
    for channel in range(channels):
        name = f"b{channel}"
        graph.add_node(
            IndexMapOp(
                out_shape=(64, columns), sources=(IndexSource(input_idx=0, coord_map=(placeholder(0), placeholder(1) * 2 + channel)),)
            ),
            ["b"],
            Tensor(name, (64, columns), F16),
            node_id=name,
        )
        graph.add_node(MatmulOp(), ["a", name], Tensor(f"out{channel}", (32, columns), F16), node_id=f"out{channel}")
    if channels == 2:
        graph.add_node(ElementwiseOp(op="multiply"), ["out0", "out1"], Tensor("out", (32, columns), F16), node_id="out")
    graph.inputs, graph.outputs = ["a", "b"], ["out" if channels == 2 else "out0"]
    backend = CudaBackend()
    with pinned_knobs({"PLACE": "fuse", "TILE": _WARP_TILE, "WORK": _WARP_WORK, "STAGE": stage, "REDUCE": ""}):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    copied = [copy.smem for copy in statements(kernels, CpAsyncCopy) if copy.smem.startswith("_b")]
    assert not copied, "a contiguous byte copy cannot gather alternate weight columns"
    rng = np.random.default_rng(0)
    arrays = {name: (rng.standard_normal(shape) * 0.1).astype(np.float16) for name, shape in (("a", (32, 64)), ("b", (64, 2 * columns)))}
    actual = backend.run(compiled, input_data=arrays)[0].outputs
    projections = [arrays["a"].astype(np.float32) @ arrays["b"][:, channel::2].astype(np.float32) for channel in range(channels)]
    expected = projections[0] if channels == 1 else projections[0] * projections[1]
    np.testing.assert_allclose(actual[graph.outputs[0]], expected, rtol=2e-3, atol=1e-3)


def _pin_warp(monkeypatch) -> None:
    """Pin the one-warp mma tier — the TILE value at its site, the warps in WORK."""
    from emmy.compiler.backend.cuda.device import compute_capability  # noqa: PLC0415

    tile = "mma_m8n8k4_f16_f32/f4x2/k8" if compute_capability() == (7, 0) else _WARP_TILE
    monkeypatch.setenv("EMMY_TILE", tile)
    monkeypatch.setenv("EMMY_WORK", _WARP_WORK)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _producer_graph(kind: str) -> tuple[Graph, tuple[str, ...]]:
    """The producer subgraph writing the ``xn`` intermediate — its op(s) + extra inputs."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (_M, _K), F16), node_id="x")
    if kind == "relu":
        g.add_node(ElementwiseOp("relu"), ["x"], Tensor("xn", (_M, _K), F16), node_id="xn")
        return g, ("x",)
    if kind == "sigmoid":
        g.add_node(ElementwiseOp("sigmoid"), ["x"], Tensor("xn", (_M, _K), F16), node_id="xn")
        return g, ("x",)
    if kind == "multiply":
        g.add_node(InputOp(), [], Tensor("y", (_M, _K), F16), node_id="y")
        g.add_node(ElementwiseOp("multiply"), ["x", "y"], Tensor("xn", (_M, _K), F16), node_id="xn")
        return g, ("x", "y")
    if kind == "broadcast":
        # ``xn[m,k] = x[m,k] · rs[m] · cs[k]`` — a row and a col broadcast, the rmsnorm
        # scale-application shape.
        g.add_node(InputOp(), [], Tensor("rs", (_M, 1), F16), node_id="rs")
        g.add_node(InputOp(), [], Tensor("cs", (1, _K), F16), node_id="cs")
        g.add_node(ElementwiseOp("multiply"), ["x", "rs"], Tensor("t", (_M, _K), F16), node_id="t")
        g.add_node(ElementwiseOp("multiply"), ["t", "cs"], Tensor("xn", (_M, _K), F16), node_id="xn")
        return g, ("x", "rs", "cs")
    raise ValueError(kind)


_PRODUCER_REFS = {
    "relu": lambda i: np.maximum(i["x"], 0),
    "sigmoid": lambda i: _sigmoid(i["x"]),
    "multiply": lambda i: i["x"] * i["y"],
    "broadcast": lambda i: i["x"] * i["rs"] * i["cs"],
}


def _compile_run(g: Graph, ins: dict):
    """Compile and run ``g``: ``(output, compiled graph, its kernels)``, the kernels as Kernel IR by node id."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    compiled, kernels = compile_with_kernels(g)
    got = list(CudaBackend().run(compiled, input_data=ins)[0].outputs.values())[0]
    return np.asarray(got), compiled, kernels


@requires_cuda
@pytest.mark.parametrize("producer", list(_PRODUCER_REFS))
@pytest.mark.parametrize("tier", ["scalar", "warp"])
def test_fused_map_matmul(tier, producer, monkeypatch):
    """``f(x, …) @ w`` computes in **one** kernel matching numpy — the MAP producer fused into the
    matmul, no gmem round-trip for the ``xn`` intermediate. Covers unary (relu / sigmoid),
    multi-input (multiply), and broadcast-operand (``x·rs[m]·cs[k]``) producers on the scalar tier;
    the ``warp`` cells additionally demand the ``mma.sync`` tier (the compute-filled A slab;
    the broadcast cell is xfailed — its producer recognizes as a flat un-annotated ``Map``)."""
    if tier == "warp":
        _pin_warp(monkeypatch)
    g, extra = _producer_graph(producer)
    g.add_node(InputOp(), [], Tensor("w", (_K, _N), F16), node_id="w")
    g.add_node(MatmulOp(), ["xn", "w"], Tensor("o", (_M, _N), F16), node_id="o")
    g.inputs, g.outputs = [*extra, "w"], ["o"]

    rng = np.random.default_rng(0)
    ins = {nid: (rng.standard_normal(tuple(d.as_static() for d in g.nodes[nid].output.shape)) * 0.3).astype(np.float16) for nid in g.inputs}
    got, compiled, kernels = _compile_run(g, ins)
    # The invariant is that the producer cone is FUSED — no kernel's parameter list carries a
    # materialized intermediate: neither the graph's own ``xn`` buffer nor a cut workspace
    # (``020_cut_edge``'s ``<out>__cone`` / ``<out>__stat`` — a cut realization materializes the
    # cone under those names, so a name-anchored ``xn`` check alone would miss it). Kernel COUNT
    # is not the invariant: a stat-free cone binds as a computed-A bilinear ``Fold``, which
    # legitimately offers split-K REDUCE rows, and a chosen one emits a ``__partial`` + finalize
    # pair that still carries the cone inline.
    sigs = [compiled.nodes[nid].op.arg_order for nid in kernels]
    leaked = [m for m in ("xn", "__cone", "__stat") if any(m in name for sig in sigs for name in sig)]
    assert not leaked, f"{producer}/{tier}: the cone round-tripped through gmem ({leaked}): {sigs}"
    if tier == "warp":
        assert _mma(kernels), f"{producer}/warp: the pinned warp tier must engage on the fused matmul"
    f32 = {k: v.astype(np.float32) for k, v in ins.items()}
    ref = _PRODUCER_REFS[producer](f32) @ f32["w"]
    np.testing.assert_allclose(got.reshape(_M, _N).astype(np.float32), ref, atol=0.1, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("tier", ["scalar", pytest.param("warp", marks=requires_sm(8))])
def test_fused_rmsnorm_linear(tier, monkeypatch):
    """The **MONOID** producer fuses: ``rmsnorm(x)·nw @ wg`` computes in one kernel matching a
    numpy reference (whether the linear's N axis rides the grid or a tail sweep is the schedule's
    choice — the staged-shared-row structural pin lives with `test_fused_prologue_compiles_in_budget`,
    whose shape keeps the sweep in-tail). The ``warp`` cell demands the mma tier on the fused
    matmul — the recognize-nodified computed-A bilinear ``Fold`` (the statistic prologue rides the
    A cone, run once per tile row by the sync stat fill)."""
    if tier == "warp":
        _pin_warp(monkeypatch)
    # Pin the serial fold in BOTH cells: the computed-A form offers redundant-statistic split-K
    # siblings on this decode-M shape, and this test pins the ONE-kernel fused form. The scalar
    # cell is an unpinned greedy compile, so without the pin the device's evidence may steer it
    # to a (legal) 2-kernel split row (seen on sm_89). The split form has its own test
    # (test_fused_cone_splitk_matches_reference); the free pick, test_fused_rmsnorm_linear_unpinned.
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_REDUCE", "")
    S, H, inter = 32, 1024, 3072
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, S, H), F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("nw", (H,), F16), node_id="nw")
    g.add_node(InputOp(), [], Tensor("wg", (inter, H), F16), node_id="wg")
    g.add_node(RmsNormOp(eps=1e-6), ["x", "nw"], Tensor("xn", (1, S, H), F16), node_id="xn")
    g.add_node(LinearOp(), ["xn", "wg"], Tensor("o", (1, S, inter), F16), node_id="o")
    g.inputs, g.outputs = ["x", "nw", "wg"], ["o"]

    rng = np.random.default_rng(0)
    ins = {
        "x": (rng.standard_normal((1, S, H)) * 0.3).astype(np.float16),
        "nw": (rng.standard_normal((H,)) * 0.3).astype(np.float16),
        "wg": (rng.standard_normal((inter, H)) * 0.1).astype(np.float16),
    }
    got, _, kernels = _compile_run(g, ins)
    assert len(kernels) == 1, f"the fused norm→linear must be ONE kernel, got {len(kernels)}"
    if tier == "warp":
        assert _mma(kernels), "warp: the pinned mma tier must engage on the fused matmul"
    x, nw, wg = (ins[k].astype(np.float32) for k in ("x", "nw", "wg"))
    rms = x[0] * (1.0 / np.sqrt((x[0] ** 2).mean(axis=-1, keepdims=True) + 1e-6)) * nw
    # The fp16 fused-prologue path carries a few % relative error on large elements (cooperative
    # rms-scale reduce + fp16 matmul accumulate at K=1024) — rtol=0.1 catches a regression without
    # flaking; atol absorbs near-zero elements where relative error is meaningless.
    np.testing.assert_allclose(got.reshape(S, inter).astype(np.float32), rms @ wg.T, atol=0.5, rtol=0.1)


def _rmsnorm_linear_graph(S, H: int, inter: int) -> Graph:
    """``rmsnorm(x)·nw @ wg`` — ``S`` is an int (static) or a ``Dim`` (symbolic seq)."""
    Sd = S if isinstance(S, Dim) else S
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, Sd, H), F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("nw", (H,), F16), node_id="nw")
    g.add_node(InputOp(), [], Tensor("wg", (inter, H), F16), node_id="wg")
    g.add_node(RmsNormOp(eps=1e-6), ["x", "nw"], Tensor("xn", (1, Sd, H), F16), node_id="xn")
    g.add_node(LinearOp(), ["xn", "wg"], Tensor("o", (1, Sd, inter), F16), node_id="o")
    g.inputs, g.outputs = ["x", "nw", "wg"], ["o"]
    return g


def _rmsnorm_linear_check(g: Graph, S: int, H: int, inter: int, *, want_mma: bool, kernels: tuple = (1,)) -> None:
    rng = np.random.default_rng(0)
    ins = {
        "x": (rng.standard_normal((1, S, H)) * 0.3).astype(np.float16),
        "nw": (rng.standard_normal((H,)) * 0.3).astype(np.float16),
        "wg": (rng.standard_normal((inter, H)) * 0.1).astype(np.float16),
    }
    got, _, lowered = _compile_run(g, ins)
    assert len(lowered) in kernels, f"the fused norm→linear must be {kernels} kernel(s), got {len(lowered)}"
    if want_mma:
        assert _mma(lowered), "the pinned mma tier must engage on the fused matmul"
    x, nw, wg = (ins[k].astype(np.float32) for k in ("x", "nw", "wg"))
    rms = x[0] * (1.0 / np.sqrt((x[0] ** 2).mean(axis=-1, keepdims=True) + 1e-6)) * nw
    np.testing.assert_allclose(got.reshape(S, inter).astype(np.float32), rms @ wg.T, atol=0.5, rtol=0.1)


@requires_cuda
@pytest.mark.parametrize(
    ("tile", "work"),
    [
        ("mma_m16n8k16_f16_f32/f2x4/k4", "w2x4"),  # bk 64 elems + tile_n 128 → both slabs B128
        ("mma_m16n8k16_f16_f32/f2x2/k2", "w2x2"),  # bk 32 elems + tile_n 32 → both slabs B64
    ],
)
@requires_sm(8)
def test_fused_sync_fill_slab_swizzle(tile, work, monkeypatch):
    """The sync compute-fill's slab swizzle round-trips — fill-side ``Write`` XOR = drain-side
    ``ldmatrix`` XOR, at both derived modes (B64 / B128). Regression for the silent fill-side
    drop (a pass reconstructing ``Write`` without ``swizzle`` left the fill row-major under a
    swizzled drain — a scrambled A tile whose matmul output still PASSED the runner's loose
    accuracy tolerance, caught only by this rtol). The structural assert pins that the fill
    actually swizzles — a future silent drop fails loudly here instead of shipping garbage.
    The B128 cell also pins ``RASTER`` on the fused-cone grid (a computed-A kernel's output is
    the same static 2-D block-tile grid, and the grouped launch order is its B-re-streaming
    fix); with one M block-tile the grouped order is the flat one, and the decode says so."""
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_TILE", tile)
    monkeypatch.setenv("EMMY_WORK", work)
    monkeypatch.setenv("EMMY_REDUCE", "")  # serial fold — the swizzle inspection needs the ONE fused kernel
    if tile.endswith("k4"):
        monkeypatch.setenv("EMMY_RASTER", "gn8")
    S, H, inter = 64, 1024, 3072
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, S, H), F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("nw", (H,), F16), node_id="nw")
    g.add_node(InputOp(), [], Tensor("wg", (inter, H), F16), node_id="wg")
    g.add_node(RmsNormOp(eps=1e-6), ["x", "nw"], Tensor("xn", (1, S, H), F16), node_id="xn")
    g.add_node(LinearOp(), ["xn", "wg"], Tensor("o", (1, S, inter), F16), node_id="o")
    g.inputs, g.outputs = ["x", "nw", "wg"], ["o"]
    rng = np.random.default_rng(0)
    ins = {
        "x": (rng.standard_normal((1, S, H)) * 0.3).astype(np.float16),
        "nw": (rng.standard_normal((H,)) * 0.3).astype(np.float16),
        "wg": (rng.standard_normal((inter, H)) * 0.1).astype(np.float16),
    }
    got, _, kernels = _compile_run(g, ins)
    assert len(kernels) == 1 and _mma(kernels)
    fills = [write for write in statements(kernels, Write) if write.swizzle != "NONE"]
    assert fills, "the sync compute-fill must swizzle its slabs (fill-side Write XOR)"
    x, nw, wg = (ins[k].astype(np.float32) for k in ("x", "nw", "wg"))
    rms = x[0] * (1.0 / np.sqrt((x[0] ** 2).mean(axis=-1, keepdims=True) + 1e-6)) * nw
    np.testing.assert_allclose(got.reshape(S, inter).astype(np.float32), rms @ wg.T, atol=0.5, rtol=0.1)


def _normalized_operand(graph: Graph) -> str:
    """The ``PLACE`` key of the linear's normalized operand in ``graph``'s one kernel: the seam whose subroutine reads
    the norm's weight."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams  # noqa: PLC0415

    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph.copy(), ctx=Context.probe(), db=None)
    (root,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    (operand,) = [seam for seam in cuttable_seams(root.op.with_io(lifted, root)) if seam.target is not None and "nw" in seam.target.buffers]
    return operand.spelling


@requires_cuda
@pytest.mark.parametrize(("rows", "named"), ((1, True), (8, False)))
def test_place_cone_cut_splits_norm_from_linear_and_matches_reference(rows, named, monkeypatch):
    """The placement cut of the normalized operand covers both decode M=1, the seam named by its subroutine, and a
    regular norm→linear tile, under the bare pin that cuts the root-most seam."""
    from emmy import config  # noqa: PLC0415

    hidden, intermediate = 64, 64
    graph = _rmsnorm_linear_graph(rows, hidden, intermediate)
    monkeypatch.setenv(config.knob_var(_normalized_operand(graph) if named else "PLACE"), "cut")
    monkeypatch.setenv("EMMY_REDUCE", "")
    _rmsnorm_linear_check(graph, rows, hidden, intermediate, want_mma=False, kernels=(2,))


@requires_cuda
@requires_sm90
@pytest.mark.parametrize("runtime_s", [31, 130])
def test_fused_rmsnorm_linear_symbolic_m(runtime_s, monkeypatch):
    """The MONOID warp fused edge over a **symbolic seq axis** — ONE masked-M mma kernel deployed
    at the hint and run at off-hint sizes straddling the 64-row tile (31 under, 130 over + tail):
    the sync compute-fill / stat-prologue σ clamp the overhanging rows and the ``RegStore`` guard
    discards their store."""
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_TILE", "mma_m16n8k16_f16_f32/f2x2/k2")  # tile 64×32 — every runtime S is masked
    monkeypatch.setenv("EMMY_WORK", "w2x2")
    monkeypatch.setenv("EMMY_REDUCE", "")  # serial fold — the ONE-masked-kernel contract is what's under test
    H, inter = 256, 512
    g = _rmsnorm_linear_graph(Dim("seq_len", hint=64), H, inter)
    _rmsnorm_linear_check(g, runtime_s, H, inter, want_mma=True)


@requires_cuda
def test_fused_rmsnorm_linear_unpinned():
    """UNPINNED greedy on the fused norm→linear: the merged fork (coop ``Map`` rows + the
    computed-A bilinear fold's warp rows) lowers and matches numpy whichever row the prior picks —
    the fork-integrity e2e (runs on any CUDA device). Which row wins is not this test's business:
    the pick may be a serial or cooperative ``Map`` row, a warp row, the 1-kernel fused form or a
    2-kernel redundant-statistic split, or a 3-kernel placement-cut plus split; every one is a
    legal fork member on this decode-M shape and must lower accurately."""
    S, H, inter = 32, 256, 512
    _rmsnorm_linear_check(_rmsnorm_linear_graph(S, H, inter), S, H, inter, want_mma=False, kernels=(1, 2, 3))


@requires_cuda
@requires_sm90
@pytest.mark.parametrize("runtime_s", [31, 130])
def test_fused_gate_up_swiglu_symbolic_m(runtime_s, monkeypatch):
    """The MULTI-FOLD (product-monoid) fused edge — ``swiglu(rmsnorm(x)·nw @ Wg, rmsnorm(x)·nw @
    Wu)`` in ONE mma kernel: the two folds share the compute-filled A slab (one ldmatrix'd A
    fragment feeding per-fold B slabs / C fragments) and the SwiGLU combine rides the store's
    fragment epilogue; the seq axis is symbolic with a masked M tail (31 under / 130 over the
    64-row tile)."""
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_TILE", "mma_m16n8k16_f16_f32/f2x2/k2")
    monkeypatch.setenv("EMMY_WORK", "w2x2")
    monkeypatch.setenv("EMMY_REDUCE", "")  # serial fold — ONE masked kernel is the contract; the split form has its own test
    S, H, inter = runtime_s, 256, 512
    Sd = Dim("seq_len", hint=64)
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, Sd, H), F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("nw", (H,), F16), node_id="nw")
    g.add_node(InputOp(), [], Tensor("wg", (inter, H), F16), node_id="wg")
    g.add_node(InputOp(), [], Tensor("wu", (inter, H), F16), node_id="wu")
    g.add_node(RmsNormOp(eps=1e-6), ["x", "nw"], Tensor("xn", (1, Sd, H), F16), node_id="xn")
    g.add_node(LinearOp(), ["xn", "wg"], Tensor("gate", (1, Sd, inter), F16), node_id="gate")
    g.add_node(LinearOp(), ["xn", "wu"], Tensor("up", (1, Sd, inter), F16), node_id="up")
    g.add_node(ElementwiseOp("silu"), ["gate"], Tensor("sg", (1, Sd, inter), F16), node_id="sg")
    g.add_node(ElementwiseOp("multiply"), ["sg", "up"], Tensor("o", (1, Sd, inter), F16), node_id="o")
    g.inputs, g.outputs = ["x", "nw", "wg", "wu"], ["o"]

    rng = np.random.default_rng(0)
    ins = {
        "x": (rng.standard_normal((1, S, H)) * 0.3).astype(np.float16),
        "nw": (rng.standard_normal((H,)) * 0.3).astype(np.float16),
        "wg": (rng.standard_normal((inter, H)) * 0.1).astype(np.float16),
        "wu": (rng.standard_normal((inter, H)) * 0.1).astype(np.float16),
    }
    got, _, kernels = _compile_run(g, ins)
    assert len(kernels) == 1, f"the fused gate/up edge must be ONE kernel, got {len(kernels)}"
    assert _mma(kernels), "the pinned mma tier must engage on the multi-fold contraction"
    x, nw, wg, wu = (ins[k].astype(np.float32) for k in ("x", "nw", "wg", "wu"))
    rms = x[0] * (1.0 / np.sqrt((x[0] ** 2).mean(axis=-1, keepdims=True) + 1e-6)) * nw
    gate, up = rms @ wg.T, rms @ wu.T
    ref = gate * _sigmoid(gate) * up
    np.testing.assert_allclose(got.reshape(S, inter).astype(np.float32), ref, atol=0.5, rtol=0.1)


@requires_cuda
@pytest.mark.parametrize("tier", ["scalar", pytest.param("warp", marks=requires_sm(8))])
def test_mixed_dtype_matmul_demotes_a_to_mma(tier, monkeypatch):
    """An **f32-A × f16-B** matmul — the erased-downcast signature (torch cannot execute a mixed
    matmul, so the model itself rounded A; the tracer maps ``to``/``type_as`` to pass-throughs,
    e.g. Gemma's ``self._norm(x.float()).type_as(x)`` feeding every f16-weight projection) —
    reaches the mma tier through the demoting cone wrap: the sync
    compute-fill converts the f32 value on the slab store, since the copy transports move raw
    bytes and cannot. The scalar cell pins nothing and just checks the mixed kernel still
    compiles and matches; both compare against the f16-rounded-A reference."""
    if tier == "warp":
        _pin_warp(monkeypatch)
    F32 = _dt.get("f32")
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (_M, _K), F32), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (_K, _N), F16), node_id="w")
    g.add_node(MatmulOp(), ["x", "w"], Tensor("o", (_M, _N), F16), node_id="o")
    g.inputs, g.outputs = ["x", "w"], ["o"]

    rng = np.random.default_rng(0)
    ins = {
        "x": (rng.standard_normal((_M, _K)) * 0.3).astype(np.float32),
        "w": (rng.standard_normal((_K, _N)) * 0.3).astype(np.float16),
    }
    got, _, kernels = _compile_run(g, ins)
    if tier == "warp":
        assert _mma(kernels), "the mixed-dtype matmul must engage the mma tier via the demoting sync fill"
    ref = ins["x"].astype(np.float16).astype(np.float32) @ ins["w"].astype(np.float32)
    np.testing.assert_allclose(got.reshape(_M, _N).astype(np.float32), ref, atol=0.1, rtol=2e-2)


@requires_sm(8)
def test_sdpa_consumer_projection_reaches_mma(monkeypatch):
    """The attention output projection — ``linear(reshape(transpose(sdpa(q, k, v))))`` over a
    **symbolic seq axis, causal**: gemma's o_proj composition — must reach the mma tier under a
    warp ``TILE`` pin. The flash rewrite splices a REBUILT projection op into the graph mid-batch;
    a later match applying against the swapped op used to read ``_seed_io_placeholders``'
    ``(f32, ())`` stubs (``Match.is_alive`` snapshots node identity and cannot see an op swap), so
    the warp atom gate refused the all-f16 contraction and the deploy fell to a scalar tile — 16x its
    own measured mma rows on the gemma-4-12B layer. ``Candidate.try_rewrite``'s apply-time
    ``populate_io`` refresh restores the graph-true dtypes; this pins it."""
    _pin_warp(monkeypatch)
    B, H, S, D = 1, 4, 64, 64
    NO = 96  # projection out-features
    Sd = Dim("seq_len", hint=S)
    g = Graph()
    for name in ("q", "k", "v"):
        g.add_node(InputOp(), [], Tensor(name, (B, H, Sd, D), F16), node_id=name)
    g.add_node(InputOp(), [], Tensor("wo", (NO, H * D), F16), node_id="wo")
    g.add_node(SdpaOp(is_causal=True), ["q", "k", "v"], Tensor("att", (B, H, Sd, D), F16), node_id="att")
    g.add_node(TransposeOp(axes=(1, 2)), ["att"], Tensor("attt", (B, Sd, H, D), F16), node_id="attt")
    g.add_node(ReshapeOp(shape=(B, Sd, H * D)), ["attt"], Tensor("attr", (B, Sd, H * D), F16), node_id="attr")
    g.add_node(LinearOp(has_bias=False), ["attr", "wo"], Tensor("o", (B, Sd, NO), F16), node_id="o")
    g.inputs, g.outputs = ["q", "k", "v", "wo"], ["o"]

    rng = np.random.default_rng(0)
    ins = {n: (rng.standard_normal((B, H, S, D)) * 0.3).astype(np.float16) for n in ("q", "k", "v")}
    ins["wo"] = (rng.standard_normal((NO, H * D)) * 0.1).astype(np.float16)
    got, _, kernels = _compile_run(g, ins)
    proj = [kernel for kernel in kernels.values() if "wo" in kernel.inputs]
    assert proj, "no kernel references the projection weight"
    assert any(_mma(kernel) for kernel in proj), "the sdpa-consumer projection must honor the warp TILE pin (the placeholder-I/O offer gap)"
    q, k, v, wo = (ins[n].astype(np.float32) for n in ("q", "k", "v", "wo"))
    scores = (q[0] @ np.swapaxes(k[0], -1, -2)) / np.sqrt(D)
    scores += np.triu(np.full((S, S), -np.inf, dtype=np.float32), k=1)  # causal mask
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    att = p @ v[0]  # (H, S, D)
    ref = np.transpose(att, (1, 0, 2)).reshape(S, H * D) @ wo.T
    np.testing.assert_allclose(got.reshape(S, NO).astype(np.float32), ref, atol=0.5, rtol=0.1)


@requires_cuda
@pytest.mark.parametrize("stage", ["d1/smem", "d2/smem", pytest.param("d2/smem-tma", marks=requires_sm90)])
@requires_sm(8)
def test_fused_cone_splitk_matches_reference(stage, monkeypatch):
    """Redundant-statistic split-K on a computed-A (norm→linear) cone: the contraction K is
    sliced across CTAs (``REDUCE=g4k``) while the k-invariant stat prologue stays FULL-ROW in
    every partition (each recomputes it), and the deferred finalize sums the partials before
    the projection — the output must match the fp32 reference. Parametrized over both sync
    depths (``d1`` + the asymmetric B-only prefetch ring ``d2``), and the ``d2`` ring with its
    weight on TMA, whose box origin has to carry the partition's K offset. The decode-M shape
    class (M=32) is where this split pays: the un-split cone grid starves the SMs."""
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_TILE", "mma_m16n8k16_f16_f32/f2x2/k2")
    monkeypatch.setenv("EMMY_WORK", "w1x4")
    monkeypatch.setenv("EMMY_REDUCE", "g4k")
    monkeypatch.setenv("EMMY_STAGE", stage)
    S, H, inter = 32, 1024, 3072
    # CANONICAL-B matmul (w shaped (H, inter)) rather than the transposed-B linear: a
    # transposed B clamps the sync ring back to d1 (nothing async to overlap), so the d2
    # cell would silently re-test d1. The real decode twins bake weights as constants
    # (the transpose folds), so canonical-B is the shape class the ring actually serves.
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, S, H), _dt.F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("nw", (H,), _dt.F16), node_id="nw")
    g.add_node(InputOp(), [], Tensor("wg", (H, inter), _dt.F16), node_id="wg")
    g.add_node(RmsNormOp(eps=1e-6), ["x", "nw"], Tensor("xn", (1, S, H), _dt.F16), node_id="xn")
    g.add_node(MatmulOp(), ["xn", "wg"], Tensor("o", (1, S, inter), _dt.F16), node_id="o")
    g.inputs, g.outputs = ["x", "nw", "wg"], ["o"]
    rng = np.random.default_rng(0)
    ins = {
        "x": (rng.standard_normal((1, S, H)) * 0.3).astype(np.float16),
        "nw": (rng.standard_normal((H,)) * 0.3).astype(np.float16),
        "wg": (rng.standard_normal((H, inter)) * 0.1).astype(np.float16),
    }
    got, _, kernels = _compile_run(g, ins)
    assert len(kernels) == 2, f"split-K must produce partial + finalize, got {len(kernels)} kernel(s)"
    assert _mma(kernels), "the mma tier must engage on the split partial"
    if stage == "d2/smem":
        assert statements(kernels, CpAsyncCopy), "the d2 B-only prefetch ring must issue cp.async on the canonical-B slab"
    if stage == "d2/smem-tma":
        assert statements(kernels, TmaLoad), "the weight must ride the TMA ring beside the fill"
    x, nw, wg = (ins[k].astype(np.float32) for k in ("x", "nw", "wg"))
    rms = x[0] * (1.0 / np.sqrt((x[0] ** 2).mean(axis=-1, keepdims=True) + 1e-6)) * nw
    np.testing.assert_allclose(got.reshape(S, inter).astype(np.float32), rms @ wg, atol=0.5, rtol=0.1)


# --- TMA weight copies beside the compute fill -------------------------------------------------


_TMA_TILE = ("mma_m16n8k16_f16_f32/f2x2/k2", "w1x1")  # one warp: a 32 x 16 tile, a 32-element K chunk
_TMA_N = 64


def _computed_a_channels_graph(m: int, k: int, channels: int) -> Graph:
    """``relu(x) @ w0``, or ``(relu(x) @ w0) * (relu(x) @ w1)`` — the computed activation shared by
    one or two stored weight channels, the shape of a fused gate/up projection."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (m, k), F16), node_id="x")
    g.add_node(ElementwiseOp("relu"), ["x"], Tensor("xn", (m, k), F16), node_id="xn")
    for c in range(channels):
        g.add_node(InputOp(), [], Tensor(f"w{c}", (k, _TMA_N), F16), node_id=f"w{c}")
        g.add_node(MatmulOp(), ["xn", f"w{c}"], Tensor(f"p{c}", (m, _TMA_N), F16), node_id=f"p{c}")
    out = "p0"
    if channels == 2:
        g.add_node(ElementwiseOp("multiply"), ["p0", "p1"], Tensor("o", (m, _TMA_N), F16), node_id="o")
        out = "o"
    g.inputs, g.outputs = ["x", *(f"w{c}" for c in range(channels))], [out]
    return g


def _tma_pins(stage: str, tile: tuple[str, str] = _TMA_TILE) -> dict:
    return {"PLACE": "fuse", "REDUCE": "", "TILE": tile[0], "WORK": tile[1], "STAGE": stage}


def test_computed_f16_tma_copies_each_weight_beside_the_activation_fill():
    """A computed activation keeps its compute fill while every stored weight channel rides a TMA
    ring: one descriptor per weight, none for the activation, which the compute threads evaluate
    into its slab. The next chunk's box copies issue at the top of the K loop, before this
    chunk's fill and tensor-core work, and the drain waits on the slot's barrier first."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    with pinned_knobs(_tma_pins("d2/smem-tma")):
        lowered, kernels = compile_with_kernels(_computed_a_channels_graph(32, 256, 2), ctx=Context.from_target((12, 0)))
    ((nid, kernel),) = kernels.items()
    assert [descriptor.name for descriptor in lowered.nodes[nid].op.tma_descriptors] == ["_desc_b", "_desc_b_x1"]
    assert not statements(kernel, CpAsyncCopy), "the weights must not fall back to cp.async"
    chunk = [stmt for loop in statements(kernel, Loop) if loop.axis.name.startswith("_ks") for stmt in loop.body.iter()]

    def first(found) -> int:
        return next(i for i, stmt in enumerate(chunk) if found(stmt))

    fill = first(lambda stmt: isinstance(stmt, Write) and stmt.output == "_a_smem")
    assert any(isinstance(stmt, Load) and stmt.input == "x" for stmt in chunk), "the compute threads fill the activation slab from x"
    copy = first(lambda stmt: isinstance(stmt, TmaLoad) and stmt.smem == "_b_x1_smem")
    wait, drain, mma = (first(lambda stmt, kind=kind: isinstance(stmt, kind)) for kind in (MbarrierWait, LdmatrixLoad, MmaSyncPtx))
    assert copy < fill < wait < drain < mma


@requires_cuda
@requires_sm90
@pytest.mark.parametrize(
    ("channels", "m", "k", "fill", "tma", "tile"),
    [
        (1, 20, 256, "d2/smem", "d2/smem-tma", _TMA_TILE),
        (2, 20, 256, "d1/smem", "d1/smem-tma", _TMA_TILE),
        (2, 20, 256, "d2/smem", "d2/smem-tma", _TMA_TILE),
        (2, 20, 256, "d2/smem", "d2/smem-tma/p2", _TMA_TILE),
        (2, 32, 32, "d2/smem", "d2/smem-tma", _TMA_TILE),
        (2, 160, 512, "d2/smem", "d2/smem-tma", ("mma_m16n8k16_f16_f32/f4x4/k4", "w2x2")),
    ],
    ids=["one-weight-d2", "d1", "d2", "d2-p2", "one-chunk", "b128-slabs"],
)
def test_computed_f16_tma_matches_the_compute_fill_bitwise(channels, m, k, fill, tma, tile, monkeypatch):
    """TMA only changes how the stored weights reach shared memory, so it must reproduce the
    ordinary compute fill bit for bit: the same fill of the computed activation, the same drain.
    ``m = 20`` leaves a partial 32-row tile, ``k = 256`` wraps the two-slot ring four times so each
    slot's barrier parity flips, and ``k = 32`` is a stream of one chunk. The last cell's 64-element
    chunk and 64-column tile put both slabs on the 128-byte swizzle."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    rng = np.random.default_rng(0)
    ins = {"x": (rng.standard_normal((m, k)) * 0.5).astype(np.float16)}
    ins |= {f"w{c}": (rng.standard_normal((k, _TMA_N)) * 0.2).astype(np.float16) for c in range(channels)}
    outs = {}
    for stage in (fill, tma):
        with pinned_knobs(_tma_pins(stage, tile)):
            be = CudaBackend()
            compiled, kernels = compile_with_kernels(_computed_a_channels_graph(m, k, channels))
        assert len(kernels) == 1, f"{stage}: the activation must stay fused, got {len(kernels)} kernels"
        assert bool(statements(kernels, TmaLoad)) == (stage == tma)
        outs[stage] = np.asarray(list(be.run(compiled, input_data=ins)[0].outputs.values())[0]).reshape(m, _TMA_N)
    np.testing.assert_array_equal(outs[tma].view(np.uint16), outs[fill].view(np.uint16))
    f32 = {name: v.astype(np.float32) for name, v in ins.items()}
    xn = np.maximum(f32["x"], 0)
    ref = xn @ f32["w0"] if channels == 1 else (xn @ f32["w0"]) * (xn @ f32["w1"])
    np.testing.assert_allclose(outs[tma].astype(np.float32), ref, atol=0.1, rtol=2e-2)
