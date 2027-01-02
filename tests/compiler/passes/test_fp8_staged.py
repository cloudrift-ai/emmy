"""Staged fp8 transport + the cooperative byte-slab drain (the M2/M3 staged residual).

The warp stage resolver now OFFERS a staged form for 1-byte operands instead of refusing them:
an fp8-stored B under a 16-bit atom stages as a RAW BYTE slab whose drain converts to 16-bit
fragments (W8A16 — the transposed-B slab pair-converts with one hardware ``cvt.rn.f16x2.e4m3x2``
per k-half), and the fp8 (k32) atoms stage BOTH operands as byte slabs whose drain is a byte
repack (contiguous-K lanes load one u32). The transports are the EXISTING d<n>/cp|tma fork
family — no new knob; 16-bit operands resolve exactly as before. A cp.async byte slab pads its
rows (``BYTE_SLAB_PAD``) for the drain's bank spread; a TMA byte slab deposits dense through the
U8 descriptor. Staged is bit-identical to gmem-direct (same converts, same K order, same atoms).
"""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.diagnostics.bank_conflicts import lane_bank_distribution
from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F8E4M3, F16, F32, DataType
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.address import BYTE_SLAB_PAD
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.frontend.ir import LinearOp
from emmy.compiler.ir.kernel.ir import FragmentLoad, LdmatrixLoad, MmaSyncPtx, RegFragment, Smem, WgmmaDescriptor, WgmmaMma
from emmy.compiler.ir.schedule import Stage, Tile, Work
from emmy.compiler.ir.schedule.catalog import stage_moves
from emmy.compiler.ir.schedule.classic import ClassicProblem
from emmy.compiler.ir.schedule.staging import resolve_warp_stage
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, requires_cuda, requires_sm, statements
from tests.compiler.terms import contraction


def _mma_kernel(kernels):
    """The kernel of ``kernels`` that holds a tensor-core product, or ``None``."""
    return next((kernel for kernel in kernels.values() if statements(kernel, MmaSyncPtx)), None)


def _slab(kernel, name: str) -> str | None:
    """The dtype name of ``kernel``'s shared slab ``name``, or ``None`` when it declares none."""
    return next((slab.dtype.name for slab in statements(kernel, Smem) if slab.name == name), None)


def _byte_drains(kernel, role: str) -> list:
    """The staged gathers of ``kernel`` that drain a slab of FP8 bytes into the ``role`` operand's fragments."""
    return [load for load in statements(kernel, FragmentLoad) if load.staged and load.role == role and load.src_dtype == F8E4M3]


K16 = "mma_m16n8k16_f16_f32"
K32 = "mma_m16n8k32_e4m3_f32"


def _tma_pins() -> tuple[str, ...]:
    """The TMA stage pins, only where the live device has TMA (sm_90+) — below it a TMA pin
    correctly resolves to gmem-direct, which is not the staged form under test."""
    import torch

    return ("d2/smem-tma",) if torch.cuda.get_device_capability() >= (9, 0) else ()


def _node(*, a_dtype: DataType = F16, b_dtype: DataType = F8E4M3, m=512, n=4096, k=4096, b_trans=False):
    ka = Axis("k", Dim(k))
    [a] = parse_body(f"{a_dtype.name} a = load x[m, k]")
    [b] = parse_body(f"{b_dtype.name} wb = load w_bits[{'n, k' if b_trans else 'k, n'}]")
    node = contraction(ka, a, (b, "acc"))
    b_shape = (n, k) if b_trans else (k, n)
    inputs = {"x": Tensor("x", (m, k), a_dtype), "w_bits": Tensor("w_bits", b_shape, b_dtype)}
    return node, inputs, (Axis("m", Dim(m)), Axis("n", Dim(n))), ka


def _tile(atom: str, spec: str, work: str, mn):
    return Tile.parse(f"{atom}/{spec}", Work.parse(work)).at(*mn)


# ===================================================================
# The resolver's byte-staged offer (replacing the M2b refusal)
# ===================================================================


def test_fp8_b_under_k16_atom_resolves_every_transport():
    """The W8A16 byte-B slab: cp.async AND TMA resolve for both B orientations, carrying the
    resolved ``bk_elems`` (the fp8-off spelling contract)."""
    for b_trans in (False, True):
        node, inputs, mn, ka = _node(b_trans=b_trans)
        tile = _tile(K16, "f4x1/k4", "w1x8", mn)
        for spec in ("d1/smem-async", "d2/smem-async", "d2/smem-tma", "d2/smem-async/p2"):
            st = resolve_warp_stage(node, tile, Stage.parse(spec), 100 * 1024, inputs, k_axis=ka)
            assert st is not None, (b_trans, spec)
            assert st.bk_elems == tile.bk * 16


def test_fp8_b_slot_bytes_include_the_row_pad():
    """The cp.async byte slab budgets its padded rows: a budget that fits the dense slot but not
    the padded one must clamp the depth (the resolver and the materializer size with ONE rule)."""
    node, inputs, mn, ka = _node(b_trans=True)
    tile = _tile(K16, "f4x1/k4", "w1x8", mn)
    bk = tile.bk * 16
    a_slot = tile.m.tile * bk * 2
    b_slot_padded = tile.n.tile * (bk + BYTE_SLAB_PAD)
    st = resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 2 * (a_slot + b_slot_padded), inputs, k_axis=ka)
    assert st is not None and st.depth == 2
    st = resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 2 * (a_slot + b_slot_padded) - 1, inputs, k_axis=ka)
    assert st is not None and st.depth == 1


def test_byte_staging_declines_what_it_cannot_fill():
    """The stated refusals: an fp8 A under a 16-bit atom, a canonical
    byte-B whose tile_n or N is not 16-divisible (the 16 B chunk / row-pad rule). The f32-stored
    operand under a 16-bit atom stages since the W32A16 form (see
    ``test_f32_operand_under_16bit_atom_stages_converting_slab``)."""
    # fp8-stored A under a 16-bit atom: only B has the convert drain — decline
    node, inputs, mn, ka = _node(a_dtype=F8E4M3, b_dtype=F16)
    assert resolve_warp_stage(node, _tile(K16, "f4x1/k4", "w1x8", mn), Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None
    # canonical byte-B, tile_n = 8 (w1x1/f1x1): 16 does not divide the inner span — decline
    node, inputs, mn, ka = _node(n=4096)
    assert resolve_warp_stage(node, _tile(K16, "f1x1/k4", "w1x1", mn), Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None
    # canonical byte-B whose gmem row stride N is 16-indivisible — decline
    node, inputs, mn, ka = _node(n=4104)
    assert resolve_warp_stage(node, _tile(K16, "f4x1/k4", "w1x8", mn), Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None


def test_f32_operand_under_16bit_atom_stages_converting_slab():
    """The W32A16 staged form: an f32 operand under a non-wgmma 16-bit atom stages an f32 slab —
    every staged transport resolves (mixed and both-f32 shapes), the slot sizes at the 4-byte
    element, and the gather drain converts per element (``ldmatrix`` has no f32 form).
    ``wgmma`` and Volta ``m8n8k4`` remain declined."""
    for a_dtype, b_dtype in ((F32, F16), (F16, F32), (F32, F32)):
        node, inputs, mn, ka = _node(a_dtype=a_dtype, b_dtype=b_dtype)
        tile = _tile(K16, "f4x1/k4", "w1x8", mn)
        for spec in ("d2/smem-async", "d2/smem-tma", "d2/smem-async/p2"):
            st = resolve_warp_stage(node, tile, Stage.parse(spec), 600 * 1024, inputs, k_axis=ka)
            assert st is not None, (a_dtype, b_dtype, spec)
            assert st.bk_elems == tile.bk * 16

    # wgmma descriptors feed 16-bit geometry without a converting fragment load — decline
    node, inputs, mn, ka = _node(a_dtype=F16, b_dtype=F32)
    wgmma_tile = _tile("wgmma_m64n64k16_f16_f32", "f1x1/k2", "w4x1", mn)
    assert resolve_warp_stage(node, wgmma_tile, Stage.parse("d2/smem-tma"), 600 * 1024, inputs, k_axis=ka) is None


def test_k32_atoms_resolve_staged_byte_slabs():
    """The fp8 (k32) atoms stage both operands as byte slabs — cp.async and TMA resolve; a
    symbolic K still declines (no masked-K byte fill)."""
    node, inputs, mn, ka = _node(a_dtype=F8E4M3, b_dtype=F8E4M3, m=512, n=512, k=512)
    tile = _tile(K32, "f4x1/k4", "w1x8", mn)
    for spec in ("d2/smem-async", "d2/smem-tma"):
        st = resolve_warp_stage(node, tile, Stage.parse(spec), 100 * 1024, inputs, k_axis=ka)
        assert st is not None and st.bk_elems == tile.bk * 32
    ka = Axis("k", Dim("seq"))
    [a, b] = parse_body("f8e4m3 a = load x[m, k]\nf8e4m3 wb = load w_bits[k, n]")
    sym = contraction(ka, a, (b, "acc"))
    assert resolve_warp_stage(sym, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None


def test_16bit_operands_resolve_exactly_as_without_dtype_info():
    """The fp8-off enumeration is unchanged: for 16-bit operands every catalog move resolves to
    the same spelling with and without the dtype info (the byte arm engages only at nbytes==1),
    so no new forks appear for the 16-bit family."""
    node, inputs, mn, ka = _node(b_dtype=F16)
    tile = _tile(K16, "f4x1/k4", "w1x8", mn)
    for move in stage_moves(warp=True, ctx=Context.from_target((9, 0))):  # a card that issues every transport
        with_info = resolve_warp_stage(node, tile, move, 100 * 1024, inputs, k_axis=ka)
        without = resolve_warp_stage(node, tile, move, 100 * 1024, None, k_axis=ka)
        assert (with_info is None) == (without is None)
        if with_info is not None:
            assert with_info.spell() == without.spell()


def _byte_a_graph(dtype):
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.frontend.ir import MatmulOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a8", (33, 64), "f8e4m3"), node_id="a8")
    graph.add_node(InputOp(), [], Tensor("b", (64, 32), dtype), node_id="b")
    graph.add_node(ElementwiseOp("from_f8e4m3"), ["a8"], Tensor("a", (33, 64), dtype), node_id="a")
    graph.add_node(MatmulOp(), ["a", "b"], Tensor("y", (33, 32), "f32"), node_id="y")
    graph.inputs, graph.outputs = ["a8", "b"], ["y"]
    return graph


def _byte_a_pins(dtype):
    return {"PLACE": "fuse", "TILE": f"mma_m16n8k16_{dtype}_f32/f2x2/k2", "WORK": "w1x1", "STAGE": "d1/smem"}


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_byte_a_widens_into_the_tensor_core_slab(dtype):
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    with pinned_knobs(_byte_a_pins(dtype)):
        _, kernels = compile_with_kernels(_byte_a_graph(dtype), ctx=Context.from_target((12, 0)), db=None)
    [kernel] = kernels.values()
    assert statements(kernel, MmaSyncPtx) and _slab(kernel, "_a_smem") is not None


@pytest.mark.parametrize(("a", "b"), [("f16", "f8e4m3"), ("f8e4m3", "bf16"), ("f8e4m3", "f8e4m3")])
def test_every_offered_tile_reads_a_slab_at_the_type_it_holds(a, b):
    """GPU-free. Of the ``mma.sync`` and the ``wgmma`` cells a product is offered on sm_90, one tile a transport: an
    instruction that converts nothing (``ldmatrix``, a ``wgmma`` descriptor) reads a slab of its own type, and a fragment
    load states the type its slab holds. An FP8 weight beside an f16 activation was offered ``wgmma`` cells, which read the
    weight's bytes as f16."""
    ctx = Context.from_target((9, 0))

    def product():
        graph = Graph()
        for name, dtype in (("a", a), ("b", b)):
            graph.add_node(InputOp(), [], Tensor(name, (128, 256), dtype), node_id=name)
            if dtype == "f8e4m3":
                graph.add_node(ElementwiseOp("from_f8e4m3"), [name], Tensor(f"{name}v", (128, 256), "f16"), node_id=f"{name}v")
        reads = [name if name in "ab" and dtype != "f8e4m3" else f"{name}v" for name, dtype in (("a", a), ("b", b))]
        graph.add_node(LinearOp(), reads, Tensor("c", (128, 128), "f16"), node_id="c")
        graph.inputs, graph.outputs = ["a", "b"], ["c"]
        return graph

    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(product(), ctx=ctx, db=None)
    (tile,) = (node.op for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    picks = {}
    for choice in ClassicProblem(tile, ctx).node_site(next(iter(tile.contractions))).choices:
        if choice.node.tile.is_warp:
            for stage in {edge.stage for support in choice.supports for edge in support.edges.values() if not edge.stage.is_direct}:
                picks.setdefault((choice.node.tile.atom.is_wgmma, stage.transport), (choice.node.tile, stage))
    assert picks
    for plan, stage in picks.values():
        work = Work(kind="warp", units=plan.units)
        with pinned_knobs({"PLACE": "fuse", "TILE": plan.spell(), "WORK": work.spell(), "STAGE": stage.spell(), "REDUCE": ""}):
            _, kernels = compile_with_kernels(product(), ctx=ctx)
        slabs = {slab.name: slab.dtype.name for slab in statements(kernels, Smem)}
        fragments = {fragment.name: fragment.dtype.name for fragment in statements(kernels, RegFragment)}
        taken = [(load.src_buffer, fragments[load.frag]) for load in statements(kernels, LdmatrixLoad)]
        taken += [(load.src_buffer, load.src_dtype.name) for load in statements(kernels, FragmentLoad) if load.staged and load.src_dtype]
        descriptors = {descriptor.name: descriptor.smem for descriptor in statements(kernels, WgmmaDescriptor)}
        taken += [(descriptors[side], cell.ab_dtype) for cell in statements(kernels, WgmmaMma) for side in (cell.a_desc, cell.b_desc)]
        assert all(slabs[slab].removeprefix("f8") == dtype.removeprefix("f8") for slab, dtype in taken), (plan.spell(), stage.spell())


@requires_cuda
@requires_sm(8)
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_byte_a_widening_matches_decoded_matmul_cuda(dtype):
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.dtype import decode_bf16, decode_f8, encode_bf16
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    rng = np.random.default_rng(12)
    bits = rng.integers(0, 256, (33, 64), dtype=np.uint8)
    bits[(bits & 0x7F) == 0x7F] = 0
    values = rng.standard_normal((64, 32)).astype(np.float32) * 0.01
    b = encode_bf16(values) if dtype == "bf16" else values.astype(np.float16)
    expected = decode_f8(bits, "f8e4m3").astype(np.float32) @ (decode_bf16(b) if dtype == "bf16" else b.astype(np.float32))
    backend = CudaBackend()
    with pinned_knobs(_byte_a_pins(dtype)):
        compiled = backend.compile(_byte_a_graph(dtype))
    actual = backend.run(compiled, input_data={"a8": bits, "b": b})[0].outputs["y"]
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)


# ===================================================================
# The drain's bank spread — the BYTE_SLAB_PAD regression (the lane→bank oracle)
# ===================================================================


def _drain_max_way(rows: int, cols: int, pad: int, reads) -> int:
    """Worst per-instruction ``max_way`` over the drain's per-lane slab reads. ``reads`` yields
    ``(row_expression, col_expression)`` per emitted load, in the fragment loaders' lane→element map."""
    taxes = (Axis("_t", Dim(32)),)
    worst = 0
    for row, col in reads:
        d = lane_bank_distribution((row, col), (rows, cols + pad), taxes, elem_bytes=1)
        assert d is not None
        worst = max(worst, d.max_way)
    return worst


def _lane_expressions():
    lane = Var("_t")
    return BinaryExpression("/", lane, Literal(4, "int")), BinaryExpression("%", lane, Literal(4, "int"))


def _k16_trans_reads(grp, tig):
    # emmy_mma_load_b_smem_trans_f8_f16: one fp8x2 (2 B) load per k-half — model its first byte
    # (the pair shares the bank word).
    return [(grp, BinaryExpression("+", BinaryExpression("*", tig, Literal(2, "int")), Literal(8 * i, "int"))) for i in (0, 1)]


def _k32_reads(grp, tig, *, a_side: bool):
    # the u32 loads: (row, 4*tig + 16*half) — A visits rows grp / grp+8, trans-B row grp.
    out = []
    for i in range(4 if a_side else 2):
        row = BinaryExpression("+", grp, Literal(8 * (i & 1), "int")) if a_side else grp
        half = (16 if (i & 2) else 0) if a_side else (16 if i else 0)
        out.append((row, BinaryExpression("+", BinaryExpression("*", tig, Literal(4, "int")), Literal(half, "int"))))
    return out


def test_byte_slab_pad_keeps_the_drain_conflict_free():
    """The 16 B row pad's reason, stated as a regression: at ``BYTE_SLAB_PAD`` every byte-slab
    drain instruction is ≤ 2-way (the oracle's broadcast-corrected worst bank); dense rows
    (pad 0 — the TMA deposit) are 4-way on the same maps."""
    grp, tig = _lane_expressions()
    cases = [
        ("k16 trans-B", 128, 64, _k16_trans_reads(grp, tig)),
        ("k32 trans-B", 128, 64, _k32_reads(grp, tig, a_side=False)),
        ("k32 A", 32, 64, _k32_reads(grp, tig, a_side=True)),
    ]
    for name, rows, cols, reads in cases:
        assert _drain_max_way(rows, cols, BYTE_SLAB_PAD, reads) <= 2, name
        assert _drain_max_way(rows, cols, 0, reads) >= 4, name  # the dense layout the pad replaces


# ===================================================================
# CUDA: staged ≡ gmem-direct, both atom families, cp.async + TMA
# ===================================================================


def _run_w8a16(backend, stage_pin, x, bits, scale, m, n, k):
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    from .test_fp8_operand_binding import _fp8_linear_graph

    pins = {"TILE": f"{K16}/f2x2/k2", "WORK": "w1x8", "REDUCE": "", "STAGE": stage_pin or ""}
    with pinned_knobs(pins):
        compiled, kernels = compile_with_kernels(_fp8_linear_graph(m, n, k))
    mma_kernel = _mma_kernel(kernels)
    input_data = {"x": x}
    input_data.update(bind_constants(compiled, {"layer.weight": bits, "layer.weight_scale": scale}))
    result, _ = backend.run(compiled, input_data=input_data)
    return np.asarray(result.outputs[compiled.outputs[0]]).reshape(m, n), mma_kernel


@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_w8a16_staged_bit_identical_to_gmem_direct_cuda():
    """Staged fp8-B (cp.async and TMA) is BIT-identical to the gmem-direct fragment-convert
    kernel — same per-element convert, same K order, same atoms — and the staged kernel carries
    the byte-slab machinery (the fp8 slab + a byte-gather drain)."""
    from emmy.compiler.backend.cuda.backend import CudaBackend

    m, n, k = 32, 512, 512
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 256, (n, k)).astype(np.uint8)
    bits[bits == 0x7F] = 0x00
    bits[bits == 0xFF] = 0x80
    scale = (np.abs(rng.standard_normal((n, 1))) * 0.005 + 0.002).astype(np.float32)
    x = (rng.standard_normal((m, k)) * 0.05).astype(np.float16)

    backend = CudaBackend()
    base, base_kernel = _run_w8a16(backend, None, x, bits, scale, m, n, k)
    assert _slab(base_kernel, "_b_smem") is None
    for pin in ("d1/smem-async", "d2/smem-async", "d2/smem-async/p2", *_tma_pins()):
        y, kernel = _run_w8a16(backend, pin, x, bits, scale, m, n, k)
        assert _slab(kernel, "_b_smem") == "f8e4m3", pin
        drains = _byte_drains(kernel, "b")
        assert drains and all(load.src_buffer == "_b_smem" for load in drains), pin
        assert np.array_equal(y.view(np.uint16), base.view(np.uint16)), pin


@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_canonical_byte_b_and_splitk_compose_cuda():
    """The CANONICAL (K-major ``B[k, n]``) byte slab — K-strided bytes, so the drain is the
    scalar convert gather — and split-K composed with the staged byte slab. Each staged form is
    bit-identical to the gmem-direct kernel of the SAME reduce plan (split-K reassociates, so
    the serial kernel is not its baseline)."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.frontend.ir import MatmulOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 32, 512, 512
    rng = np.random.default_rng(5)
    x = (rng.standard_normal((m, k)) * 0.05).astype(np.float16)
    wbits = ((rng.integers(0, 256, (k, n)).astype(np.uint8)) & 0x87) | 0x30

    def graph():
        g = Graph()
        g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
        g.add_node(op=InputOp(), inputs=[], output=Tensor("w8", (k, n), "f8e4m3"), node_id="w8")
        wd = g.add_node(op=ElementwiseOp(op="from_f8e4m3"), inputs=["w8"], output=Tensor("w_dq", (k, n), "f16"))
        g.add_node(op=MatmulOp(), inputs=["x", wd], output=Tensor("y", (m, n), "f16"), node_id="y")
        g.inputs, g.outputs = ["x", "w8"], ["y"]
        return g

    backend = CudaBackend()

    def run(stage, red):
        with pinned_knobs({"TILE": f"{K16}/f2x2/k2", "WORK": "w1x8", "REDUCE": red, "STAGE": stage}):
            compiled, kernels = compile_with_kernels(graph())
        result, _ = backend.run(compiled, input_data={"x": x, "w8": wbits})
        return np.asarray(result.outputs["y"]).reshape(m, n), _mma_kernel(kernels)

    bases: dict[str, np.ndarray] = {}
    for stage, red in [("d2/smem-async", ""), ("d2/smem-async", "g4k"), *((s, r) for s in _tma_pins() for r in ("", "g4k"))]:
        if red not in bases:
            bases[red] = run("", red)[0]
        y, kernel = run(stage, red)
        # The canonical slab strides its bytes along K: the drain converts element by element into f16 fragments.
        drains = _byte_drains(kernel, "b")
        converting = all(not load.b_trans and load.dtype == F16 for load in drains)
        assert _slab(kernel, "_b_smem") is not None and drains and converting, (stage, red)
        assert np.array_equal(y.view(np.uint16), bases[red].view(np.uint16)), (stage, red)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(8, 9)
def test_k32_staged_bit_identical_to_gmem_direct_cuda():
    """Staged W8A8 (the k32 byte repack — raw bytes both slabs) is BIT-identical to the
    gmem-direct ``_b8`` gathers, and the contiguous-K drains ride the vector (u32) loaders."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    from .test_fp8_mma import _bare_f8_linear_graph

    m, n, k = 32, 512, 512
    rng = np.random.default_rng(11)
    abits = ((rng.integers(0, 256, (m, k)).astype(np.uint8)) & 0x87) | 0x30
    wbits = ((rng.integers(0, 256, (n, k)).astype(np.uint8)) & 0x87) | 0x30
    backend = CudaBackend()

    def run(stage_pin):
        pins = {"TILE": f"{K32}/f2x2/k2", "WORK": "w1x8", "REDUCE": "", "STAGE": stage_pin or ""}
        with pinned_knobs(pins):
            compiled, kernels = compile_with_kernels(_bare_f8_linear_graph(m, n, k))
        k32 = next(kernel for kernel in kernels.values() if any(tuple(mma.shape) == (16, 8, 32) for mma in statements(kernel, MmaSyncPtx)))
        result, _ = backend.run(compiled, input_data={"a8": abits, "w8": wbits})
        return np.asarray(result.outputs["y"]).reshape(m, n), k32

    base, base_kernel = run(None)
    assert _slab(base_kernel, "_a_smem") is None
    for pin in ("d1/smem-async", "d2/smem-async", *_tma_pins()):
        y, kernel = run(pin)
        # Raw bytes repacked into an FP8 fragment, no conversion.
        drains = _byte_drains(kernel, "a")
        assert drains and all(load.dtype == F8E4M3 for load in drains), pin
        assert np.array_equal(y.view(np.uint32), base.view(np.uint32)), pin


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_w32a16_staged_bit_identical_to_gmem_direct_cuda():
    """The W32A16 staged slab (`f16` A × `f32` B under a 16-bit atom) compiles, stages both
    slabs in shared memory (ldmatrix for f16 A, cooperative converting gather for f32 B),
    and produces bit-identical output to gmem-direct across cp.async and `/p2`."""
    from emmy.compiler.backend.cuda.backend import CudaBackend

    m, n, k = 64, 128, 128
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("w", (n, k), "f32"), node_id="w")
    g.add_node(op=LinearOp(), inputs=["x", "w"], output=Tensor("y", (m, n), "f32"), node_id="y")
    g.inputs, g.outputs = ["x", "w"], ["y"]

    rng = np.random.default_rng(13)
    a_np = rng.standard_normal((m, k)).astype(np.float16)
    b_np = rng.standard_normal((n, k)).astype(np.float32)
    backend = CudaBackend()

    def run(stage_pin):
        pins = {"TILE": f"{K16}/f4x1/k4", "WORK": "w1x8", "REDUCE": "", "STAGE": stage_pin}
        with pinned_knobs(pins):
            compiled, kernels = compile_with_kernels(g)
        mma_k = _mma_kernel(kernels)
        assert mma_k is not None
        result, _ = backend.run(compiled, input_data={"x": a_np, "w": b_np})
        return np.asarray(result.outputs["y"]).reshape(m, n), mma_k

    base, base_k = run("")
    assert not statements(base_k, Smem)
    for spec in ("d2/smem-async", "d2/smem-async/p2"):
        got, staged_k = run(spec)
        assert len(statements(staged_k, Smem)) == 2
        assert statements(staged_k, LdmatrixLoad)
        assert statements(staged_k, FragmentLoad)
        assert np.array_equal(got, base), f"W32A16 staged {spec} diverged from gmem-direct"
