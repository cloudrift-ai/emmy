"""The native fp8 mma atoms — W8A8 (M3 of the FP8 plan).

The ``mma_m16n8k32_{e4m3,e5m2}_f32`` atoms consume BOTH multiplicands as raw f8 bytes (four per
32-bit fragment register — the ``_b8`` gmem-direct byte-gather loaders) with an f32 accumulator,
spelled by the bare PTX form (``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` — probed:
compiles and verifies on sm_89 AND sm_120; ptxas refuses the Blackwell ``.kind::f8f6f4`` qualifier
on both). Enumeration is precision-gated (``FP8_MMA`` / the ``FAST_MATH`` umbrella — accumulation
precision is arch-dependent, reduced on sm_89) and structurally gated (materialized f8 A, every
channel at the same f8 dtype, static K); a ``TILE`` pin naming the atom bypasses the precision
gate only. The W8A8 form arrives by graph algebra: ``to_f8e4m3`` (the encode twin of the decode)
materializes the quantized activation, and the side-generic mul-hoist must bind BOTH decode cones
as raw f8 loads with the two scale factors composed on the f32 accumulator epilogue. That
side-generic section was deleted with ``_classify.bind_bilinear`` and is RESTORED below against the
canonical Fold tree: without it a W8A8 matmul routes both operands through computed cones instead
of feeding the native k32 atom raw bytes, which no numerics assert detects.
"""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F8E4M3, F16, F32, decode_f8, encode_f8
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.atom import ATOM_REGISTRY, atom_for, atoms_for
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.frontend.ir import LinearOp
from emmy.compiler.ir.kernel.ir import FragmentLoad, MmaSyncPtx
from emmy.compiler.ir.schedule import Placement, Tile, Work
from emmy.compiler.ir.schedule.classic import refusals as sched
from emmy.compiler.ir.stmt import Assign, Load, parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.ir.tile.ir import TileOp
from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to
from tests.compiler.helpers import compile_with_kernels, requires_cuda, requires_sm, statements
from tests.compiler.terms import contraction, projection

K32 = "mma_m16n8k32_e4m3_f32"


def _k32_products(kernels) -> list:
    """The ``m16n8k32`` products of ``kernels``: the native FP8 tier."""
    return [mma for mma in statements(kernels, MmaSyncPtx) if tuple(mma.shape) == (16, 8, 32)]


# ===================================================================
# The side-generic mul-hoist: A-side and double-cone W8A8 (restored)
# ===================================================================


def _bind(loop, m: str = "m", n: str = "n"):
    """Lift then canonicalize; return ``(a, b, acc, epilogue)`` of the resulting contraction."""
    from emmy.compiler.ir.tile import Placement as TilePlacement
    from emmy.compiler.pipeline.passes.tile._fromloop import _stamp_axes, fold_from_loop

    fold = fold_from_loop(_stamp_axes(loop))
    assert fold is not None, "the dequant loop must lift"
    free = (Axis(m, Dim(64)), Axis(n, Dim(64)))
    tile = TileOp(op=projection((fold,)), place=TilePlacement(free=free), axes=(*free, loop.axis))
    root = tile.op
    if root.as_contraction() is not None:
        return root.operands[0], root.operands[1], root.combine.results[0], ()
    inner = [edge for edge in root.operands if edge.as_contraction() is not None]
    assert inner, "the W8A8 shape must canonicalize to a contraction, not PLANAR"
    con = inner[0]
    # The epilogue in the old flat spelling: the root's slab operands as their loads, then its body.
    epilogue = (*(edge.as_slab().load for edge in root.operands if edge.as_slab() is not None), *root.lift.body)
    return con.operands[0], con.operands[1], con.combine.results[0], epilogue


def _w8a8_loop(*, a_scale=True, b_scale=True):
    """The fused W8A8 matmul loop body: ``acc += (sa * from_f8(a[m,k])) * (sb[n] * from_f8(w[k,n]))``
    — a storage-decode cone on EACH operand, each times a k-invariant scale factor."""
    lines = [
        "f8e4m3 ab = load a_bits[m, k]",
        "adq = from_f8e4m3(ab)",
        "f8e4m3 wb = load w_bits[k, n]",
        "wdq = from_f8e4m3(wb)",
    ]
    a_val, b_val = "adq", "wdq"
    if a_scale:
        lines += ["sa = load act_scale[0, 0]", "asc = multiply(sa, adq)"]
        a_val = "asc"
    if b_scale:
        lines += ["sb = load w_scale[0, n]", "wsc = multiply(sb, wdq)"]
        b_val = "wsc"
    lines += [f"v = multiply({a_val}, {b_val})", "acc <- add(acc, v)"]
    [loop] = parse_body("\n".join(["for k in 0..64:", *(f"    {line}" for line in lines)]))
    return loop


def test_a_side_decode_scale_binds_raw_with_hoist():
    """A decode-times-factor cone on the A side (B a bare decode) binds A as the RAW f8 load with
    the activation scale hoisted to the epilogue."""
    a, b, _acc, epi = _bind(_w8a8_loop(b_scale=False))
    assert a.as_slab() is not None and a.as_slab().load.input == "a_bits"
    assert b.as_slab() is not None and b.as_slab().load.input == "w_bits"
    tail = [s for s in epi if isinstance(s, Assign)]
    assert tail and tail[-1].value.operation.name == "multiply", "the activation scale did not hoist"


def test_double_cone_hoists_both_scales():
    """The W8A8 shape: BOTH operands ride decode-times-factor cones — both bind raw, and the two
    scale factors compose into one epilogue chain on the accumulator."""
    a, b, _acc, epi = _bind(_w8a8_loop())
    assert a.as_slab() is not None and a.as_slab().load.input == "a_bits"
    assert b.as_slab() is not None and b.as_slab().load.input == "w_bits"
    assigns = [s for s in epi if isinstance(s, Assign)]
    assert assigns and {s.value.operation.name for s in assigns} == {"multiply"}
    assert {s.input for s in epi if isinstance(s, Load)} == {"act_scale", "w_scale"}


def test_bare_double_decode_binds_raw_without_epilogue():
    """Two bare decodes and no factors: both operands are raw f8 loads, nothing hoists."""
    a, b, _acc, epi = _bind(_w8a8_loop(a_scale=False, b_scale=False))
    assert a.as_slab() is not None and a.as_slab().load.input == "a_bits"
    assert b.as_slab() is not None and b.as_slab().load.input == "w_bits"
    assert not [s for s in epi if isinstance(s, Assign)]


# ===================================================================
# The atom registry + codec spelling
# ===================================================================


def test_k32_atom_registry_and_geometry():
    atom = ATOM_REGISTRY[K32]
    assert atom.shape == (16, 8, 32) and atom.lanes == 32
    assert atom.operand_dtype("a") is F8E4M3 and atom.operand_dtype("b") is F8E4M3 and atom.operand_dtype("c") is F32
    assert atom.ab_dtype == "e4m3"  # the PTX dtype field — the wrapper/atom-name spelling
    assert not atom.c_to_a_repack  # no lane-map C→A repack at k32 — flash's P→A handoff never applies


def test_k32_tile_codec_round_trips():
    """The ``TILE`` codec names the atom by registry key and the spelling round-trips."""
    work = Work.parse("w1x8")
    plan = Tile.parse(f"{K32}/f2x2/k2", work)
    assert plan.atom is ATOM_REGISTRY[K32] and plan.bk == 2
    assert Tile.parse(plan.spell(), work) == plan
    assert atom_for(K32) is ATOM_REGISTRY[K32]


def test_k32_fragment_register_counts():
    """The k32 8-bit fragment ABI packs 4 bytes/reg/lane: A is 4x32-bit regs, B is 2 (the PTX
    m16n8k32 8-bit fragment table); C keeps the k16 f32 map (4 regs)."""
    from emmy.compiler.ir.kernel.ir import RegFragment, fragment_registers

    def registers(role, dtype):
        return fragment_registers(RegFragment(name="f", role=role, dtype=dtype))

    assert registers("a", F8E4M3) == 4
    assert registers("b", F8E4M3) == 2
    assert registers("c", F32) == 4
    # the 16-bit family is untouched
    assert registers("a", F16) == 4 and registers("b", F16) == 2


# ===================================================================
# The encode twin (to_f8e4m3)
# ===================================================================


def test_encode_f8_matches_torch_exhaustively():
    """The numpy encode is bit-exact with torch's cast for every finite in-range f16 value
    (round-to-nearest-even). Overflow deliberately differs: the encode saturates to the max
    finite value (the <cuda_fp8.h> constructor's rounding, which the CUDA spelling invokes)
    where torch maps far-overflow to NaN; NaN maps to the canonical NaN code either way."""
    torch = pytest.importorskip("torch")

    h = np.arange(65536, dtype=np.uint16).view(np.float16)
    x = h.astype(np.float32)
    finite = np.isfinite(x) & (np.abs(x) <= 448.0)
    ours = encode_f8(x, "f8e4m3")
    theirs = torch.from_numpy(x).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    assert not ((ours != theirs) & finite).any()
    assert encode_f8(np.array([np.inf, -np.inf, np.nan]), "f8e4m3").tolist() == [0x7E, 0xFE, 0x7F]


def test_encode_decode_round_trip_is_identity():
    """Every non-NaN code encodes back to itself (−0.0 keeps its sign bit, matching torch)."""
    codes = np.arange(256, dtype=np.uint8)
    codes = codes[(codes & 0x7F) != 0x7F]
    np.testing.assert_array_equal(encode_f8(decode_f8(codes, "f8e4m3"), "f8e4m3"), codes)


def test_to_f8_op_registered_with_numpy_forward():
    op = ElementwiseImpl("to_f8e4m3")
    got = op(np.array([1.0, -0.4375, 448.0], dtype=np.float32))
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(decode_f8(got, "f8e4m3"), [1.0, -0.4375, 448.0])


# ===================================================================
# Enumeration gating: FP8_MMA / FAST_MATH + the structural requirements
# ===================================================================


def _f8_term(cap=(12, 0), *, a_dtype=F8E4M3, b_dtype=F8E4M3, k=512):
    ka = Axis("k", Dim(k))
    a, b = parse_body(f"{a_dtype.name} ab = load a_bits[m, k]\n{b_dtype.name} wb = load w_bits[k, n]")
    node = contraction(ka, a, (b, "acc"))
    inputs = {"a_bits": Tensor("a_bits", (32, k), a_dtype), "w_bits": Tensor("w_bits", (k, 512), b_dtype)}
    free = (Axis("m", Dim(32)), Axis("n", Dim(512)))
    tile = TileOp(op=node, place=Placement(free=free), axes=(*free, ka), inputs=inputs)
    return tile, Context.from_target(cap), node


def _offered_atoms(tile, ctx, node):
    """The tensor-core atom domain projected from the node and target static facts."""
    return sched._warp_atoms(tile, ctx, node)


def test_k32_domain_is_independent_of_the_precision_restriction(monkeypatch):
    monkeypatch.delenv("EMMY_FP8_MMA", raising=False)
    monkeypatch.delenv("EMMY_FAST_MATH", raising=False)
    term = _f8_term()
    assert _offered_atoms(*term) == (K32,)
    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    assert _offered_atoms(*term) == (K32,)
    monkeypatch.delenv("EMMY_FAST_MATH")
    monkeypatch.setenv("EMMY_FP8_MMA", "1")
    assert _offered_atoms(*term) == (K32,)
    monkeypatch.setenv("EMMY_FP8_MMA", "0")
    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    assert _offered_atoms(*term) == (K32,)


def test_k32_enumeration_structural_requirements(monkeypatch):
    monkeypatch.setenv("EMMY_FP8_MMA", "1")
    # A 16-bit B cannot ride a byte atom; A rides the compute fill as a byte slab the mma.sync fragment loads convert.
    mixed = _offered_atoms(*_f8_term(b_dtype=F16))
    assert mixed and all(ATOM_REGISTRY[name].operand_dtype("a") == F16 for name in mixed)
    # A wgmma descriptor would read that byte slab as 16-bit values.
    hopper = _offered_atoms(*_f8_term(cap=(9, 0), b_dtype=F16))
    assert hopper and not any(ATOM_REGISTRY[name].is_wgmma for name in hopper)
    assert any(ATOM_REGISTRY[name].is_wgmma for name in _offered_atoms(*_f8_term(cap=(9, 0), a_dtype=F16, b_dtype=F16)))
    # Volta multiplies no bytes and its fragment loads read 16-bit slabs, so there the fill converts the operand.
    volta = ("mma_m8n8k4_f16_f32", "mma_m8n8k4_f16_f16")
    assert _offered_atoms(*_f8_term(cap=(7, 0), b_dtype=F16)) == _offered_atoms(*_f8_term(cap=(7, 0))) == volta
    # the sm_89 hardware floor is absolute (the bare PTX form does not compile below)
    assert K32 not in _offered_atoms(*_f8_term(cap=(8, 6)))
    # a symbolic K declines — no masked-K byte gather
    plan = Tile.parse(f"{K32}/f2x2/k2", Work.parse("w1x8"))
    assert sched._kstep_refusal(Axis("k", Dim("seq")), plan) is not None


def test_k32_never_offered_on_16bit_operands(monkeypatch):
    """The k16 path's picks are untouched: 16-bit operands never see a k32 atom, with or without
    the gate."""
    monkeypatch.setenv("EMMY_FP8_MMA", "1")
    atoms = _offered_atoms(*_f8_term(a_dtype=F16, b_dtype=F16))
    assert K32 not in atoms and "mma_m16n8k16_f16_f32" in atoms
    assert atoms_for(F16) == ("mma_m16n8k16_f16_f32",)


def test_f8_atoms_offer_staged_byte_slabs():
    """ldmatrix has no byte-fragment form on these arches, so the fp8 atoms' staged form is the
    cooperative byte-slab drain — the resolver OFFERS it on the copy transports (the refusal this
    replaced kept every fp8 arm on the transaction-bound gmem-direct path; the parity/legality
    battery is ``test_fp8_staged``)."""
    from emmy.compiler.ir.schedule import Stage
    from emmy.compiler.ir.schedule.staging import resolve_warp_stage

    _tile, _ctx, node = _f8_term()
    tile = Tile.parse(f"{K32}/f4x1/k4", Work.parse("w1x8")).at(Axis("m", Dim(512)), Axis("n", Dim(512)))
    inputs = {"a_bits": Tensor("a_bits", (512, 512), F8E4M3), "w_bits": Tensor("w_bits", (512, 512), F8E4M3)}
    for spec in ("d2/smem-async", "d2/smem-tma"):
        assert resolve_warp_stage(node, tile, Stage.parse(spec), 100 * 1024, inputs, k_axis=_tile.axis_of("k")) is not None


# ===================================================================
# CUDA: the kernel-level anchor + the W8A8 e2e (5090 / 4090)
# ===================================================================


def _bare_f8_linear_graph(m, n, k, out_dtype="f32"):
    """``from_f8(a8) @ from_f8(w8)ᵀ`` over raw-bit f8 INPUTS — the kernel-level anchor graph."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("a8", (m, k), "f8e4m3"), node_id="a8")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("w8", (n, k), "f8e4m3"), node_id="w8")
    ad = g.add_node(op=ElementwiseOp(op="from_f8e4m3"), inputs=["a8"], output=Tensor("a_dq", (m, k), "f16"))
    wd = g.add_node(op=ElementwiseOp(op="from_f8e4m3"), inputs=["w8"], output=Tensor("w_dq", (n, k), "f16"))
    g.add_node(op=LinearOp(), inputs=[ad, wd], output=Tensor("y", (m, n), out_dtype), node_id="y")
    g.inputs, g.outputs = ["a8", "w8"], ["y"]
    return g


@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(8, 9)
def test_k32_mma_matches_lut_reference_cuda():
    """The fragment-ABI anchor: fixed fp8 bits through the pinned k32 kernel vs the LUT-decode
    numpy reference. Two bit regimes: an EXACT one (A in {0, ±1}, B in one exponent band — every
    partial sum exactly representable, so even sm_89's reduced-precision accumulate and the f16
    store round nothing) and a random-bits one under the loose arch-covering gate."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 32, 64, 64
    rng = np.random.default_rng(11)
    backend = CudaBackend()
    with pinned_knobs({"TILE": f"{K32}/f2x2", "WORK": "w1x4", "REDUCE": "", "STAGE": ""}):
        compiled, kernels = compile_with_kernels(_bare_f8_linear_graph(m, n, k))
    native = [kernel for kernel in kernels.values() if _k32_products(kernel)]
    assert native, "no k32 mma kernel — the f8 pair did not reach the native fp8 tier"
    assert all((mma.ab_dtype, mma.c_dtype) == ("e4m3", "f32") for mma in _k32_products(native[0]))
    # The byte-gather fragment loads: both operands straight from global memory, raw bits into FP8 fragments.
    loads = statements(native[0], FragmentLoad)
    assert {load.role for load in loads} == {"a", "b"}
    assert all(not load.staged and load.src_dtype == load.dtype == F8E4M3 for load in loads)

    # exact regime
    abits = np.take(np.array([0x00, 0x38, 0xB8], dtype=np.uint8), rng.integers(0, 3, (m, k)))
    wbits = ((rng.integers(0, 256, (n, k)).astype(np.uint8)) & 0x87) | 0x30  # values in ±[2^-3, 2^-2)
    result, _ = backend.run(compiled, input_data={"a8": abits, "w8": wbits})
    y = result.outputs["y"].reshape(m, n).astype(np.float32)
    ref = decode_f8(abits, "f8e4m3").astype(np.float32) @ decode_f8(wbits, "f8e4m3").astype(np.float32).T
    np.testing.assert_array_equal(y, ref)

    # random-bits regime (small exponent band avoids f16-range overflow in the store path)
    abits = ((rng.integers(0, 256, (m, k)).astype(np.uint8)) & 0x87) | 0x30
    result, _ = backend.run(compiled, input_data={"a8": abits, "w8": wbits})
    y = result.outputs["y"].reshape(m, n).astype(np.float32)
    ref = decode_f8(abits, "f8e4m3").astype(np.float32) @ decode_f8(wbits, "f8e4m3").astype(np.float32).T
    denom = max(float(np.abs(ref).max()), 1e-9)
    # covers the f16 store rounding plus sm_89's reduced-precision accumulate (~3e-4 measured)
    assert float(np.abs(y - ref).max()) / denom < 2e-3


def _w8a8_graph(m, n, k):
    """The W8A8 static-activation-quantization form, all graph algebra: ``x_f8 = to_f8e4m3(x /
    act_scale)`` materialized (a second graph output pins the kernel boundary — the natural serving
    shape, one quantize feeding several projections), the linear consuming ``from_f8(x_f8) ·
    act_scale`` against the fp8 weight's decode-times-scale cone."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    sa = g.add_node(
        op=ConstantOp(name="p_sa", source_path="act.scale", source_shape=(1, 1), source_dtype="f32"),
        inputs=[],
        output=Tensor("p_sa", (1, 1), "f32"),
    )
    inv = g.add_node(op=ElementwiseOp(op="reciprocal"), inputs=[sa], output=Tensor("p_sa_inv", (1, 1), "f32"))
    inv_bc = broadcast_to(g, inv, (m, k))
    xs = g.add_node(op=ElementwiseOp(op="multiply"), inputs=["x", inv_bc], output=Tensor("x_scaled", (m, k), "f32"))
    x8 = g.add_node(op=ElementwiseOp(op="to_f8e4m3"), inputs=[xs], output=Tensor("x_f8", (m, k), "f8e4m3"), node_id="x_f8")
    xd = g.add_node(op=ElementwiseOp(op="from_f8e4m3"), inputs=[x8], output=Tensor("x_dq", (m, k), "f16"))
    sa_bc = broadcast_to(g, sa, (m, k))
    xa = g.add_node(op=ElementwiseOp(op="multiply"), inputs=[xd, sa_bc], output=Tensor("x_a", (m, k), "f16"))
    w = g.add_node(
        op=ConstantOp(name="p_w", source_path="layer.weight", source_shape=(n, k), source_dtype="f8e4m3"),
        inputs=[],
        output=Tensor("p_w_bits", (n, k), "f8e4m3"),
    )
    ws = g.add_node(
        op=ConstantOp(name="p_ws", source_path="layer.wscale", source_shape=(n, 1), source_dtype="f32"),
        inputs=[],
        output=Tensor("p_ws", (n, 1), "f32"),
    )
    wd = g.add_node(op=ElementwiseOp(op="from_f8e4m3"), inputs=[w], output=Tensor("p_w_dq", (n, k), "f16"))
    ws_bc = broadcast_to(g, ws, (n, k))
    g.add_node(op=ElementwiseOp(op="multiply"), inputs=[wd, ws_bc], output=Tensor("p_w", (n, k), "f16"), node_id="p_w")
    g.add_node(op=LinearOp(), inputs=[xa, "p_w"], output=Tensor("y", (m, n), F16), node_id="y")
    g.inputs, g.outputs = ["x"], ["y", "x_f8"]
    return g


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_w8a8_needs_the_gate_to_enumerate_cuda(monkeypatch):
    """Without ``FP8_MMA`` / ``FAST_MATH`` (and no TILE pin) the same graph compiles OFF the
    native fp8 tier — no k32 mma anywhere — and still matches the quantized reference through the
    scalar tier's per-element decode."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants

    monkeypatch.delenv("EMMY_FP8_MMA", raising=False)
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    m, n, k = 32, 512, 512
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 256, (n, k)).astype(np.uint8)
    bits[bits == 0x7F] = 0x00
    bits[bits == 0xFF] = 0x80
    wscale = (np.abs(rng.standard_normal((n, 1))) * 0.005 + 0.002).astype(np.float32)
    act_scale = np.array([[0.02]], dtype=np.float32)
    x = (rng.standard_normal((m, k)) * 0.05).astype(np.float16)

    backend = CudaBackend()
    compiled, kernels = compile_with_kernels(_w8a8_graph(m, n, k))
    assert not _k32_products(kernels), "the k32 atom enumerated without the precision gate"

    input_data: dict = {"x": x}
    input_data.update(bind_constants(compiled, {"act.scale": act_scale, "layer.wscale": wscale, "layer.weight": bits}))
    result, _ = backend.run(compiled, input_data=input_data)
    y = result.outputs["y"].reshape(m, n).astype(np.float32)
    xq = decode_f8(encode_f8(x.astype(np.float32) / act_scale, "f8e4m3"), "f8e4m3") * act_scale
    wq = decode_f8(bits, "f8e4m3").astype(np.float32) * wscale
    ref_q = xq.astype(np.float32) @ wq.T
    assert float(np.abs(y - ref_q).max()) / max(float(np.abs(ref_q).max()), 1e-9) < 2e-3
