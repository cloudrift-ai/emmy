"""The packed byte-slab stage — an NVFP4 weight staged as raw bytes plus its block scales.

A packed-pair weight reaches the tensor cores as a computed B: the checkpoint holds 4-bit codes
two per byte plus one e4m3 scale per 16 of them, and the birth-time speller rewrites the constant
into the decode algebra. The generic reading of that cone runs it per slab cell through the sync
compute-fill, which is correct and moves 16-bit weights. This is the specialized reading: the bits
copy VERBATIM into a byte slab (half the traffic of a 16-bit one), the block scales decode once per
block into a small companion slab, and the fragment drain does the decode-and-scale per element.

The scope is deliberately narrow — cp.async, an N-major packed weight of 16-value blocks under a
16-bit atom whose K step is that same 16 — and everything outside it declines back to the generic
reading rather than lowering something the drain is not written for.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import BF16, F8E4M3, F16, F32, F4E2M1x2
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.address import BYTE_SLAB_PAD
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Literal
from emmy.compiler.ir.kernel.ir import CpAsyncCopy, FragmentLoad, FragmentPromote, MmaSyncPtx, RegFragment, Smem, TmaLoad
from emmy.compiler.ir.pure import Fold
from emmy.compiler.ir.schedule import Stage, Tile, Work
from emmy.compiler.ir.schedule.packing import packed_readings
from emmy.compiler.ir.schedule.staging import resolve_warp_stage
from emmy.compiler.ir.stmt import Let, Load, parse_body
from tests.compiler.helpers import compile_with_kernels, literal_classic_context, requires_cuda, requires_sm, rootmost_cuts, statements
from tests.compiler.terms import contraction, projection


def _packed_drains(kernels, dtype: str = "f16") -> list:
    """The staged gathers of ``kernels`` that decode a slab of packed 4-bit pairs with its slab of block scales into
    ``dtype`` fragments: the packed drain."""
    return [
        load
        for load in statements(kernels, FragmentLoad)
        if load.staged and load.scale_buffer is not None and (load.src_dtype, load.dtype.name) == (F4E2M1x2, dtype)
    ]


def _slabs(kernels) -> dict[str, tuple[str, int]]:
    """Each shared slab of ``kernels`` as ``(dtype name, elements)``."""
    return {slab.name: (slab.dtype.name, int(np.prod(slab.extents))) for slab in statements(kernels, Smem)}


def _is_block_scaled(kernels) -> bool:
    """Whether a kernel holds the block-scaled ``m16n8k64`` product, its two scale registers beside the operands."""
    return any(tuple(mma.shape) == (16, 8, 64) and mma.sfa_frag and mma.sfb_frag for mma in statements(kernels, MmaSyncPtx))


K16 = "mma_m16n8k16_f16_f32"
K16_BF16 = "mma_m16n8k16_bf16_f32"
K32 = "mma_m16n8k32_e4m3_f32"


def _lit(v: int):
    return Literal(v, "int")


def _packed_cone(k: int, *, block: int = 16, k_last: bool = True, row: str = "n", prefix: str = "") -> Fold:
    """The NVFP4 speller's decode cone as the tile lowering sees it — flat reshape arithmetic over
    the checkpoint's three tensors, exactly the shape the whole-graph lowering produces (verified
    against it): a block-scale byte decoded and multiplied by the per-tensor scale, and a packed
    byte copied to an index that gathers the code pair's value.

    ``k_last=False`` swaps the bits load's index so the packed axis is the ROW — the layout the
    drain cannot read."""
    n, q = row, prefix
    flat = f"({n} * {k} + k)"
    byte = f"{flat} / 2 % {k // 2}"
    bits_index = f"{n}, {byte}" if k_last else f"{byte}, {n}"
    body = parse_body(
        f"""
        {q}in0 = load {q}w_scale_2[0, 0]
        {q}in1 = load {q}w_scale_bits[{n}, {flat} / {block} % {k // block}]
        {q}in2 = load {q}w_bits[{bits_index}]
        {q}v0 = from_f8e4m3({q}in1)
        {q}v1 = copy({q}in2)
        {q}v2 = multiply({q}in0, {q}v0)
        {q}in3 = load {q}w_f4_pairs[(int){q}v1, {flat} % 2]
        {q}v3 = multiply({q}in3, {q}v2)
        """
    )
    return projection(body=body)


def _node(*, m=512, n=4096, k=4096, block=16, a_dtype=F16, k_last=True):
    """``x[m, k] @ decode(packed w)`` — a contraction whose B is the packed decode cone."""
    axes = (Axis("m", Dim(m)), Axis("n", Dim(n)))
    (a,) = parse_body(f"{a_dtype.name} a = load x[m, k]")
    ka = Axis("k", Dim(k))
    node = contraction(ka, a, (_packed_cone(k, block=block, k_last=k_last), "acc"))
    inputs = {
        "x": Tensor("x", (m, k), a_dtype),
        "w_bits": Tensor("w_bits", (n, k // 2) if k_last else (k // 2, n), F4E2M1x2),
        "w_scale_bits": Tensor("w_scale_bits", (n, k // block), F8E4M3),
        "w_scale_2": Tensor("w_scale_2", (1, 1), F32),
        "w_f4_pairs": Tensor("w_f4_pairs", (256, 2), F16),
    }
    return node, inputs, axes, ka


def _packed(node, inputs) -> tuple:
    """``(B copy, pair)`` — the node's packed readings, the memo ``TileOp.packed_reading`` holds."""
    return packed_readings((node,), inputs)[id(node)]


def _tile(atom: str, spec: str, work: str, axes):
    return Tile.parse(f"{atom}/{spec}", Work.parse(work)).at(*axes)


# ===================================================================
# The node recognizer — one question, asked by three consumers
# ===================================================================


def test_match_packed_b_node_reads_the_cone_off_the_contraction():
    node, inputs, _axes, ka = _node()
    packed = _packed(node, inputs)[0]
    assert packed is not None
    assert packed.bits.input == "w_bits" and packed.table.input == "w_f4_pairs"
    assert str(packed.factor) == "v2" and packed.block == 16


def test_match_packed_b_node_declines_a_materialized_b():
    """An ordinary matmul has no cone to recognize — the packed reading never applies to it."""
    a, b = parse_body(
        """
        f16 a = load x[m, k]
        f16 wb = load w[n, k]
        """
    )
    node = contraction(Axis("k", Dim(4096)), a, (b, "acc"))
    inputs = {"x": Tensor("x", (512, 4096), F16), "w": Tensor("w", (4096, 4096), F16)}
    assert _packed(node, inputs)[0] is None


def test_match_packed_b_node_admits_a_computed_a():
    """A computed A beside the packed B MATCHES: the packed reading is about B's shape, not A's.

    A serving program fuses the input norm into its projections, so A arrives as a producer cone
    there. Declining that kept the packed weight off the whole serving path. A copies or
    compute-fills exactly as the smem fill decides (:func:`_atom._a_slab_operand`); only B differs."""
    node, inputs, _axes, ka = _node()
    coned = contraction(ka, _packed_cone(4096, row="m", prefix="a_"), *zip(node.operands[1:], node.combine.results, strict=True))
    assert _packed(coned, inputs)[0] is not None


# ===================================================================
# Several weight channels over one A — the byte slab per channel
# ===================================================================


def _two_channel_node(*, m=512, n=4096, k=4096, blocks=(16, 16)):
    """The W4A16 gate/up shape: one materialized 16-bit ``x[m, k]`` against TWO packed-decode
    weights, one accumulator each. What a quantized SwiGLU MLP binds to once its two projections
    fuse through the multiply they feed."""
    axes = (Axis("m", Dim(m)), Axis("n", Dim(n)))
    (a,) = parse_body("f16 a = load x[m, k]")
    ka = Axis("k", Dim(k))
    node = contraction(
        ka,
        a,
        (_packed_cone(k, block=blocks[0], prefix="g_"), "acc0"),
        (_packed_cone(k, block=blocks[1], prefix="u_"), "acc1"),
    )
    inputs = {"x": Tensor("x", (m, k), F16)}
    for q, block in zip(("g_", "u_"), blocks, strict=True):
        inputs |= {
            f"{q}w_bits": Tensor(f"{q}w_bits", (n, k // 2), F4E2M1x2),
            f"{q}w_scale_bits": Tensor(f"{q}w_scale_bits", (n, k // block), F8E4M3),
            f"{q}w_scale_2": Tensor(f"{q}w_scale_2", (1, 1), F32),
            f"{q}w_f4_pairs": Tensor(f"{q}w_f4_pairs", (256, 2), F16),
        }
    return node, inputs, axes, ka


def test_match_packed_b_node_reads_every_channel_in_order():
    """Arity is not a shape the reading declines: a node folding two packed weights over one A
    reads as one packed B per channel, in channel order, sharing one block extent."""
    node, inputs, _axes, _ka = _two_channel_node()
    packed = _packed(node, inputs)[0]
    assert packed is not None and packed.block == 16 and packed.per_byte == 2
    assert [ch.bits.input for ch in packed.channels] == ["g_w_bits", "u_w_bits"]
    assert [str(ch.factor) for ch in packed.channels] == ["g_v2", "u_v2"]
    assert packed.bits.input == "g_w_bits"  # the shared facts are read off the first channel


def test_match_packed_b_node_declines_channels_that_disagree_on_block():
    """One slab geometry per node: two weights whose scales span different blocks keep the
    generic computed-B reading rather than staging one of them at the other's block."""
    node, inputs, _axes, _ka = _two_channel_node(blocks=(16, 32))
    assert _packed(node, inputs)[0] is None


def test_packed_channels_read_their_own_result_of_a_shared_producer():
    node, inputs, axes, ka = _two_channel_node()
    weights = node.operands[1:]
    producer = projection(
        body=tuple(stmt for edge in weights for stmt in edge.lower(axes=())),
        results=tuple(edge.exposes[0] for edge in weights),
    )
    node = node.replace(operands=(node.operands[0], producer))
    assert len(node.operands) == 2 and len(node.channel_operands()) == 2
    packed = _packed(node, inputs)[0]
    assert packed is not None
    assert [channel.bits.input for channel in packed.channels] == ["g_w_bits", "u_w_bits"]
    assert [str(channel.factor) for channel in packed.channels] == ["g_v2", "u_v2"]
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is not None


def test_two_channels_resolve_both_copy_transports_and_size_a_slab_per_channel():
    """The budget is the A slab plus one padded byte slab PER CHANNEL per ring slot, plus one
    single-buffer scale slab per channel on top. Sizing for one channel would admit a ring the
    second channel's slabs overflow."""
    node, inputs, axes, ka = _two_channel_node()
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    bk_elems = tile.bk * 16
    slot = tile.m.tile * bk_elems * 2 + 2 * tile.n.tile * (bk_elems // 2 + BYTE_SLAB_PAD)
    scale = 2 * tile.n.tile * (bk_elems // 16) * 2
    for spec in ("d2/smem-async", "d2/smem-tma"):
        st = resolve_warp_stage(node, tile, Stage.parse(spec), 100 * 1024, inputs, k_axis=ka)
        assert st is not None and st.bk_elems == bk_elems and st.transport == spec.split("/")[1], spec
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), scale + 2 * slot, inputs, k_axis=ka).depth == 2
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), scale + 2 * slot - 1, inputs, k_axis=ka).depth == 1
    # The single-channel budget for the same tile fits in half the weight-side bytes: a resolver
    # still sizing one channel would grant depth 2 here.
    one_slot = tile.m.tile * bk_elems * 2 + tile.n.tile * (bk_elems // 2 + BYTE_SLAB_PAD)
    one_scale = tile.n.tile * (bk_elems // 16) * 2
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), one_scale + 2 * one_slot, inputs, k_axis=ka).depth == 1


def test_the_offer_puts_the_copy_transports_beside_the_fill_on_a_two_channel_node():
    """The two-channel packed node is offered the byte-slab transports beside the compute fill, as
    the single-channel node is — the offer asks the reading, and the reading now answers for it."""
    node, inputs, axes, ka = _two_channel_node()
    rows = _rows(node, inputs, axes, ka)
    assert any(_transport(r) == "smem" for r in rows), rows
    assert any(_transport(r) == "smem-async" for r in rows), rows


def _nvfp4_gate_up_graph(tmp_path, *, m, n, k):
    """``(x @ dequant(g)ᵀ) * (x @ dequant(u)ᵀ)`` over a synthetic two-weight NVFP4 checkpoint —
    the shape whose two projections fuse into one two-channel contraction. Returns the graph and
    each weight's stored tensors."""
    import torch

    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.frontend.ir import MatmulOp, TransposeOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.loader.quant import spell_quantized_constants
    from tests.compiler.loader.test_quant import _FP4_MODELOPT_QC, _fp8_tensor, _write_checkpoint

    rng = np.random.default_rng(7)
    weights = {}
    tensors = {}
    for name in ("g", "u"):
        packed = rng.integers(0, 256, (n, k // 2)).astype(np.uint8)
        scale_bits = rng.integers(0, 0x7F, (n, k // 16)).astype(np.uint8)
        s2 = np.array(0.25, dtype=np.float32)
        weights[name] = (packed, scale_bits, s2)
        tensors |= {
            f"{name}.weight": torch.from_numpy(packed),
            f"{name}.weight_scale": _fp8_tensor(scale_bits),
            f"{name}.weight_scale_2": torch.tensor(float(s2), dtype=torch.float32),
        }
    _write_checkpoint(tmp_path, tensors, quant_config={**_FP4_MODELOPT_QC, "ignore": ["lm_head"]})
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    products = []
    for name in ("g", "u"):
        w = g.add_node(
            op=ConstantOp(name=name, source_path=f"{name}.weight", source_shape=(n, k), source_dtype="f16"),
            inputs=[],
            output=Tensor(name, (n, k), "f16"),
            node_id=name,
        )
        wt = g.add_node(op=TransposeOp(axes=(1, 0)), inputs=[w], output=Tensor(f"{name}t", (k, n), "f16"))
        products.append(g.add_node(op=MatmulOp(), inputs=["x", wt], output=Tensor(f"y_{name}", (m, n), "f16"), node_id=f"y_{name}"))
    y = g.add_node(op=ElementwiseOp("multiply"), inputs=products, output=Tensor("y", (m, n), "f16"), node_id="y")
    g.inputs, g.outputs = ["x"], [y]
    assert spell_quantized_constants(g, str(tmp_path)) == 2
    return g, weights


def test_two_spelled_weights_lower_to_one_kernel_with_a_byte_slab_per_channel(tmp_path):
    """The whole path, structurally: two spelled NVFP4 matmuls over one activation, fused through
    the multiply they feed, emit ONE kernel with one f16 A slab and, per channel, its own raw byte
    slab and its own decoded scale slab."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_gate_up_graph(tmp_path, m=32, n=128, k=128)
    with pinned_knobs(PACKED_PINS):
        _, kernels = compile_with_kernels(g, ctx=Context.from_target((8, 9)))
    assert len(kernels) == 1, "the two projections must stay one kernel"
    assert _packed_drains(kernels)
    # Channel 0 keeps the bare slab names; channel 1 gets its own bits and scale slabs.
    slabs = _slabs(kernels)
    assert slabs["_b_smem"] == slabs["_b_x1_smem"] == ("f4e2m1x2", 4096)
    assert slabs["_bs_smem"] == slabs["_b_x1s_smem"] == ("f16", 128)
    assert [name for name in slabs if name.startswith("_a")] == ["_a_smem"] and slabs["_a_smem"][0] == "f16", "one shared A slab"


@pytest.mark.parametrize(
    ("m", "n", "k", "stage"),
    [
        (32, 128, 128, "d2/smem-async"),
        (4, 2048, 2048, "d2/smem-async"),
        pytest.param(32, 128, 128, "d2/smem-tma", marks=requires_sm(9)),
    ],
)
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_the_two_channel_packed_drain_matches_the_decoded_oracle(tmp_path, m, n, k, stage):
    """Numerical parity on the device: the two-channel kernel equals
    ``(x @ dequantize_nvfp4(g)ᵀ) * (x @ dequantize_nvfp4(u)ᵀ)`` under both copy transports.

    The bound is the single-channel test's, loosened for the product: each factor carries the
    f16 fragment error, and the product roughly doubles the relative error."""
    import torch  # noqa: F401 — the checkpoint writer needs it importable

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import dequantize_nvfp4
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, weights = _nvfp4_gate_up_graph(tmp_path, m=m, n=n, k=k)
    rng = np.random.default_rng(11)
    # The output is an f16 PRODUCT of two dot products, so its magnitude grows with k twice over;
    # the activation shrinks with k to keep every element inside the f16 range.
    x = (rng.standard_normal((m, k)) * (0.05 * 128 / k)).astype(np.float16)

    backend = CudaBackend()
    with pinned_knobs(_packed_pins("f16", stage)):
        compiled, kernels = compile_with_kernels(g)
    assert len(kernels) == 1 and "_b_x1_smem" in _slabs(kernels), "the packed pins did not reach the two-channel byte-slab drain"
    if stage.endswith("tma"):
        assert statements(kernels, TmaLoad) and not statements(kernels, CpAsyncCopy), "the TMA pin must box-copy, not cp.async"

    constants = {}
    for name, (packed, scale_bits, s2) in weights.items():
        constants |= {f"{name}.weight": packed, f"{name}.weight_scale": scale_bits, f"{name}.weight_scale_2": s2}
    data = bind_constants(compiled, constants)
    result, _ = backend.run(compiled, input_data={**data, "x": x})
    y = result.outputs[compiled.outputs[0]].reshape(m, n).astype(np.float32)

    x_ref = x.astype(np.float32)
    ref = np.prod([x_ref @ dequantize_nvfp4(*weights[name]).T for name in ("g", "u")], axis=0)
    denom = max(float(np.abs(ref).max()), 1e-9)
    assert float(np.abs(y - ref).max()) / denom < 2e-3


# ===================================================================
# The stage resolver
# ===================================================================


def test_a_computed_a_still_resolves_the_byte_slab():
    """The matcher admitting a computed A is only half of it — the resolver must grant the stage too.

    Otherwise the recognizer says yes and the row still never reaches the materializer, which is
    the shape of the bug this replaced: a serving projection sits behind a fused norm, so its A is
    a cone, and the byte slab has to survive that all the way to a resolved stage."""
    node, inputs, axes, ka = _node()
    coned = contraction(ka, _packed_cone(4096, row="m", prefix="a_"), *zip(node.operands[1:], node.combine.results, strict=True))
    assert _packed(coned, inputs)[0] is not None
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    st = resolve_warp_stage(coned, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka)
    assert st is not None and st.transport == "smem-async", "a computed A must not lose the byte slab"


@pytest.mark.parametrize(("atom", "a_dtype"), [(K16, F16), (K16_BF16, BF16)])
def test_packed_b_resolves_the_cp_async_byte_slab(atom, a_dtype):
    """cp.async resolves and carries the chunk's LOGICAL K width — the byte halving is the slab's
    geometry, not the schedule's K step. Both 16-bit float fragments hold every e2m1 value
    exactly, so both resolve."""
    node, inputs, axes, ka = _node(a_dtype=a_dtype)
    tile = _tile(atom, "f2x2/k2", "w1x4", axes)
    for spec in ("d1/smem-async", "d2/smem-async", "d2/smem-async/p2"):
        st = resolve_warp_stage(node, tile, Stage.parse(spec), 100 * 1024, inputs, k_axis=ka)
        assert st is not None, spec
        assert st.bk_elems == tile.bk * 16 and st.transport == "smem-async"


def test_packed_b_declines_the_compute_fill():
    """The compute fill has nothing to copy under, so the byte slab declines it and the cone takes
    the generic reading instead. (The transport ``split`` case that used to sit here went away with
    ``Stage.split``, which existed only for the warp-flash stream.)"""

    node, inputs, axes, ka = _node()
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    for spec in ("d1/smem",):
        assert resolve_warp_stage(node, tile, Stage.parse(spec), 100 * 1024, inputs, k_axis=ka) is None, spec


def test_packed_b_resolves_tma_with_dense_byte_rows():
    """A TMA box deposits dense, so the byte slab carries no row pad — and the budget must size it
    that way, or the stage claims smem it does not use."""
    node, inputs, axes, ka = _node()
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    bk_elems = tile.bk * 16
    dense = tile.m.tile * bk_elems * 2 + tile.n.tile * (bk_elems // 2)
    scale = tile.n.tile * (bk_elems // 16) * 2
    st = resolve_warp_stage(node, tile, Stage.parse("d2/smem-tma"), 100 * 1024, inputs, k_axis=ka)
    assert st is not None and st.transport == "smem-tma" and st.bk_elems == bk_elems
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-tma"), scale + 2 * dense, inputs, k_axis=ka).depth == 2
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-tma"), scale + 2 * dense - 1, inputs, k_axis=ka).depth == 1
    # The cp.async sibling needs strictly more for the same depth — that is exactly the pad.
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), scale + 2 * dense, inputs, k_axis=ka).depth == 1


def test_packed_b_declines_tma_beyond_the_box_limit():
    """Every TMA box dim must fall inside the hardware's 256; a wide N tile does not."""
    node, inputs, axes, ka = _node()
    wide = _tile(K16, "f2x8/k2", "w1x8", axes)  # tile_n = 8*8*8 = 512
    assert wide.n.tile > 256
    assert resolve_warp_stage(node, wide, Stage.parse("d2/smem-tma"), 400 * 1024, inputs, k_axis=ka) is None


def test_packed_b_budget_carries_the_row_pad_and_the_scale_slab():
    """The budget is the A slab plus the PADDED byte rows per ring slot, plus one single-buffer
    scale slab on top — the scale fill is compute, so ringing it buys no overlap."""
    node, inputs, axes, ka = _node()
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    bk_elems = tile.bk * 16
    slot = tile.m.tile * bk_elems * 2 + tile.n.tile * (bk_elems // 2 + BYTE_SLAB_PAD)
    scale = tile.n.tile * (bk_elems // 16) * 2
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), scale + 2 * slot, inputs, k_axis=ka).depth == 2
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), scale + 2 * slot - 1, inputs, k_axis=ka).depth == 1
    assert resolve_warp_stage(node, tile, Stage.parse("d1/smem-async"), scale + slot - 1, inputs, k_axis=ka) is None
    # Sizing the slot without the pad, or forgetting the scale slab, would each admit this budget.
    dense = tile.m.tile * bk_elems * 2 + tile.n.tile * (bk_elems // 2)
    assert resolve_warp_stage(node, tile, Stage.parse("d1/smem-async"), dense, inputs, k_axis=ka) is None


def test_packed_b_declines_a_k_strided_layout():
    """The drain reads N-major rows. A packed weight stored K-major has no fragment loader here."""
    node, inputs, axes, ka = _node(k_last=False)
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None


@pytest.mark.parametrize(("pad", "staged"), [(16, True), (8, False)], ids=["16B-pad", "8B-pad"])
def test_packed_b_stages_on_cp_async_only_when_its_rows_keep_the_16_byte_grid(pad, staged):
    """A bits row ``pad`` bytes wider than ``K / 2`` puts weight row ``n`` at ``n · (K / 2 + pad)``, so its 16 B
    copies stay on the 16 B grid only when the pitch does."""
    node, inputs, axes, ka = _node()
    bits = inputs["w_bits"]
    inputs = {**inputs, "w_bits": Tensor("w_bits", (bits.shape[0], bits.shape[1].as_static() + pad), F4E2M1x2)}
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    assert _packed(node, inputs)[0] is not None
    st = resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka)
    assert (st is not None) is staged


def test_packed_b_declines_a_block_the_drain_does_not_read():
    """The drain's scale column is ``K >> 4``; a 32-value block would read the wrong scale."""
    node, inputs, axes, ka = _node(block=32)
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    assert _packed(node, inputs)[0].block == 32
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None


def test_packed_b_declines_a_non_16_bit_atom():
    """The value table and the scale multiply are 16-bit floats. The fp8 atoms are neither."""
    node, inputs, axes, ka = _node()
    assert (
        resolve_warp_stage(node, _tile(K32, "f2x2/k2", "w1x4", axes), Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None
    )


def test_packed_b_declines_when_a_and_the_atom_disagree():
    """A is byte-copied into the atom's own slab; a bf16 A under an f16 atom would deposit the
    wrong bits, and the two dtypes are the same width so nothing else catches it."""
    node, inputs, axes, ka = _node(a_dtype=BF16)
    assert (
        resolve_warp_stage(node, _tile(K16, "f2x2/k2", "w1x4", axes), Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None
    )


def test_packed_b_declines_a_mismatched_a():
    """A is byte-copied into the atom's own slab, so it must already carry the atom's dtype."""
    node, inputs, axes, ka = _node(a_dtype=F32)
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None


def test_packed_b_declines_a_byte_row_under_sixteen():
    """A byte row of ``bk_elems / 2`` must stay 16-divisible: the fill copies 16 B chunks and a
    chunk never straddles a row. ``k1`` leaves 8 bytes."""
    node, inputs, axes, ka = _node()
    assert resolve_warp_stage(node, _tile(K16, "f2x2", "w1x4", axes), Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is None


# ===================================================================
# The schedule's offer
# ===================================================================


def _rows(node, inputs, axes, ka, pins=None):
    """The ``STAGE`` rows the schedule offers this node at a warp tile, as resolved spellings."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import Placement, TileOp
    from emmy.compiler.ir.tile.ir import OutputSpec

    # One store per carried state: the single-channel node exposes ``acc``, a two-channel one
    # ``acc0`` and ``acc1``, and the kernel writes each to its own output.
    specs = tuple(OutputSpec(write=parse_body(f"y{i or ''}[m, n] = {state}")[0]) for i, state in enumerate(node.combine.results))
    op = TileOp(
        op=projection((node,)),
        place=Placement(free=axes),
        axes=(*axes, ka),
        inputs=inputs,
        output_specs=specs,
    )
    ctx = Context.from_target((8, 9))
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    from emmy.compiler.ir.schedule.classic import ClassicProblem

    offers = ClassicProblem(op, ctx)
    # Construction canonicalizes the tree, so a node built from shared cones may come back as a
    # fresh object; the kernel has one contraction either way, and that is the site.
    try:
        site = op.node_id(node)
    except KeyError:
        (site,) = op.contractions.keys()
    context = literal_classic_context(
        op,
        ctx,
        kernel=offers.kernel_site.kernels,
        nodes={s.id: (tuple(c for c in s.nodes if c.tile == tile.choice) if s.id == site else s.nodes) for s in offers.node_sites},
        edges={edge: offers.node_site(edge[0]).edges for edge in op.edge_sites},
    )
    rows = [
        next(iter(support.edges.values())).stage.spell()
        for support in [support for choice in context.problem.node_site(site).choices for support in choice.supports]
    ]
    pin = (pins or {}).get("STAGE")
    return [row for row in rows if pin is None or row == pin]


def _transport(row: str) -> str:
    """The transport of a spelled row (``d2/smem-async/p2`` -> ``smem-async``).

    Compared exactly, never by substring: ``smem`` is a prefix of ``smem-async``, so ``in`` would
    call every byte-slab row a compute fill."""
    return row.split("/")[1]


def test_the_offer_puts_the_byte_slab_beside_the_compute_fill():
    """The compute-fill and byte-slab readings are independent edge-domain siblings."""
    node, inputs, axes, ka = _node()
    rows = _rows(node, inputs, axes, ka)
    assert any(_transport(r) == "smem" for r in rows), rows
    assert any(_transport(r).startswith("smem-") for r in rows), rows


def test_the_offer_adds_no_compute_fill_depth_the_fill_did_not_ask_for():
    """A copy move the byte slab declines falls through to the compute fill at that move's depth, so
    a packed node was picking up d3 and d4 fills nobody offers. The fill names its own depths.

    The byte-slab rows themselves carry whatever depths fit the budget — enumerating those is the
    schedule's job, and evidence picks between them."""
    node, inputs, axes, ka = _node()
    fills = {r for r in _rows(node, inputs, axes, ka) if _transport(r) == "smem"}
    assert fills and all(r.startswith(("d1", "d2")) for r in fills), sorted(fills)


def test_a_generic_cone_offers_only_the_compute_fill():
    """A cone the byte slab declines is unchanged: its rows are the compute-fill depths alone."""
    node, inputs, axes, ka = _node(block=32)
    assert all(_transport(r) == "smem" for r in _rows(node, inputs, axes, ka))


def test_a_cp_pin_names_the_byte_slab_and_a_sync_pin_the_compute_fill():
    node, inputs, axes, ka = _node()
    assert _rows(node, inputs, axes, ka, {"STAGE": "d2/smem-async"}) == ["d2/smem-async"]
    assert all(_transport(r) == "smem" for r in _rows(node, inputs, axes, ka, {"STAGE": "d2/smem"}))


# ===================================================================
# The whole lowering: the spelled checkpoint through to PTX
# ===================================================================


def _nvfp4_matmul_graph(tmp_path, *, m, n, k, dtype="f16"):
    """``x[m, k] @ dequant(w)ᵀ`` over a synthetic NVFP4 checkpoint; returns the graph + weights.

    ``dtype`` is the element type the trace promises — the weight constant's, the activation's and
    the output's, exactly as a checkpoint's own config would set it. Qwen models trace bf16."""
    import torch

    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.frontend.ir import MatmulOp, TransposeOp
    from emmy.compiler.loader.quant import spell_quantized_constants
    from tests.compiler.loader.test_quant import _FP4_MODELOPT_QC, _fp8_tensor, _write_checkpoint

    rng = np.random.default_rng(7)
    packed = rng.integers(0, 256, (n, k // 2)).astype(np.uint8)
    scale_bits = rng.integers(0, 0x7F, (n, k // 16)).astype(np.uint8)
    s2 = np.array(0.25, dtype=np.float32)
    _write_checkpoint(
        tmp_path,
        {
            "layer.weight": torch.from_numpy(packed),
            "layer.weight_scale": _fp8_tensor(scale_bits),
            "layer.weight_scale_2": torch.tensor(float(s2), dtype=torch.float32),
        },
        quant_config={**_FP4_MODELOPT_QC, "ignore": ["lm_head"]},
    )
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), dtype), node_id="x")
    w = g.add_node(
        op=ConstantOp(name="w", source_path="layer.weight", source_shape=(n, k), source_dtype=dtype),
        inputs=[],
        output=Tensor("w", (n, k), dtype),
        node_id="w",
    )
    wt = g.add_node(op=TransposeOp(axes=(1, 0)), inputs=[w], output=Tensor("wt", (k, n), dtype))
    y = g.add_node(op=MatmulOp(), inputs=["x", wt], output=Tensor("y", (m, n), dtype), node_id="y")
    g.inputs, g.outputs = ["x"], [y]
    assert spell_quantized_constants(g, str(tmp_path)) == 1
    return g, (packed, scale_bits, s2)


def _packed_pins(dtype="f16", stage="d2/smem-async"):
    atom = K16 if dtype == "f16" else K16_BF16
    # ``PLACE=fuse`` keeps the decode cone INSIDE the matmul, which is the whole subject here: a
    # cut lifts the weight into its own kernel and the consumer reads a materialized 16-bit tile,
    # so there is no packed operand left for a ``STAGE`` pin to name.
    return {"PLACE": "fuse", "TILE": f"{atom}/f2x2/k2", "WORK": "w1x4", "REDUCE": "", "STAGE": stage}


PACKED_PINS = _packed_pins()


def test_the_spelled_checkpoint_lowers_to_the_packed_drain(tmp_path):
    """The whole path, structurally: a spelled NVFP4 matmul under the packed pins emits three
    slabs — the f16 A tile, the raw packed bytes, the decoded block scales — and a drain that
    reads the last two together. No decoded weight is ever materialized."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_matmul_graph(tmp_path, m=32, n=128, k=128)
    with pinned_knobs(PACKED_PINS):
        lowered, kernels = compile_with_kernels(g, ctx=Context.from_target((8, 9)))
    assert _packed_drains(kernels) and not _packed_drains(kernels, "bf16")
    # tile_n=64 rows of (bk_elems/2 = 16) bytes + the 16 B pad, two ring slots; the scale slab is
    # 64 rows of bk = 2, single-buffer.
    slabs = _slabs(kernels)
    assert slabs["_b_smem"] == ("f4e2m1x2", 4096)
    assert slabs["_bs_smem"] == ("f16", 128)


def test_a_bf16_checkpoint_lowers_to_the_bf16_packed_drain(tmp_path):
    """The same path at bf16, which is what Qwen models trace: the bf16 drain, its own value
    table, and a bf16 scale slab. The value table differs only in its constants — every e2m1
    value is exact in bf16 too."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_matmul_graph(tmp_path, m=32, n=128, k=128, dtype="bf16")
    with pinned_knobs(_packed_pins("bf16")):
        lowered, kernels = compile_with_kernels(g, ctx=Context.from_target((8, 9)))
    assert _packed_drains(kernels, "bf16") and not _packed_drains(kernels, "f16")
    assert _slabs(kernels)["_bs_smem"] == ("bf16", 128)


@pytest.mark.parametrize("place", ["fuse", "cut"])
def test_a_pair_table_lookup_is_computed_not_read(tmp_path, place):
    """Outside the packed drain, the value table a packed pair decodes through is never indexed: a Volta card has no
    packed drain, and its every NVFP4 kernel computes each lookup from the code, inside the matmul or in the decode cut
    out of it."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_matmul_graph(tmp_path, m=4, n=128, k=128)
    ctx = Context.from_target((7, 0))
    with pinned_knobs({"PLACE": "fuse"} if place == "fuse" else rootmost_cuts(g, ctx)):
        lowered = Pipeline.build(CUDA_PASSES).run(g, ctx=ctx)
    # A ``Load`` of the pair table is a lookup computed from its index, which the PTX compiler's tests hold: the
    # kernel compiles for the card.
    assert any(getattr(node.op, "kernel_source", None) for node in lowered.nodes.values())


def test_a_pair_table_is_known_by_its_values():
    """The format's table in every type it is built in, and nothing else: not a table of other values computed by the same
    decode, and not an input, whose values the program does not say."""
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.loader.binder import is_f4_pair_table

    graph = Graph()
    for dtype in (F16, BF16, F32):
        _pair_table(graph, Tensor(f"table_{dtype.name}", (256, 2), dtype))
        _pair_table(graph, Tensor(f"twice_{dtype.name}", (256, 2), dtype), factor=2.0)
    graph.add_node(InputOp(), [], Tensor("input", (256, 2), F16), node_id="input")
    assert {name for name, node in graph.nodes.items() if is_f4_pair_table(node)} == {"table_f16", "table_bf16", "table_f32"}


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_computed_pair_lookup_matches_the_decoded_oracle(tmp_path):
    """The computed lookup on the device: the decode cut into its own kernel feeds the matmul the same values the
    table holds, so the product equals ``x @ dequantize_nvfp4(w)ᵀ`` up to the matmul's own rounding.

    Fast math is pinned off, so the matmul accumulates in f32. Its own rounding is then the f16 output's, at most
    half an ulp: 2^-11 (4.9e-4) of the largest output. Left on, a consumer card offers the f16-accumulate atom,
    whose error here is 1.0e-3, and the prior picks it at ``-O1`` (its own test is the f16-accumulate drain's)."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import dequantize_nvfp4
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 4, 256, 256
    g, (packed, scale_bits, s2) = _nvfp4_matmul_graph(tmp_path, m=m, n=n, k=k)
    x = (np.random.default_rng(11).standard_normal((m, k)) * 0.05).astype(np.float16)
    backend = CudaBackend()
    with pinned_knobs({**rootmost_cuts(g), "FAST_MATH": False}):
        compiled = backend.compile(g)
    data = bind_constants(compiled, {"layer.weight": packed, "layer.weight_scale": scale_bits, "layer.weight_scale_2": s2})
    result, _ = backend.run(compiled, input_data={**data, "x": x})
    y = np.asarray(result.outputs[compiled.outputs[0]]).reshape(m, n).astype(np.float32)
    ref = x.astype(np.float32) @ dequantize_nvfp4(packed, scale_bits, s2).T
    assert float(np.abs(y - ref).max()) / max(float(np.abs(ref).max()), 1e-9) < 1e-3


@pytest.mark.parametrize(("stage", "packed"), [("d2/smem-async", True), ("d1/smem", False)])
def test_the_row_features_the_width_the_weight_really_moves(tmp_path, stage, packed):
    """What tells the priors these two rows are not one kernel with a different transport: on the
    byte slab the weight reaches the slab 4 bits per element, on the compute fill 16. The packed
    dtype alone cannot say it — both rows carry it — so the feature is its product with the
    row's async stage."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
    from emmy.compiler.pipeline.search.features import Featurizer, stamps
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_matmul_graph(tmp_path, m=32, n=128, k=128)
    ctx = Context.from_target((8, 9))
    with pinned_knobs({**PACKED_PINS, "STAGE": stage}):
        lowered = Pipeline.build(CUDA_PASSES).run(g, ctx=ctx)
        op = next(node.op for node in lowered.nodes.values() if "TILE" in (getattr(node.op, "knobs", None) or {}))
        assert stamps(op)["S_dtype_f4e2m1x2"] == 1.0, "the kernel reads the packed weight either way"
        assert Featurizer.of(ctx).features(op, op.knobs).get("MMA_b_store_bits") == (4.0 if packed else None)


@requires_cuda
@pytest.mark.parametrize(
    ("dtype", "m", "n", "k", "tol", "stage"),
    [
        ("f16", 32, 128, 128, 1e-3, "d2/smem-async"),
        ("f16", 4, 2048, 2048, 1e-3, "d2/smem-async"),
        ("bf16", 32, 128, 128, 6e-3, "d2/smem-async"),
        pytest.param("f16", 32, 128, 128, 1e-3, "d2/smem-tma", marks=requires_sm(9)),
        pytest.param("bf16", 32, 128, 128, 6e-3, "d2/smem-tma", marks=requires_sm(9)),
    ],
)
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_the_packed_drain_matches_the_decoded_oracle(tmp_path, dtype, m, n, k, tol, stage):
    """Numerical parity on the device: the packed kernel equals ``x @ dequantize_nvfp4(w)ᵀ``.

    Both a compute-shaped and a decode-shaped matmul at f16, since the decode shape is where the
    weight traffic dominates, the bf16 fragment, and both copy transports — a TMA box deposits
    dense where cp.async pads, so the two drains read different row strides. Each bound is roughly 3x the measured error
    on a 4090 (f16 2.5e-4, bf16 2.1e-3); bf16's is the looser one because bf16 carries 8 mantissa
    bits against f16's 11 — the format's own precision, not the drain's."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import dequantize_nvfp4
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, (packed, scale_bits, s2) = _nvfp4_matmul_graph(tmp_path, m=m, n=n, k=k, dtype=dtype)
    rng = np.random.default_rng(11)
    # numpy has no bf16, so a bf16 activation crosses as its uint16 bits and the output comes back
    # the same way — the convention every bf16 device test here follows.
    if dtype == "bf16":
        xt = (torch.from_numpy(rng.standard_normal((m, k))) * 0.05).to(torch.bfloat16)
        x, x_ref = xt.view(torch.uint16).numpy(), xt.float().numpy()
    else:
        x = (rng.standard_normal((m, k)) * 0.05).astype(np.float16)
        x_ref = x.astype(np.float32)

    backend = CudaBackend()
    with pinned_knobs(_packed_pins(dtype, stage)):
        compiled, kernels = compile_with_kernels(g)
    assert _packed_drains(kernels, dtype), "the packed pins did not reach the byte-slab drain"
    if stage.endswith("tma"):
        assert statements(kernels, TmaLoad) and not statements(kernels, CpAsyncCopy), "the TMA pin must box-copy, not cp.async"

    data = bind_constants(compiled, {"layer.weight": packed, "layer.weight_scale": scale_bits, "layer.weight_scale_2": s2})
    result, _ = backend.run(compiled, input_data={**data, "x": x})
    out = result.outputs[compiled.outputs[0]].reshape(m, n)
    if dtype == "bf16":
        y = torch.from_numpy(np.asarray(out).astype(np.uint16)).view(torch.bfloat16).float().numpy()
    else:
        y = out.astype(np.float32)

    ref = x_ref @ dequantize_nvfp4(packed, scale_bits, s2).T
    denom = max(float(np.abs(ref).max()), 1e-9)
    assert float(np.abs(y - ref).max()) / denom < tol


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, packed-slice): a slice of a split contraction reads its packed weight at an index the "
        "packed reading does not tell, so no stage of its bytes is offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(9)
def test_the_packed_drain_stages_a_batched_activation_over_tma(tmp_path):
    """A leading unit batch axis on A — the shape every ``emmy compile --layer`` trace carries
    (``[1, seq, K]``) — must box the TMA descriptor at FULL rank. ``_a_slab_operand`` used to
    leave the box at the 2-D slab shape while ``_box_origin`` yielded the full-rank origin, so
    the emitted copy carried more coordinates than the descriptor's encoded rank; TMA treats
    that as an invalid tensor map and the kernel raised ILLEGAL INSTRUCTION from its first
    thread (UTMALDG.4D over a rank-3 map, found by the layer-0 W4A4 parity run). The staged
    matmul tests were all 2-D, and the cp.async transport indexes flat rather than boxing,
    which is why only TMA faulted."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import dequantize_nvfp4, spell_quantized_constants
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from tests.compiler.loader.test_quant import _FP4_MODELOPT_QC, _fp8_tensor, _write_checkpoint

    m, n, k = 16, 1024, 4096
    rng = np.random.default_rng(7)
    packed = rng.integers(0, 256, (n, k // 2)).astype(np.uint8)
    scale_bits = rng.integers(0, 0x7F, (n, k // 16)).astype(np.uint8)
    s2 = np.array(0.25, dtype=np.float32)
    _write_checkpoint(
        tmp_path,
        {
            "layer.weight": torch.from_numpy(packed),
            "layer.weight_scale": _fp8_tensor(scale_bits),
            "layer.weight_scale_2": torch.tensor(float(s2), dtype=torch.float32),
        },
        quant_config={**_FP4_MODELOPT_QC, "ignore": ["lm_head"]},
    )
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1, m, k), "f16"), node_id="x")
    w = g.add_node(
        op=ConstantOp(name="w", source_path="layer.weight", source_shape=(n, k), source_dtype="f16"),
        inputs=[],
        output=Tensor("w", (n, k), "f16"),
        node_id="w",
    )
    g.add_node(op=LinearOp(), inputs=["x", w], output=Tensor("y", (1, m, n), "f16"), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    assert spell_quantized_constants(g, str(tmp_path)) == 1

    x = (np.random.default_rng(3).standard_normal((1, m, k)) * 0.05).astype(np.float16)
    backend = CudaBackend()
    with pinned_knobs(
        {
            "TILE": "mma_m16n8k16_f16_f32/f2x4/k8",
            "WORK": "w1x1",
            "REDUCE": "g8k",
            "STAGE": "d1/smem-tma",
            "PLACE": "fuse",
        }
    ):
        compiled, kernels = compile_with_kernels(g)
    assert _packed_drains(kernels), "the packed pins did not reach the byte-slab drain"
    data = bind_constants(compiled, {"layer.weight": packed, "layer.weight_scale": scale_bits, "layer.weight_scale_2": s2})
    result, _ = backend.run(compiled, input_data={**data, "x": x})
    y = np.asarray(result.outputs[compiled.outputs[0]]).reshape(m, n).astype(np.float32)
    ref = x.reshape(m, k).astype(np.float32) @ dequantize_nvfp4(packed, scale_bits, s2).T
    denom = max(float(np.abs(ref).max()), 1e-9)
    assert float(np.abs(y - ref).max()) / denom < 1e-3


@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_the_packed_drain_composes_with_the_f16_accumulate_atom(tmp_path):
    """The byte slab under the f16-accumulate atom (``FAST_MATH``'s ``F16_MMA_F32_ACC`` member):
    the kernel carries the packed drain, the f16-fragment mma chain and its chunk promote
    together, matches the decoded oracle, and stays close to its f32-accumulate sibling (the same
    schedule with only the atom swapped) — the bound the oracle tolerance alone cannot see. The
    drain's contract names the fragment dtype, not the accumulate, so the composition needs no
    code of its own; this pins that it stays true. Bounds are roughly 4x the measured error on an
    RTX 5090 (oracle 5.0e-4, sibling 7.8e-4)."""
    import torch  # noqa: F401  — the CUDA backend needs it loaded

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import dequantize_nvfp4
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 4, 2048, 2048
    g, (packed, scale_bits, s2) = _nvfp4_matmul_graph(tmp_path, m=m, n=n, k=k, dtype="f16")
    rng = np.random.default_rng(11)
    x = (rng.standard_normal((m, k)) * 0.05).astype(np.float16)

    backend = CudaBackend()
    outs: dict[str, np.ndarray] = {}
    for atom in ("mma_m16n8k16_f16_f16", K16):
        with pinned_knobs({**PACKED_PINS, "TILE": f"{atom}/f2x2/k2"}):
            compiled, kernels = compile_with_kernels(g)
        assert _packed_drains(kernels), f"{atom}: the packed pins did not reach the byte-slab drain"
        packed_chain = [mma for mma in statements(kernels, MmaSyncPtx) if mma.c_frag == "_ch0_0"]
        if atom == K16:
            declared = {fragment.name for fragment in statements(kernels, RegFragment)}
            assert "_ch0_0" not in declared, "the f32-accumulate sibling must not declare f16 mma fragments"
        else:
            half = all((mma.ab_dtype, mma.c_dtype) == ("f16", "f16") for mma in packed_chain)
            assert packed_chain and half, "the mma chain must target the packed f16 fragments"
            assert statements(kernels, FragmentPromote), "the chunk promote into the f32 shadow must be emitted"
        data = bind_constants(compiled, {"layer.weight": packed, "layer.weight_scale": scale_bits, "layer.weight_scale_2": s2})
        result, _ = backend.run(compiled, input_data={**data, "x": x})
        outs[atom] = np.asarray(result.outputs[compiled.outputs[0]]).reshape(m, n).astype(np.float32)

    ref = x.astype(np.float32) @ dequantize_nvfp4(packed, scale_bits, s2).T
    denom = max(float(np.abs(ref).max()), 1e-9)
    assert float(np.abs(outs["mma_m16n8k16_f16_f16"] - ref).max()) / denom < 2e-3
    assert float(np.abs(outs["mma_m16n8k16_f16_f16"] - outs[K16]).max()) / denom < 3e-3


@pytest.mark.xfail(
    strict=True,
    raises=(AssertionError, ValueError),
    reason=(
        "known gap (#1710, packed-slice): a slice of a split contraction reads its packed weight at an index the "
        "packed reading does not tell, so no stage of its bytes is offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.parametrize("stage", ["d2/smem-async", pytest.param("d2/smem-tma", marks=requires_sm(9))])
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_the_packed_drain_addresses_its_own_split_k_slice(tmp_path, stage):
    """A SPLIT contraction axis must reach the packed bytes of ITS OWN slice.

    A split partition shrinks the K axis and hangs the slice's absolute base on it, so every
    operand's gmem address carries a ``ksplit·(K/w)`` term. The bits operand used to rebuild its
    address from the chunk offset alone, which dropped that base: every partition re-read the
    FIRST slice's bytes and the contraction summed the wrong weights. The block scales were
    always right — they are evaluated by rewriting the decode cone's own body, which carries the
    base — so the two disagreed and the result was silently wrong rather than obviously broken.

    Found on an 8B serving compile, where the down projection is the one the scheduler splits;
    every unsplit shape passes, which is why the isolated drain tests missed it.
    """
    import torch  # noqa: F401  — the CUDA backend needs it loaded

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import dequantize_nvfp4
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 16, 512, 4096
    g, (packed, scale_bits, s2) = _nvfp4_matmul_graph(tmp_path, m=m, n=n, k=k, dtype="f16")
    rng = np.random.default_rng(23)
    x = (rng.standard_normal((m, k)) * 0.05).astype(np.float16)

    backend = CudaBackend()
    with pinned_knobs({**_packed_pins("f16", stage), "REDUCE": "g8k"}):
        compiled, kernels = compile_with_kernels(g)
    assert _packed_drains(kernels), "the packed pins did not reach the byte-slab drain"

    data = bind_constants(compiled, {"layer.weight": packed, "layer.weight_scale": scale_bits, "layer.weight_scale_2": s2})
    result, _ = backend.run(compiled, input_data={**data, "x": x})
    y = np.asarray(result.outputs[compiled.outputs[0]]).reshape(m, n).astype(np.float32)
    ref = x.astype(np.float32) @ dequantize_nvfp4(packed, scale_bits, s2).T
    denom = max(float(np.abs(ref).max()), 1e-9)
    assert float(np.abs(y - ref).max()) / denom < 1e-3


# ===================================================================
# Cut sibling projections — one packed weight per piece
# ===================================================================

# Two projections of different widths over one computed activation fuse into one kernel whose grid
# is the token axis alone. The two outputs share nothing computed outside a reduction, so each is an
# output region, and the placement cut of one gives each projection its own kernel, a single-product
# contraction of ``x + 1`` against one packed weight.
_CUT_WIDTHS = {"b": 192, "c": 64}


def _nvfp4_cut_siblings_graph(tmp_path, *, m, k):
    """``(x + 1) @ dequant(b)ᵀ`` and ``(x + 1) @ dequant(c)ᵀ`` over a synthetic NVFP4 checkpoint,
    the two weights of different widths. Returns the graph and each weight's stored tensors."""
    import torch

    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp, IndexMapOp, IndexSource
    from emmy.compiler.loader.quant import spell_quantized_constants
    from tests.compiler.loader.test_quant import _FP4_MODELOPT_QC, _fp8_tensor, _write_checkpoint

    rng = np.random.default_rng(5)
    weights, tensors = {}, {}
    for name, n in _CUT_WIDTHS.items():
        packed = rng.integers(0, 256, (n, k // 2)).astype(np.uint8)
        scale_bits = rng.integers(0x30, 0x40, (n, k // 16)).astype(np.uint8)
        s2 = np.array(0.5 if name == "b" else 0.25, dtype=np.float32)
        weights[name] = (packed, scale_bits, s2)
        tensors |= {
            f"{name}.weight": torch.from_numpy(packed),
            f"{name}.weight_scale": _fp8_tensor(scale_bits),
            f"{name}.weight_scale_2": torch.tensor(float(s2), dtype=torch.float32),
        }
    _write_checkpoint(tmp_path, tensors, quant_config={**_FP4_MODELOPT_QC, "ignore": ["lm_head"]})
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    g.add_node(op=ConstantOp(name="one", value=1.0), inputs=[], output=Tensor("one", (1,), "f16"), node_id="one")
    g.add_node(
        op=IndexMapOp(out_shape=(m, k), sources=(IndexSource(input_idx=0, coord_map=(_lit(0),)),)),
        inputs=["one"],
        output=Tensor("one_bc", (m, k), "f16"),
        node_id="one_bc",
    )
    g.add_node(op=ElementwiseOp("add"), inputs=["x", "one_bc"], output=Tensor("a", (m, k), "f16"), node_id="a")
    outputs = []
    for name, n in _CUT_WIDTHS.items():
        g.add_node(
            op=ConstantOp(name=name, source_path=f"{name}.weight", source_shape=(n, k), source_dtype="f16"),
            inputs=[],
            output=Tensor(name, (n, k), "f16"),
            node_id=name,
        )
        outputs.append(g.add_node(op=LinearOp(), inputs=["a", name], output=Tensor(f"y_{name}", (m, n), "f16"), node_id=f"y_{name}"))
    g.inputs, g.outputs = ["x"], outputs
    assert spell_quantized_constants(g, str(tmp_path)) == 2
    return g, weights


def _cut_pins(g, place: str = "cut") -> dict[str, str]:
    """The pins that decide the sibling kernel's placement: ``place`` on the output region that takes the first
    projection, the seam whose cut leaves each projection in its own kernel."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams

    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(g.copy(), ctx=Context.from_target((12, 0)), db=None)
    (root,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    (region,) = [seam for seam in cuttable_seams(root.op.with_io(lifted, root)) if seam.outputs == ("y_b",)]
    return {region.spelling: place, "REDUCE": ""}


def _reads(term: Fold) -> set[str]:
    """Every buffer ``term`` reads, through its operands and its own lift."""
    slab = term.as_slab()
    if slab is not None:
        return {slab.load.input}
    own = {stmt.input for stmt in term.lift.body if isinstance(stmt, Load)}
    return own.union(*(_reads(edge) for edge in term.operands))


def test_packed_cut_pieces_orient_the_activation_as_a(tmp_path):
    """Each cut piece contracts ``x + 1`` as A and the packed weight decode as B, and still writes
    its output token first. Weight first, the packed-weight reading has no B to recognize, and the
    piece gets only the compute fill."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import TILE_PASSES, Pipeline
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_cut_siblings_graph(tmp_path, m=48, k=256)
    # The compute fill is offered in either orientation, so the pin leaves the orientation free.
    with pinned_knobs({**_cut_pins(g), "TILE": f"{K16}/f1x2/k2", "WORK": "w1x2", "STAGE": "d1/smem"}):
        lowered = Pipeline.build(TILE_PASSES).run(g, ctx=Context.from_target((12, 0)))
    pieces = [node.op for node in lowered.nodes.values() if isinstance(node.op, TileOp)]
    assert len(pieces) == 2, "the cut must give each projection its own kernel"
    for tile in pieces:
        (node,) = [node for node in tile.views if node.as_contraction() is not None]
        a, b = node.operands
        assert "x" in _reads(a) and not any(name.endswith("_bits") for name in _reads(a))
        assert {f"{name}_bits" for name in _CUT_WIDTHS} & _reads(b) and "x" not in _reads(b), _reads(b)
        view = node.as_contraction()
        (spec,) = tile.output_specs
        assert [str(e) for e in spec.write.index] == [view.left, view.right], "the output stays [token, weight row]"


@pytest.mark.parametrize("stage", ["d2/smem-async", "d2/smem-tma"])
def test_packed_cut_pieces_stage_the_packed_weight_bytes(tmp_path, stage):
    """Both copy transports reach each cut piece's packed weight: the bytes land in an
    ``unsigned char`` slab, the TMA pin through a tensor map, and the piece still evaluates
    ``x + 1`` into its own A slab. No decoded 16-bit weight slab is filled."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _nvfp4_cut_siblings_graph(tmp_path, m=48, k=256)
    with pinned_knobs({**_cut_pins(g), "TILE": f"{K16}/f1x2/k2", "WORK": "w1x2", "STAGE": stage}):
        _, kernels = compile_with_kernels(g, ctx=Context.from_target((12, 0)))
    assert len(kernels) == 2
    for kernel in kernels.values():
        slabs = _slabs(kernel)
        assert slabs["_b_smem"][0] == "f4e2m1x2"
        assert _packed_drains(kernel)
        adds_one = any(let.dtype == F16 and let.value == Literal(1.0) for let in statements(kernel, Let))
        assert slabs["_a_smem"][0] == "f16" and adds_one, "the piece computes x + 1 itself"
        if stage.endswith("tma"):
            assert any((copy.smem, copy.desc) == ("_b_smem", "_desc_b") for copy in statements(kernel, TmaLoad))
            assert not statements(kernel, CpAsyncCopy)


def _run_cut_siblings(tmp_path, place, pins, x):
    """The sibling projections of ``x`` on the device, the kernel's placement decided ``place`` and scheduled under
    ``pins``: each weight's output, the stored weights, and the kernels."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    tmp_path.mkdir()
    g, weights = _nvfp4_cut_siblings_graph(tmp_path, m=x.shape[0], k=x.shape[1])
    backend = CudaBackend()
    with pinned_knobs({**_cut_pins(g, place), **pins}):
        compiled, kernels = compile_with_kernels(g)
    constants = {}
    for name, (packed, scale_bits, s2) in weights.items():
        constants |= {f"{name}.weight": packed, f"{name}.weight_scale": scale_bits, f"{name}.weight_scale_2": s2}
    result, _ = backend.run(compiled, input_data={**bind_constants(compiled, constants), "x": x})
    outputs = {
        name: np.asarray(result.outputs[output]).reshape(x.shape[0], -1).astype(np.float32)
        for name, output in zip(_CUT_WIDTHS, compiled.outputs, strict=True)
    }
    return outputs, weights, kernels


@requires_cuda
@pytest.mark.parametrize("stage", ["d2/smem-async", "d2/smem-tma", "d3/smem-tma/p2"])
@pytest.mark.xdist_group("cuda")
@requires_sm(9)
def test_packed_cut_pieces_match_the_decoded_oracle_and_the_fused_kernel(tmp_path, stage):
    """Numerical parity on the device: each staged cut piece returns ``(x + 1) @ dequantize_nvfp4(w)ᵀ``
    for its own weight, and agrees with the fused kernel that computes both projections at once.

    The widths differ and the weights carry different per-tensor scales, so a transposed output or
    two swapped projections cannot pass. The bound is roughly 3x the measured error on a 5080
    (5e-4), which is the f16 rounding of the stored output; a unit-variance ``x`` keeps the tokens'
    rows of ``x + 1`` far apart."""
    from emmy.compiler.loader.quant import dequantize_nvfp4

    rng = np.random.default_rng(13)
    x = rng.standard_normal((48, 256)).astype(np.float16)
    staged, weights, kernels = _run_cut_siblings(tmp_path / "cut", "cut", {"TILE": f"{K16}/f1x2/k2", "WORK": "w1x2", "STAGE": stage}, x)
    bytes_staged = all(_slabs(kernel)["_b_smem"][0] == "f4e2m1x2" for kernel in kernels.values())
    assert len(kernels) == 2 and bytes_staged, "the pins did not reach the byte slab"
    fused, _, kernels = _run_cut_siblings(tmp_path / "fused", "fuse", {}, x)
    assert len(kernels) == 1

    a = x.astype(np.float32) + 1
    for name, (packed, scale_bits, s2) in weights.items():
        ref = a @ dequantize_nvfp4(packed, scale_bits, s2).T
        denom = max(float(np.abs(ref).max()), 1e-9)
        assert staged[name].shape == ref.shape
        assert float(np.abs(staged[name] - ref).max()) / denom < 1.5e-3, name
        assert float(np.abs(fused[name] - ref).max()) / denom < 1.5e-3, name
        assert float(np.abs(staged[name] - fused[name]).max()) / denom < 1.5e-3, name


# ===================================================================
# The block-scaled pair — the native fp4 cell's four-slab stage
# ===================================================================

K64 = "mma_m16n8k64_e2m1_f32"


def _pair_node(*, m=512, n=4096, k=4096, block=16):
    """Both operands packed — the shape the block-scaled cell reads. A's cone mirrors B's with the
    row axis swapped, which is what the activation speller produces once its codes materialize."""

    axes = (Axis("m", Dim(m)), Axis("n", Dim(n)))
    a_cone = _packed_cone(k, block=block, row="m", prefix="a_")
    ka = Axis("k", Dim(k))
    node = contraction(ka, a_cone, (_packed_cone(k, block=block), "acc"))
    inputs = {
        "w_bits": Tensor("w_bits", (n, k // 2), F4E2M1x2),
        "w_scale_bits": Tensor("w_scale_bits", (n, k // block), F8E4M3),
        "w_scale_2": Tensor("w_scale_2", (1, 1), F32),
        "w_f4_pairs": Tensor("w_f4_pairs", (256, 2), F16),
        "a_w_bits": Tensor("a_w_bits", (m, k // 2), F4E2M1x2),
        "a_w_scale_bits": Tensor("a_w_scale_bits", (m, k // block), F8E4M3),
        "a_w_scale_2": Tensor("a_w_scale_2", (1, 1), F32),
        "a_w_f4_pairs": Tensor("a_w_f4_pairs", (256, 2), F16),
    }
    return node, inputs, axes, ka


def test_the_pair_reading_splits_each_side_into_codes_scale_and_residue():
    """What the cell takes: the packed codes, the RAW block-scale load, and the k-invariant factor
    the epilogue applies. The per-tensor scale is that residue — it is the one part of the
    operand's chain the instruction has no operand for."""
    node, inputs, _axes, ka = _pair_node()
    pair = _packed(node, inputs)[1]
    assert pair is not None and pair.block == 16
    assert len(pair.b) == 1  # one product channel, one streamed operand
    assert pair.a.bits.input == "a_w_bits" and pair.b[0].bits.input == "w_bits"
    assert pair.a.scale.input == "a_w_scale_bits" and pair.b[0].scale.input == "w_scale_bits"
    assert [ld.input for ld in pair.a.alpha] == ["a_w_scale_2"]
    assert [ld.input for ld in pair.b[0].alpha] == ["w_scale_2"]


def _pair_table(graph, tensor, *, factor: float = 1.0) -> None:
    """Bind ``tensor`` to the e2m1 pair table the loader builds, or to ``factor`` times its values: a constant of the
    same type and shape, computed by the same decode, that no schedule may take for the format's table."""
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.loader.quant import _f4_pair_table

    scratch = Graph()
    op = scratch.nodes[_f4_pair_table(scratch, name=tensor.name, out_name=tensor.name, dtype=tensor.dtype)].op
    if factor != 1.0:
        record = op.source_graph
        (values,) = record.outputs
        by = record.add_node(ConstantOp(name="by", value=factor), [], Tensor("by", (1, 1), tensor.dtype), node_id="by")
        record.outputs = [record.add_node(ElementwiseOp("multiply"), [values, by], Tensor("scaled", (256, 2), tensor.dtype))]
    graph.add_node(op, [], tensor, node_id=tensor.name)


def _kernel_graph(op, inputs, output, *, factor: float = 1.0):
    """The program of the one kernel ``op``: its pair tables bound as the constants they are (:func:`_pair_table`), every
    other buffer it reads an input."""
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp

    graph = Graph()
    for name, tensor in inputs.items():
        if name.endswith("_f4_pairs"):
            _pair_table(graph, tensor, factor=factor)
        else:
            graph.add_node(InputOp(), [], tensor, node_id=name)
            graph.inputs.append(name)
    graph.add_node(op, list(inputs), output, node_id=output.name)
    graph.outputs = [output.name]
    return graph


def _fused_pair_node(*, m=512, n=4096, k=4096, block=16):
    """The fused gate\u2297up shape: TWO channels over one shared packed-decode A cone, each with
    its own packed-decode weight. What a quantized SwiGLU MLP binds to."""
    axes = (Axis("m", Dim(m)), Axis("n", Dim(n)))
    ka = Axis("k", Dim(k))
    node = contraction(
        ka,
        _packed_cone(k, block=block, row="m", prefix="a_"),
        (_packed_cone(k, block=block, prefix="g_"), "acc0"),
        (_packed_cone(k, block=block, prefix="u_"), "acc1"),
    )
    inputs = {
        "a_w_bits": Tensor("a_w_bits", (m, k // 2), F4E2M1x2),
        "a_w_scale_bits": Tensor("a_w_scale_bits", (m, k // block), F8E4M3),
        "a_w_scale_2": Tensor("a_w_scale_2", (1, 1), F32),
        "a_w_f4_pairs": Tensor("a_w_f4_pairs", (256, 2), F16),
    }
    for q in ("g_", "u_"):
        inputs |= {
            f"{q}w_bits": Tensor(f"{q}w_bits", (n, k // 2), F4E2M1x2),
            f"{q}w_scale_bits": Tensor(f"{q}w_scale_bits", (n, k // block), F8E4M3),
            f"{q}w_scale_2": Tensor(f"{q}w_scale_2", (1, 1), F32),
            f"{q}w_f4_pairs": Tensor(f"{q}w_f4_pairs", (256, 2), F16),
        }
    return node, inputs, axes, ka


def test_the_pair_reading_takes_a_fused_two_channel_node():
    """Sharing is arity: a fused gate\u2297up edge is the two-channel case of the same reading, not a
    shape the cell declines. Refusing it kept that node off the packed path entirely."""
    node, inputs, _axes, ka = _fused_pair_node()
    pair = _packed(node, inputs)[1]
    assert pair is not None and pair.block == 16
    assert pair.a.bits.input == "a_w_bits"  # ONE shared row operand
    assert [op.bits.input for op in pair.b] == ["g_w_bits", "u_w_bits"]  # one per channel, in order
    assert [op.scale.input for op in pair.b] == ["g_w_scale_bits", "u_w_scale_bits"]
    # Each channel keeps its OWN k-invariant residue: one combined factor would scale a channel
    # by its sibling's per-tensor level.
    assert [[ld.input for ld in op.alpha] for op in pair.b] == [["g_w_scale_2"], ["u_w_scale_2"]]


def test_the_pair_reading_declines_a_fused_node_whose_channels_disagree_on_block():
    """One block extent per node: the cell applies one scale per block per side and has a single
    block size, so channels spelled at different extents keep the decode-based readings."""
    node, inputs, _axes, ka = _fused_pair_node()
    mixed = contraction(
        Axis("k", Dim(4096)),
        _packed_cone(4096, block=16, row="m", prefix="a_"),
        (_packed_cone(4096, block=16, prefix="g_"), "acc0"),
        (_packed_cone(4096, block=32, prefix="u_"), "acc1"),
    )
    inputs = dict(inputs)
    inputs["u_w_scale_bits"] = Tensor("u_w_scale_bits", (4096, 4096 // 32), F8E4M3)
    assert _packed(mixed, inputs)[1] is None


def test_a_packed_weight_beside_a_materialized_a_is_not_a_pair():
    """The single-sided shape answers ``None`` here and keeps its own reading — the k16 drain,
    which decodes the weight into 16-bit fragments against a 16-bit activation."""
    node, inputs, _axes, ka = _node()
    assert _packed(node, inputs)[1] is None


def test_the_block_scaled_stage_resolves_four_byte_slabs_on_cp_async():
    node, inputs, axes, ka = _pair_node()
    tile = _tile(K64, "f1x4/k4", "w1x4", axes)
    st = resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 200 * 1024, inputs, k_axis=ka)
    assert st is not None and st.transport == "smem-async"
    assert st.bk_elems == tile.bk * 64


def test_the_block_scaled_stage_declines_a_scale_row_under_the_chunk():
    """A scale row is ``bk_elems / 16`` bytes and both copy transports move 16 B spans, so
    ``bk_elems`` under 256 leaves a row neither can copy."""
    node, inputs, axes, ka = _pair_node()
    narrow = _tile(K64, "f1x4/k2", "w1x4", axes)
    for spec in ("d2/smem-async", "d2/smem-tma"):
        assert resolve_warp_stage(node, narrow, Stage.parse(spec), 200 * 1024, inputs, k_axis=ka) is None


@pytest.mark.parametrize("rows", [64, "num_tokens"])
@pytest.mark.parametrize("transport", ["smem-async", "smem-tma"])
def test_native_fp4_runtime_rows_require_cp_async(rows, transport):
    node, inputs, axes, ka = _pair_node(m=rows, n=64, k=768)
    tile = _tile(K64, "f1x2/k4", "w4x1", axes)
    stage = resolve_warp_stage(node, tile, Stage.parse(f"d2/{transport}"), 96 * 1024, inputs, k_axis=ka)
    assert (stage is not None) == (rows == 64 or transport == "smem-async")


@pytest.mark.parametrize("transport", ["smem-async", "smem-tma"])
def test_native_fp4_staging_requires_static_k(transport):
    node, inputs, axes, ka = _pair_node(m=64, n=64, k=768)
    tile = _tile(K64, "f1x2/k4", "w4x1", axes)
    symbolic_k = replace(ka, extent=Dim("runtime_k"))
    assert resolve_warp_stage(node, tile, Stage.parse(f"d2/{transport}"), 96 * 1024, inputs, k_axis=symbolic_k) is None


@requires_cuda
@requires_sm(12)
@pytest.mark.parametrize("k", [768, 5120])
def test_native_fp4_runtime_rows_reuse_one_compilation(k):
    """One symbolic kernel covers partial and complete M tiles with non-power-of-two scales."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    n = 128
    node, inputs, axes, ka = _pair_node(m="num_tokens", n=n, k=k)
    op = TileOp(
        op=projection((node,)),
        place=Placement(free=axes),
        axes=(*axes, ka),
        inputs=inputs,
        output_specs=(OutputSpec(parse_body("y[m, n] = acc")[0]),),
    )
    graph = _kernel_graph(op, inputs, Tensor("y", ("num_tokens", n), F32))
    with pinned_knobs({"TILE": f"{K64}/f1x2/k4", "WORK": "w4x1", "STAGE": "d2/smem-async", "REDUCE": ""}):
        compiled, kernels = compile_with_kernels(graph, ctx=Context.from_target((12, 0)))
    assert "num_tokens" in compiled.nodes["y"].op.runtime_args and _is_block_scaled(kernels["y"])

    rng = np.random.default_rng(42)
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)
    byte = np.arange(256)
    table = np.stack([values[byte & 15], values[byte >> 4]], axis=1).astype(np.float16)
    backend = CudaBackend()
    for rows in (1, 17, 63, 64, 65, 128, 256, 512):
        feed, decoded = {}, {}
        for prefix, count in (("a_", rows), ("", n)):
            bits = rng.integers(0, 256, (count, k // 2), dtype=np.uint8)
            scales = rng.choice(np.array([33, 35, 39, 41, 43, 47], np.uint8), (count, k // 16))
            feed.update(
                {
                    f"{prefix}w_bits": bits,
                    f"{prefix}w_scale_bits": scales,
                    f"{prefix}w_scale_2": np.array([[0.125]], np.float32),
                    f"{prefix}w_f4_pairs": table,
                }
            )
            codes = np.stack([bits & 15, bits >> 4], axis=-1).reshape(count, k)
            exponent = ((scales >> 3) & 15).astype(np.int32) - 7
            scale = np.ldexp(1 + (scales & 7).astype(np.float64) / 8, exponent)
            decoded[prefix] = values[codes] * np.repeat(scale, 16, axis=1) * 0.125
        actual = backend.run(compiled, input_data=feed)[0].outputs["y"]
        assert actual.shape == (rows, n) and np.count_nonzero(actual) > actual.size * 0.95
        np.testing.assert_allclose(actual, decoded["a_"] @ decoded[""].T, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("make", [_pair_node, _fused_pair_node], ids=["one-channel", "two-channel"])
def test_fp4_tma_stage_rings_dense_slabs_for_every_channel(make):
    """TMA boxes the same slabs cp.async copies: the A codes and scales, and a codes and a scales
    slab per weight channel. A box deposits dense, so a slot is the unpadded rows plus one 8-byte
    mbarrier, and the ring is as deep as the budget holds whole slots."""
    node, inputs, axes, ka = make()
    tile = _tile(K64, "f1x4/k4", "w1x4", axes)
    bk = tile.bk * 64
    channels = len(node.bilinear_channels())
    slot = (tile.m.tile + channels * tile.n.tile) * (bk // 2 + bk // 16) + 8
    st = resolve_warp_stage(node, tile, Stage.parse("d4/smem-tma"), 2 * slot, inputs, k_axis=ka)
    assert st is not None and st.transport == "smem-tma" and st.depth == 2 and st.bk_elems == bk
    assert resolve_warp_stage(node, tile, Stage.parse("d1/smem-tma"), slot - 1, inputs, k_axis=ka) is None
    # A codes row of 1024 k is a 512-byte box row, past the hardware's 256-element box limit.
    wide = _tile(K64, "f1x4/k16", "w1x4", axes)
    assert resolve_warp_stage(node, wide, Stage.parse("d1/smem-tma"), 200 * 1024, inputs, k_axis=ka) is None


def test_fp4_tma_leaves_computed_activation_codes_to_cp_async():
    """A matmul that encodes its own activation has no codes buffer to describe. Its A slab is
    compute-filled, which cp.async composes with and a TMA box copy does not."""
    from emmy.compiler.ir.schedule.staging import _block_scaled_warp_stage

    node, inputs, axes, ka = _pair_node()
    pair = _packed(node, inputs)[1]
    computed = replace(pair, a=replace(pair.a, bits=None))
    tile = _tile(K64, "f1x4/k4", "w1x4", axes)
    assert _block_scaled_warp_stage(node, tile, Stage.parse("d2/smem-tma"), 200 * 1024, computed, inputs, ka) is None
    assert _block_scaled_warp_stage(node, tile, Stage.parse("d2/smem-async"), 200 * 1024, computed, inputs, ka) is not None


@pytest.mark.parametrize("factor", [1.0, 2.0], ids=["format-table", "other-table"])
@pytest.mark.parametrize(
    ("make", "pins", "capability"),
    [
        (_node, {**PACKED_PINS, "STAGE": "d2/smem-async"}, (9, 0)),
        (_node, {**PACKED_PINS, "STAGE": "d2/smem-tma"}, (9, 0)),
        (_pair_node, {"TILE": f"{K64}/f1x2/k4", "WORK": "w4x1", "STAGE": "d2/smem-async", "REDUCE": ""}, (12, 0)),
        (_pair_node, {"TILE": f"{K64}/f1x2/k4", "WORK": "w4x1", "STAGE": "d2/smem-tma", "REDUCE": ""}, (12, 0)),
    ],
    ids=["packed-async", "packed-tma", "native-async", "native-tma"],
)
def test_a_schedule_that_decodes_the_bytes_itself_needs_the_format_table(make, pins, capability, factor):
    """A copy transport moves the packed bytes and decodes them as e2m1 without reading the table the kernel looks them
    up in, so it stands only where the program binds that table to the format's values."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
    from emmy.compiler.pipeline import LoweringError
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    node, inputs, axes, ka = make(m=64, n=128, k=768)
    op = TileOp(
        op=projection((node,)),
        place=Placement(free=axes),
        axes=(*axes, ka),
        inputs=inputs,
        output_specs=(OutputSpec(parse_body("y[m, n] = acc")[0]),),
    )
    graph = _kernel_graph(op, inputs, Tensor("y", (64, 128), F32), factor=factor)
    with pinned_knobs(pins):
        if factor == 1.0:
            _, kernels = compile_with_kernels(graph, ctx=Context.from_target(capability))
            assert _packed_drains(kernels) or _is_block_scaled(kernels)
        else:
            with pytest.raises(LoweringError, match="does not bind to the e2m1 pair table"):
                compile_with_kernels(graph, ctx=Context.from_target(capability))


# --- the producer band's one illegal partner ---------------------------------------------------
# A producer band splits a block into warps that only fetch and warps that only compute. The
# packed byte slab's TMA lowering returns the plain staged K-loop, which never receives the warp
# inventory and so emits no split — while the block still widens to hold the band. The unsplit
# warps then land in the compute body, where the box copy's elected arming thread is chosen on a
# wrapping lane index, so two threads arm one barrier and its phase parity desynchronizes. That is
# a hang, not a slow kernel: an autotune sweep hit it on 107 rows, every one a packed NVFP4 matmul
# under a band, against 556 identically pinned non-packed rows that all passed.


def test_a_packed_byte_slab_refuses_a_producer_band_under_tma():
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import Placement, TileOp
    from emmy.compiler.ir.tile.ir import OutputSpec

    node, inputs, axes, ka = _node()
    op = TileOp(
        op=projection((node,)),
        place=Placement(free=axes),
        axes=(*axes, ka),
        inputs=inputs,
        output_specs=(OutputSpec(write=parse_body("y[m, n] = acc")[0]),),
    )
    target = Context.from_target((9, 0))
    from emmy.compiler.ir.schedule.classic import ClassicProblem

    offers = ClassicProblem(op, target)
    site = op.node_id(node)
    tile = _tile(K16, "f2x2/k2", "w1x4", axes)
    context = literal_classic_context(
        op,
        target,
        kernel=offers.kernel_site.kernels,
        nodes={s.id: (tuple(c for c in s.nodes if c.tile == tile.choice) if s.id == site else s.nodes) for s in offers.node_sites},
        edges={
            edge: (
                tuple(c for c in offers.node_site(edge[0]).edges if c.stage.spell() == "d1/smem-tma")
                if edge[0] == site
                else offers.node_site(edge[0]).edges
            )
            for edge in op.edge_sites
        },
    )
    supports = [support for choice in context.problem.node_site(site).choices for support in choice.supports]
    assert supports and all(not support.producer_eligible for support in supports)


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("transport", ["smem-async", "smem-tma"])
def test_native_fp4_masked_n_requires_a_single_row(n, transport):
    node, inputs, axes, ka = _pair_node(m=64, n=n, k=768)
    tile = _tile(K64, "f1x2/k4", "w4x1", axes)
    assert tile.n.mask
    stage = resolve_warp_stage(node, tile, Stage.parse(f"d2/{transport}"), 96 * 1024, inputs, k_axis=ka)
    assert (stage is not None) == (n == 1 and transport == "smem-async")


@requires_cuda
@requires_sm(12)
@pytest.mark.parametrize(("rows", "k"), [(5120, 17408), (64, 768)])
def test_native_fp4_unit_n_matches_decoded_numpy(rows, k):
    """Non-power-of-two scales at decode size and an odd number of two-slot K tiles."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import Placement, TileOp
    from emmy.compiler.ir.tile.ir import OutputSpec
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    node, inputs, axes, ka = _pair_node(m=rows, n=1, k=k)
    op = TileOp(
        op=projection((node,)),
        place=Placement(free=axes),
        axes=(*axes, ka),
        inputs=inputs,
        output_specs=(OutputSpec(write=parse_body("y[m, n] = acc")[0]),),
    )
    graph = _kernel_graph(op, inputs, Tensor("y", (rows, 1), F32))
    rng = np.random.default_rng(42)
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)
    byte = np.arange(256)
    table = np.stack([values[byte & 15], values[byte >> 4]], axis=1).astype(np.float16)
    feed = {}
    for prefix, count in (("a_", rows), ("", 1)):
        feed[f"{prefix}w_bits"] = rng.integers(0, 256, (count, k // 2), dtype=np.uint8)
        feed[f"{prefix}w_scale_bits"] = rng.choice(np.array([33, 35, 39, 41, 43, 47], np.uint8), (count, k // 16))
        feed[f"{prefix}w_scale_2"] = np.array([[0.125]], np.float32)
        feed[f"{prefix}w_f4_pairs"] = table

    def decode(bits, scales):
        codes = np.stack([bits & 15, bits >> 4], axis=-1).reshape(len(bits), k)
        exponent = ((scales >> 3) & 15).astype(np.int32) - 7
        scale = np.ldexp(1 + (scales & 7).astype(np.float64) / 8, exponent)
        return values[codes] * np.repeat(scale, 16, axis=1) * 0.125

    activation = decode(feed["w_bits"], feed["w_scale_bits"])[0]
    expected = np.empty(rows, np.float64)
    for start in range(0, rows, 128):
        expected[start : start + 128] = (
            decode(feed["a_w_bits"][start : start + 128], feed["a_w_scale_bits"][start : start + 128]) @ activation
        )
    with pinned_knobs({"TILE": f"{K64}/f1x2/k4", "WORK": "w4x1", "STAGE": "d2/smem-async", "REDUCE": ""}):
        compiled, kernels = compile_with_kernels(graph, ctx=Context.from_target((12, 0)))
        result, _ = CudaBackend().run(compiled, input_data=feed)
    assert _is_block_scaled(kernels)
    actual = result.outputs["y"].reshape(-1)
    assert np.count_nonzero(actual) > rows * 0.95
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
