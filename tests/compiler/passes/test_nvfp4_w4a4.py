"""The declared W4A4 program — static 4-bit activations beside packed 4-bit weights.

The static activation speller (``spell_static_fp4_activations``) writes the checkpoint-declared
quantize→dequantize round trip into the graph as shared-vocabulary algebra, next to the weight
cone the weight speller spells. The program's own meaning then becomes Σ x̂·ŵ, and the numpy
backend is the parity oracle for every lowering of it. These tests hold the CUDA lowering to that
oracle: no pass below the frontend knows the checkpoint format, and no lowering code is specific
to this chain — the generic readings compute it. The block-scaled tensor-core atom that multiplies
the packed codes directly is offered on this shape, and the same oracles hold it — to a tolerance
rather than exactly, because the instruction takes the raw e4m3 block scale where the declared
program applies the two levels fused (see the tolerance the device tests below declare).
"""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.dtype import decode_bf16, decode_f4, decode_f8, encode_bf16
from emmy.compiler.graph import Graph
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.frontend.ir import LinearOp
from emmy.compiler.ir.kernel.ir import (
    BlockScaleLoad,
    CpAsyncCopy,
    FragmentLoad,
    MbarrierWait,
    MmaSyncPtx,
    Smem,
    TmaDescriptor,
    TmaLoad,
)
from emmy.compiler.ir.schedule.packing import PACKED_UNIT
from emmy.compiler.ir.stmt import Loop
from emmy.compiler.loader.quant import spell_quantized_constants, spell_static_fp4_activations
from emmy.compiler.tensor import Tensor
from tests.compiler.helpers import compile_with_kernels, device_compute_capability, operations, requires_cuda, requires_sm, statements
from tests.compiler.loader.test_quant import _w4a4_checkpoint


def _native(kernels) -> list:
    """The kernels that hold the block-scaled ``m16n8k64`` product, its two scale registers beside the operands."""
    return [
        kernel
        for kernel in kernels.values()
        if any(tuple(mma.shape) == (16, 8, 64) and mma.sfa_frag and mma.sfb_frag for mma in statements(kernel, MmaSyncPtx))
    ]


pytest.importorskip("torch")


def _w4a4_linear(tmp_path, *, m, n, k, dtype="f16", input_scale=0.02, activations=True):
    """One spelled W4A4 linear over a synthetic marked checkpoint: weight trio + ``input_scale``. Without ``activations``
    the weight alone is spelled."""
    _w4a4_checkpoint(tmp_path, {"layer": (n, input_scale)}, k=k)
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), dtype), node_id="x")
    w = g.add_node(
        op=ConstantOp(name="layer", source_path="layer.weight", source_shape=(n, k), source_dtype=dtype),
        inputs=[],
        output=Tensor("layer_w", (n, k), dtype),
        node_id="layer_w",
    )
    g.add_node(op=LinearOp(), inputs=["x", w], output=Tensor("y", (m, n), dtype), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    assert spell_quantized_constants(g, str(tmp_path)) == 1
    if activations:
        assert spell_static_fp4_activations(g, str(tmp_path)) == 1
    return g


def test_the_spelled_w4a4_program_lowers_whole(tmp_path, monkeypatch):
    """The full CUDA pass list consumes the spelled chain — quantize, pack, decode and matmul all
    land in kernels, with the e2m1 encode reaching a kernel. Structure only; which
    kernel carries which piece is the scheduler's call and not pinned here."""
    from emmy.compiler.context import Context

    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    g = _w4a4_linear(tmp_path, m=32, n=128, k=128)
    lowered, kernels = compile_with_kernels(g, ctx=Context.from_target((12, 0)))
    assert kernels, "no kernel came out of the lowering"
    leftovers = [nid for nid, n in lowered.nodes.items() if type(n.op).__name__ not in ("CudaOp", "ConstantOp", "InputOp")]
    assert not leftovers, f"lowering left tensor ops behind: {leftovers}"
    assert "to_f4e2m1" in operations(kernels), "the activation encode never reached a kernel"
    assert "divide_rn_f32" in operations(kernels), "fast math lost the precise quotient before the FP4 encode"


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_shared_quantized_activation_behind_a_norm_compiles_and_holds_flip_bounded_parity(tmp_path):
    """q/k/v's serving shape at toy size: one RMSNorm output, quantized once, read by three
    marked linears. Two contracts in one shape.

    COMPILES: the norm statistic's fold is re-evaluated at the quantize's per-element sites
    through projection edges, and the edge copies' accumulators must α-rename — before that fix
    the rendered kernel declared the statistic's accumulator twice in one scope and nvcc refused
    it, so this compile IS the regression pin.

    FLIP-BOUNDED PARITY: behind a COMPUTED producer, numpy and CUDA reach the e2m1/e4m3 encodes
    with slightly different upstream values (the norm's rsqrt differs at the f16 epsilon), and
    where a block's scale ratio lands within that epsilon of a rounding boundary the code flips —
    a step function amplifies an epsilon into one code step. Both backends compute the declared
    program correctly; they disagree only AT boundaries, so the parity contract here is
    distributional: almost every element tight, the flipped remainder rare and bounded by the
    quantization step (an e4m3 ulp compounded with the e2m1 re-round stays under 25%). The
    direct-feed sibling below keeps the tight bound, because there the encode inputs are
    bit-identical by construction."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors

    m, n, k = 16, 128, 128
    g = _w4a4_shared_linears(tmp_path, ("q", "kp", "v"), m=m, n=n, k=k)
    encodes = [nd for nd in g.nodes.values() if type(nd.op).__name__ == "ElementwiseOp" and nd.op.name == "to_f4e2m1"]
    assert len(encodes) == 1, "equal input_scale values must share ONE quantize chain"

    x = (np.random.default_rng(5).standard_normal((m, k)) * 0.5).astype(np.float16)
    feed = {"x": x, "norm_w": np.ones(k, dtype=np.float16)}
    data = load_constants_from_safetensors(g, str(tmp_path))
    ref, _ = NumpyBackend().run(g, input_data={**data, **feed})
    backend = CudaBackend()
    compiled = backend.compile(g)  # the regression pin: this raised on the duplicate accumulator
    got, _ = backend.run(compiled, input_data={**data, **feed})
    for out in g.outputs:
        r = ref.outputs[out].astype(np.float32).reshape(-1)
        c = np.asarray(got.outputs[out]).astype(np.float32).reshape(-1)
        rel = np.abs(c - r) / max(float(np.abs(r).max()), 1e-9)
        assert float(np.median(rel)) == 0.0, f"{out}: a systematic gap, not boundary flips"
        assert float(np.quantile(rel, 0.99)) < 2e-2, f"{out}: too many elements off the tight band"
        assert float((rel > 5e-3).mean()) < 0.05, f"{out}: flipped fraction too large"
        assert float(rel.max()) < 0.25, f"{out}: an outlier beyond one quantization step"


@requires_cuda
@pytest.mark.parametrize(
    ("m", "n", "k", "schedule"),
    [
        (32, 128, 128, {"WORK": "t4", "TILE": "", "REDUCE": "coop", "STAGE": ""}),
        (16, 512, 2048, {"WORK": "t512", "TILE": "", "REDUCE": "coop-t", "STAGE": ""}),
        pytest.param(
            256,
            512,
            2048,
            {"WORK": "w1x8", "TILE": "mma_m16n8k64_e2m1_f32/f1x1/k8", "REDUCE": "", "STAGE": "d3/smem-tma"},
            marks=requires_sm(12),
        ),
    ],
)
@pytest.mark.xdist_group("cuda")
def test_the_spelled_w4a4_program_matches_numpy_on_device(tmp_path, m, n, k, schedule):
    """numpy-vs-CUDA parity on the declared W4A4 program. numpy evaluates the same graph the CUDA
    backend compiles, so any gap is a lowering defect. The deep-K decode shape and a prefill-wide
    M ride along — split-K and the wider schedules are where the packed lane has been bitten
    before. Bound is roughly 3x the measured error on an RTX 5090 (4.8e-4 – 6.3e-4).

    Each shape's schedule is pinned, so the subject is the lowering and not the prior's pick, and
    fast math is off through the run: its approximate division moves a quotient that sits one ulp
    above an e2m1 midpoint onto it, and that code flip alone is a 2-3% gap to the oracle."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g = _w4a4_linear(tmp_path, m=m, n=n, k=k)
    x = (np.random.default_rng(3).standard_normal((m, k)) * 0.05).astype(np.float16)
    data = load_constants_from_safetensors(g, str(tmp_path))
    ref, _ = NumpyBackend().run(g, input_data={**data, "x": x})
    backend = CudaBackend()
    with pinned_knobs({"PLACE": "fuse", **schedule, "FAST_MATH": "False"}):
        compiled = backend.compile(g)
        got, _ = backend.run(compiled, input_data={**data, "x": x})
    r = ref.outputs["y"].astype(np.float32)
    c = np.asarray(got.outputs["y"]).reshape(m, n).astype(np.float32)
    denom = max(float(np.abs(r).max()), 1e-9)
    assert float(np.abs(c - r).max()) / denom < 2e-3


def _w4a4_shared_linears(tmp_path, names, *, m, n, k, norm=True):
    """One activation quantized once and read by several marked linears — q/k/v's shape. Equal
    ``input_scale`` values, so the checkpoint's fused projection group calibrates to one scale and
    the consumers share one quantize.

    ``norm=False`` feeds the linears the graph INPUT directly. That is the shape a tight parity
    bound needs: behind a computed producer the two backends reach the encodes with
    epsilon-different upstream values and a block at a rounding boundary flips one code, so parity
    there is distributional. Fed directly, both encode bit-identical codes."""
    from emmy.compiler.ir.frontend.ir import RmsNormOp

    _w4a4_checkpoint(tmp_path, {name: (n, 0.02) for name in names}, k=k)
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    h = "x"
    if norm:
        nw = g.add_node(op=InputOp(), inputs=[], output=Tensor("norm_w", (k,), "f16"), node_id="norm_w")
        h = g.add_node(op=RmsNormOp(), inputs=["x", nw], output=Tensor("h", (m, k), "f16"), node_id="h")
    outs = []
    for name in names:
        w = g.add_node(
            op=ConstantOp(name=name, source_path=f"{name}.weight", source_shape=(n, k), source_dtype="f16"),
            inputs=[],
            output=Tensor(f"{name}_w", (n, k), "f16"),
            node_id=f"{name}_w",
        )
        outs.append(g.add_node(op=LinearOp(), inputs=[h, w], output=Tensor(f"{name}_y", (m, n), "f16"), node_id=f"{name}_y"))
    g.inputs, g.outputs = (["x", "norm_w"] if norm else ["x"]), outs
    assert spell_quantized_constants(g, str(tmp_path)) == len(names)
    assert spell_static_fp4_activations(g, str(tmp_path)) == len(names)
    return g


def _folds(node):
    """Every ``Fold`` in a tile tree, the root first."""
    from emmy.compiler.ir.pure.fold import Fold

    return [node, *(f for e in node.operands for f in _folds(e))] if isinstance(node, Fold) else []


def test_a_shared_activation_reaches_its_matmuls_as_packed_codes(tmp_path):
    """The boundary the two-half spelling buys. Several linears read one quantized activation, so
    loop fusion materializes what they SHARE — the packed codes, beside the raw e4m3 block scales
    a packed weight constant also stores. Before the split the shared point was the
    reconstruction: a dense 16-bit buffer reached memory with the codes dissolved into the
    producer, leaving nothing downstream to read as a 4-bit operand."""
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import Load
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline

    g = _w4a4_shared_linears(tmp_path, ("q", "kp", "v"), m=16, n=128, k=128)
    lowered = Pipeline.build(LOOP_PASSES).run(g)
    codes = [t.name for node in lowered.nodes.values() if isinstance(node.op, LoopOp) for t in node.outputs if t.dtype.logical_elems == 2]
    assert len(codes) == 1, f"the activation's packed codes must materialize exactly once, got {codes}"
    readers = [
        node
        for node in lowered.nodes.values()
        if isinstance(node.op, LoopOp) and any(isinstance(s, Load) and s.input == codes[0] for s in node.op.written_out().body.iter())
    ]
    # No path joins the three linears, so they are one kernel that stores three outputs.
    assert [len(node.outputs) for node in readers] == [3], f"each marked linear must read the shared codes, got {readers}"


def _bound_contractions(tmp_path):
    """The marked linears' contractions after the tile LIFT, as ``(tile, contraction)`` pairs.

    The lift alone, not the whole tile pass list: the scheduler's chosen view decides what a node
    stores, and with no atom offered for a packed pair it deploys the demoted planar one. What
    these tests read is the bound shape a block-scaled offer would see.
    """
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline

    g = _w4a4_shared_linears(tmp_path, ("q", "kp", "v"), m=16, n=128, k=128)
    looped = Pipeline.build(LOOP_PASSES).run(g)
    tiled = Pipeline.build(["tile/lift"], select={"lift"}).run(looped, ctx=Context.from_target((12, 0)))
    tiles = [node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp)]
    return [(tile, t) for tile in tiles for t in _folds(tile.op) if t.as_contraction() is not None]


def _edge_readings(tile, con):
    """``(activation, *weights)`` — each operand edge's packed k-block reading, or ``None`` where the
    edge does not read as one."""
    from emmy.compiler.ir.schedule.packing import match_packed_kblock_b, operand_statements

    return tuple(match_packed_kblock_b(operand_statements(e), con.axis, tile.inputs) for e in con.operands)


def test_the_marked_matmuls_bind_one_contraction_over_plain_operand_edges(tmp_path):
    """The half of the block-scaled atom's staging need that holds today: the marked linears are one
    kernel (no path joins them) and one fold over the activation they share, a channel per linear,
    every operand a plain operand edge, and each WEIGHT edge reading as a packed-pair decode chain
    over 16-element blocks."""
    from emmy.compiler.ir.pure.fold import Fold

    ((tile, con),) = _bound_contractions(tmp_path)
    edges = con.operands
    assert len(con.combine.results) == len(edges) - 1 == 3, "one channel per marked linear over the one activation"
    assert all(isinstance(e, Fold) and e.axis is None for e in edges), "every operand must be a plain operand edge"
    for weight in _edge_readings(tile, con)[1:]:
        assert weight is not None, "the weight edge must read as a packed decode chain"
        assert weight.block == 16


def test_the_marked_matmul_binds_its_activation_edge_as_a_packed_decode_chain(tmp_path):
    """The other half, and what the block-scaled cell waits on: the ACTIVATION edge reading as a
    packed-pair decode chain over the same 16-element blocks as the weight.

    It reads that way because the fusion boundary leaves the activation's raw e4m3 block scales
    standing and puts the per-consumer decode beside its matmul. Materializing the fused f16 scale
    instead — one value per logical element rather than one per block — is what used to hide the
    block structure from this reading."""
    bound = _bound_contractions(tmp_path)
    assert bound, "no marked matmul bound as a contraction"
    for tile, con in bound:
        activation = _edge_readings(tile, con)[0]
        assert activation is not None, "the activation edge must read as a packed decode chain"
        assert activation.block == 16


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.skipif((device_compute_capability() or (0, 0))[0] != 12, reason="block-scaled FP4 mma requires sm_12x")
def test_the_block_scaled_cell_runs_and_holds_its_declared_tolerance(tmp_path):
    """The native fp4 path end to end: both operands packed, the block-scaled cell spelled, and
    the result within the gap PR decision 18 accepts.

    The cell's whole schedule is PINNED rather than elected: an unpinned fork follows the prior,
    which arm that names is not this test's subject, and it moves whenever the prior is refit. The
    pin makes the subject the cell itself: that it reaches the kernel with its own scale operands
    and holds its declared tolerance. Fast math stays off through the run, since its approximate
    division flips activation codes at e2m1 midpoints, a gap no fused-scale rounding explains.

    That gap is not rounding noise, so this is a tolerance and not the exact oracle every other
    lowering answers to. The declared program applies ``f16(block_scale x tensor_scale)`` per
    element (decision 3's single fused rounding); the instruction applies the RAW e4m3 block
    scale itself and the tensor scale rides the epilogue, and no reassociation connects the two.
    The two differ by one f16 rounding of a per-block constant on each side — about 2^-11
    relative per side — which is what the bound below is sized for.

    K is 512 because the scale slab's cp.async fill copies 16 B chunks: at 16-element blocks a
    chunk spans 256 logical k, so the tile — and therefore K — is a multiple of 256. Narrower
    shapes decline the stage and keep the generic reading."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 16, 128, 512
    g = _w4a4_shared_linears(tmp_path, ("q", "kp", "v"), m=m, n=n, k=k, norm=False)
    feed = {"x": (np.random.default_rng(11).standard_normal((m, k)) * 0.5).astype(np.float16)}
    data = load_constants_from_safetensors(g, str(tmp_path))
    ref, _ = NumpyBackend().run(g, input_data={**data, **feed})
    backend = CudaBackend()
    with pinned_knobs(_fp4_tma_pins("d1/smem-async")):
        compiled, kernels = compile_with_kernels(g)
        got, _ = backend.run(compiled, input_data={**data, **feed})
    assert _native(kernels), "the pinned block-scaled cell never reached a kernel"
    native = _native(kernels)[0]
    assert {load.role for load in statements(native, BlockScaleLoad)} == {"a", "b"}, "the cell ran without its scale operands"
    decoded = [load for load in statements(native, FragmentLoad) if load.scale_buffer is not None]
    assert not decoded, "a native cell must not decode either operand through the value table"

    for out in g.outputs:
        r = ref.outputs[out].astype(np.float32).reshape(-1)
        c = np.asarray(got.outputs[out]).astype(np.float32).reshape(-1)
        rel = np.abs(c - r) / max(float(np.abs(r).max()), 1e-9)
        # Every element carries the gap, so the median is small but not zero — unlike the W4A16
        # drain, which reproduces the declared value exactly. Measured on a 5090: median 1.8e-5,
        # max 5.6e-4; the bounds are roughly 5x those.
        assert float(np.median(rel)) < 1e-4, f"{out}: a systematic shift, not the fused-scale rounding"
        assert float(rel.max()) < 2e-3, f"{out}: past one fused-scale rounding per side"


@pytest.mark.parametrize("consumers", [1, 3])
def test_the_quantized_activation_survives_loop_fusion_whatever_its_consumer_count(tmp_path, consumers):
    """The packed activation buffer is a fusion boundary: the merge leaves it standing whether one
    linear reads it or three, so both reach the block-scaled cell with the codes in memory. The
    three linears are one kernel: no path joins them.

    Structural and deliberately GPU-free — the shape this pins is decided in the loop dialect,
    long before a kernel exists.

    A merge that spliced this buffer away would still compute the declared program. What it would
    lose is the object the packed dtype describes: the stored byte whose extent is half the
    logical one. The codes would survive only as a register value, and the consumer's index would
    name a nibble of one rather than a whole element.
    """
    from emmy.compiler.context import Context
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline

    g = (
        _w4a4_linear(tmp_path, m=64, n=128, k=128)
        if consumers == 1
        else _w4a4_shared_linears(tmp_path, ("q", "kp", "v"), m=64, n=128, k=128)
    )
    lowered = Pipeline.build(LOOP_PASSES).run(g, ctx=Context.from_target((12, 0)))

    # The stored weights are packed too, but they arrive as constants; the activation's codes are
    # the only packed buffer any kernel COMPUTES, so a surviving LoopOp output is exactly the boundary.
    codes = [t.name for node in lowered.nodes.values() if isinstance(node.op, LoopOp) for t in node.outputs if t.dtype.logical_elems > 1]
    assert len(codes) == 1, f"expected one computed packed buffer, got {codes} among {sorted(lowered.nodes)}"
    readers = [node for node in lowered.nodes.values() if codes[0] in node.inputs]
    assert [len(node.outputs) for node in readers] == [consumers], f"one kernel should read the materialized codes buffer, got {readers}"


def _w4a4_gate_up_down(tmp_path, *, m, k):
    """The serving MLP's shape: gate and up over one quantized activation, their SiLU-gated
    product quantized again for a marked down projection. That re-encode is what makes the fused
    kernel store PACKED codes, which is the regime the placement seams below are asked about.

    Square — the intermediate width equals the model width — because one checkpoint fixture writes
    one input extent for every module it holds, and nothing here reads the two widths apart."""
    from emmy.compiler.ir.tensor.ir import ElementwiseOp

    n = k
    _w4a4_checkpoint(tmp_path, {"gate": (n, 0.02), "up": (n, 0.02), "down": (k, 0.02)}, k=k)
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    for name in ("gate", "up"):
        w = g.add_node(
            op=ConstantOp(name=name, source_path=f"{name}.weight", source_shape=(n, k), source_dtype="f16"),
            inputs=[],
            output=Tensor(f"{name}_w", (n, k), "f16"),
            node_id=f"{name}_w",
        )
        g.add_node(op=LinearOp(), inputs=["x", w], output=Tensor(name, (m, n), "f16"), node_id=name)
    g.add_node(op=ElementwiseOp(op="silu"), inputs=["gate"], output=Tensor("sg", (m, n), "f16"), node_id="sg")
    g.add_node(op=ElementwiseOp(op="multiply"), inputs=["sg", "up"], output=Tensor("act", (m, n), "f16"), node_id="act")
    dw = g.add_node(
        op=ConstantOp(name="down", source_path="down.weight", source_shape=(k, n), source_dtype="f16"),
        inputs=[],
        output=Tensor("down_w", (k, n), "f16"),
        node_id="down_w",
    )
    g.add_node(op=LinearOp(), inputs=["act", dw], output=Tensor("y", (m, k), "f16"), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    assert spell_quantized_constants(g, str(tmp_path)) == 3
    assert spell_static_fp4_activations(g, str(tmp_path)) == 3
    return g


def _w4a4_gate_times_up(tmp_path, *, m, n, k):
    """Two marked linears over one quantized activation, multiplied — the gate/up half of the
    serving MLP with the product left in 16 bits. Fusion puts both projections in one kernel
    through the shared consumer, and that kernel is what the two-channel questions below ask."""
    from emmy.compiler.ir.tensor.ir import ElementwiseOp

    _w4a4_checkpoint(tmp_path, {"gate": (n, 0.02), "up": (n, 0.02)}, k=k)
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (m, k), "f16"), node_id="x")
    for name in ("gate", "up"):
        w = g.add_node(
            op=ConstantOp(name=name, source_path=f"{name}.weight", source_shape=(n, k), source_dtype="f16"),
            inputs=[],
            output=Tensor(f"{name}_w", (n, k), "f16"),
            node_id=f"{name}_w",
        )
        g.add_node(op=LinearOp(), inputs=["x", w], output=Tensor(name, (m, n), "f16"), node_id=name)
    g.add_node(op=ElementwiseOp(op="multiply"), inputs=["gate", "up"], output=Tensor("act", (m, n), "f16"), node_id="act")
    g.inputs, g.outputs = ["x"], ["act"]
    assert spell_quantized_constants(g, str(tmp_path)) == 2
    assert spell_static_fp4_activations(g, str(tmp_path)) == 2
    return g


def _two_channel_pair(tmp_path, *, m=16, n=128, k=256):
    """The gate/up kernel's one two-channel contraction after the tile LIFT, with its pair reading."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.schedule.packing import match_packed_pair_node
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline

    looped = Pipeline.build(LOOP_PASSES).run(_w4a4_gate_times_up(tmp_path, m=m, n=n, k=k))
    tiled = Pipeline.build(["tile/lift"], select={"lift"}).run(looped, ctx=Context.from_target((12, 0)))
    tiles = [node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp)]
    # A shared cone is one object reached through several operand edges; key on identity.
    two_channel = {
        id(t): (tile, t) for tile in tiles for t in _folds(tile.op) if t.as_contraction() is not None and len(t.combine.results) == 2
    }
    assert len(two_channel) == 1, "gate and up must lower to exactly one two-channel contraction"
    ((tile, con),) = two_channel.values()
    return tile, con, match_packed_pair_node(con, tile.inputs)


def test_gate_and_up_over_one_quantized_activation_bind_as_one_two_channel_contraction(tmp_path):
    """Gate and up read one quantized activation through the same byte-packed index. Fusion puts
    both projections in one kernel, and the loop normalizer unifies their K axes although the axis
    reaches the activation's index through div and mod, so the two reductions become ONE
    contraction with two channels — the shape the block-scaled pair reading accepts with any
    channel count. Left as two reductions feeding one projection, the kernel has no warp-tier
    schedule at all."""
    _tile, _con, pair = _two_channel_pair(tmp_path)
    assert pair is not None, "the two-channel contraction must read as a block-scaled pair"
    assert len(pair.b) == 2


def test_the_two_channel_pair_is_offered_the_block_scaled_cell_with_its_copy_transports(tmp_path):
    """The cell's transports are the copy ones, one codes and one scale slab per channel, so the
    pair reading keeps them at any channel count. The one-slab-per-fold rule that sends a
    multi-channel node to the compute fill is about the other transports."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.schedule.classic import refusals as sched
    from emmy.compiler.ir.schedule.classic.schedule import ProjectionSchedule

    tile, con, _pair = _two_channel_pair(tmp_path)
    ctx = Context.from_target((12, 0))
    atoms = sched._warp_atoms(tile, ctx, con)
    assert "mma_m16n8k64_e2m1_f32" in atoms, atoms
    plan = next(p for p in sched.warp_tile_moves(atoms) if p.atom.name == "mma_m16n8k64_e2m1_f32" and p.bk == 4)
    assert not sched._needs_fill(tile, con, plan)
    transports = {stage.transport for stage in sched._stage_candidates(tile, ctx, con, ProjectionSchedule(tile=plan))}
    assert transports == {"smem-async", "smem-tma"}, transports


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.skipif((device_compute_capability() or (0, 0))[0] != 12, reason="block-scaled FP4 mma requires sm_12x")
def test_the_two_channel_block_scaled_cell_runs_and_holds_the_declared_tolerance(tmp_path):
    """The native fp4 cell over the fused gate/up pair: one A pair shared by two weight channels,
    each with its own codes and scale slabs, to the tolerance the single-channel cell declares."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m, n, k = 16, 128, 256
    g = _w4a4_gate_times_up(tmp_path, m=m, n=n, k=k)
    feed = {"x": (np.random.default_rng(3).standard_normal((m, k)) * 0.05).astype(np.float16)}
    data = load_constants_from_safetensors(g, str(tmp_path))
    ref, _ = NumpyBackend().run(g, input_data={**data, **feed})
    backend = CudaBackend()
    with pinned_knobs(_fp4_tma_pins("d1/smem-async")):
        compiled, kernels = compile_with_kernels(g)
        got, _ = backend.run(compiled, input_data={**data, **feed})
    native = _native(kernels)
    assert len(native) == 1, "the pinned block-scaled cell never reached the gate/up kernel"
    slabs = {slab.name for slab in statements(native[0], Smem)}
    assert {"_b1_smem", "_b1s_smem"} <= slabs, "the second channel has no slabs of its own"

    r = ref.outputs["act"].astype(np.float32).reshape(-1)
    c = np.asarray(got.outputs["act"]).astype(np.float32).reshape(-1)
    rel = np.abs(c - r) / max(float(np.abs(r).max()), 1e-9)
    assert float(np.median(rel)) < 1e-4, "a systematic shift, not the fused-scale rounding"
    assert float(rel.max()) < 2e-3, "past one fused-scale rounding per side"


def _fp4_tma_program(tmp_path, channels, *, m, k):
    """Stored activation codes under the block-scaled cell: a linear reading a quantized
    activation, a single-channel contraction, or the fused gate/up pair's two channels.
    Both keep the activation encode in a kernel of its own, so every operand of the cell is a
    stored buffer."""
    if channels == 1:
        return _w4a4_shared_linears(tmp_path, ("q",), m=m, n=128, k=k, norm=False), 0.5
    return _w4a4_gate_times_up(tmp_path, m=m, n=128, k=k), 0.02


def _fp4_tma_pins(stage: str) -> dict:
    return {"TILE": "mma_m16n8k64_e2m1_f32/f1x2/k4", "WORK": "w1x2", "STAGE": stage, "PLACE": "fuse", "REDUCE": "", "FAST_MATH": "False"}


@pytest.mark.parametrize("channels", [1, 2])
def test_fp4_tma_copies_each_stored_buffer_by_box_ahead_of_the_mma(tmp_path, channels):
    """The TMA form of the cell: one descriptor per stored buffer (the activation's codes and scales,
    and each weight's), no cp.async left for them, and under a two-slot ring the next chunk's box
    copies issue before this chunk's wait and its native mma."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    g, _ = _fp4_tma_program(tmp_path, channels, m=16, k=1024)
    with pinned_knobs(_fp4_tma_pins("d2/smem-tma")):
        _, kernels = compile_with_kernels(g, ctx=Context.from_target((12, 0)))
    native = _native(kernels)
    assert native, "the pinned block-scaled cell never reached a kernel"
    for kernel in native:
        assert len({descriptor.name for descriptor in statements(kernel, TmaDescriptor)}) == 2 + 2 * channels
        assert not statements(kernel, CpAsyncCopy)
        assert [tuple(slab.extents) for slab in statements(kernel, Smem) if slab.name == "_mbar"] == [(2,)]
        chunk = next(loop for loop in statements(kernel, Loop) if loop.axis.name.startswith("_ks"))
        order = [type(stmt) for stmt in chunk.body.iter() if isinstance(stmt, (TmaLoad, MbarrierWait, MmaSyncPtx))]
        assert order.index(TmaLoad) < order.index(MbarrierWait) < order.index(MmaSyncPtx)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.skipif((device_compute_capability() or (0, 0))[0] != 12, reason="block-scaled FP4 mma requires sm_12x")
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize(("ring", "k"), [("d1", 4096), ("d2/p2", 4096), ("d3", 4096), ("d4/p2", 4096), ("d2", 512)])
def test_fp4_tma_matches_cp_async_bit_for_bit(tmp_path, channels, ring, k):
    """Only the copy mechanism differs between the two transports, so on the same buffers, tile,
    ring depth and register buffering the outputs agree to the bit, launch after launch. Sixteen
    chunks wrap every ring and flip each slot's barrier parity more than once; two chunks fill a
    two-slot ring once and never wrap it. 24 rows leave the second M tile partial, where the box
    zero-fills the rows cp.async clamps. Separately, the output stays within the cell's declared gap
    to the numpy reference."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    m = 24
    g, amplitude = _fp4_tma_program(tmp_path, channels, m=m, k=k)
    feed = {"x": (np.random.default_rng(5).standard_normal((m, k)) * amplitude).astype(np.float16)}
    data = load_constants_from_safetensors(g, str(tmp_path))
    ref, _ = NumpyBackend().run(g, input_data={**data, **feed})
    depth, *register = ring.split("/")
    outputs = {}
    for transport in ("smem-async", "smem-tma"):
        backend = CudaBackend()
        with pinned_knobs(_fp4_tma_pins("/".join((depth, transport, *register)))):
            compiled, kernels = compile_with_kernels(g)
            native = _native(kernels)
            assert native and all(bool(statements(kernel, TmaLoad)) == (transport == "smem-tma") for kernel in native)
            runs = [backend.run(compiled, input_data={**data, **feed})[0] for _ in range(2)]
        outputs[transport] = [np.asarray(run.outputs[out]) for run in runs for out in g.outputs]
    async_out, tma_out = outputs["smem-async"], outputs["smem-tma"]
    assert all(np.array_equal(a, t) for a, t in zip(async_out, tma_out, strict=True)), "TMA and cp.async disagree"
    assert all(np.array_equal(a, async_out[i % len(g.outputs)]) for i, a in enumerate(tma_out)), "a repeated launch changed"
    for i, out in enumerate(g.outputs):
        r = ref.outputs[out].astype(np.float32).reshape(-1)
        rel = np.abs(tma_out[i].astype(np.float32).reshape(-1) - r) / max(float(np.abs(r).max()), 1e-9)
        assert float(np.median(rel)) < 1e-4 and float(rel.max()) < 2e-3, out


def _seams_of(g):
    """Every kernel's cuttable placement seams after the tile LIFT, as ``(tile, seams)``."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams

    looped = Pipeline.build(LOOP_PASSES).run(g)
    tiled = Pipeline.build(["tile/lift"], select={"lift"}).run(looped, ctx=Context.from_target((12, 0)))
    tiles = [node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp)]
    return [(tile, cuttable_seams(tile)) for tile in tiles]


def _buffers_read(term) -> frozenset:
    """The buffers a term's whole tree loads."""
    from emmy.compiler.ir.stmt import Load

    return frozenset(stmt.input for fold in _folds(term) for stmt in fold.lift.body if isinstance(stmt, Load))


def test_every_block_scaled_contraction_is_a_placement_seam(tmp_path):
    """A contraction whose operands read as a block-scaled packed pair is a seam of its kernel.

    Cutting it gives it a kernel whose grid supplies the output-axis pair a fragment needs, which is how the cell
    reaches this shape at all. Its decoded operands are seams too, as every value read at more coordinates than it is
    computed over is: cutting one stores the decoded values and the contraction then reads a plain operand, and
    evidence decides whether that pays. A subroutine is told from the others of its kernel by the buffers it reads, the
    tensors' own scales aside, which stand behind the sum and not in it."""
    seen = 0
    for tile, seams in _seams_of(_w4a4_gate_up_down(tmp_path, m=16, k=128)):
        pairs = [t for t in _folds(tile.op) if t.as_contraction() is not None and _edge_readings(tile, t)[0] is not None]
        offered = {frozenset(b for b in seam.target.buffers if not b.endswith("_scale_2")) for seam in seams if seam.target is not None}
        for con in pairs:
            seen += 1
            # A kernel's root sum, its scales behind it, is the kernel: only a nested contraction is asked for its own seam.
            root = con is tile.op or any(con is operand for operand in tile.op.operands)
            assert root or _buffers_read(con) in offered, "a block-scaled contraction lost its cuttable seam"
    assert seen, "the fixture offered no block-scaled contraction to ask about"


def test_every_packed_value_is_exact_in_its_unit():
    """Every 4-bit code times every block scale, counted in ``PACKED_UNIT``, is a number of both 16-bit types."""
    codes = decode_f4(np.arange(16, dtype=np.uint8)).astype(np.float64)
    scales = decode_f8(np.arange(256, dtype=np.uint8), "f8e4m3").astype(np.float64)
    values = np.multiply.outer(codes, scales[np.isfinite(scales)]) * PACKED_UNIT
    assert np.abs(values).max() == 1.3125
    np.testing.assert_array_equal(values.astype(np.float16), values)
    np.testing.assert_array_equal(decode_bf16(encode_bf16(values.astype(np.float32))), values)


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("activations", [True, False])
def test_a_packed_weights_tensor_scale_stands_behind_the_sum(tmp_path, dtype, activations):
    """The sum reads no tensor scale. Two packed operands are f16 in every model, so a card that multiplies no bf16 has a
    tile for them; one beside a value of the model keeps the model's type."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.schedule.classic import refusals
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.passes.tile._row import lift_kernel

    volta = Context.from_target((7, 0))
    looped = Pipeline.build(LOOP_PASSES).run(_w4a4_linear(tmp_path, m=16, n=128, k=256, dtype=dtype, activations=activations))
    tiled = Pipeline.build(["tile/lift"], select={"lift"}).run(looped, ctx=volta)
    tiles = [node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp)]
    ((tile, con),) = [(tile, t) for tile in tiles for t in _folds(tile.op) if t.as_contraction() is not None and len(t.operands) == 2]
    assert not any(name.endswith("_scale_2") for name in _buffers_read(con))
    assert any(name.endswith("_scale_2") for name in _buffers_read(tile.op))
    again = lift_kernel(LoopOp(body=tile.stored_body, inputs=tile.inputs, outputs=tile.outputs))
    assert str(again.stored_body).count(" * ") == str(tile.stored_body).count(" * "), "a value counted in the unit is split a second time"
    tail, _ = refusals._fragment_projection(tile, con)
    assert bool(refusals._atom_families(tile, volta, con, tail, tile.packed_reading(con))) == (activations or dtype == "f16")


def _pair_terms(tmp_path):
    """The bound block-scaled contractions as ``(tile, contraction, pair reading)``."""
    from emmy.compiler.ir.schedule.packing import match_packed_pair_node

    out = []
    for tile, con in _bound_contractions(tmp_path):
        pair = match_packed_pair_node(con, tile.inputs)
        if pair is not None:
            out.append((tile, con, pair))
    return out


def test_a_pair_the_block_scaled_cell_cannot_bind_takes_the_atoms_of_its_decoded_values(tmp_path):
    """The cell loads every B fragment out of a buffer, takes one multiplicand dtype across its channels, and needs its
    atom to exist on the target. A product that misses one of the three is a product of the values its operands decode
    to, and is offered the atoms of those."""
    from dataclasses import replace

    from emmy.compiler.context import Context
    from emmy.compiler.ir.schedule.catalog import ATOM_REGISTRY
    from emmy.compiler.ir.schedule.classic import refusals

    tile, con, pair = _pair_terms(tmp_path)[0]
    tail, states = refusals._fragment_projection(tile, con)

    def offered(ctx, pair):
        packed = (tile.packed_reading(con)[0], pair)
        assert refusals._node_refusal(tile, ctx, con, refusals._fragment_epilogue_ok(tail, states), packed) is None
        atoms = refusals._atom_families(tile, ctx, con, tail, packed)
        return {ATOM_REGISTRY[name].operand_dtype("a").logical_elems for name in atoms}

    blackwell = Context.from_target((12, 0))
    assert offered(blackwell, pair) == {2}
    computed = replace(pair, b=tuple(replace(side, bits=None) for side in pair.b))
    assert offered(blackwell, computed) == {1}
    # The A-side block scale is a Load at a different storage dtype, so it stands in for a second channel whose codes
    # disagree with the first's.
    mixed = replace(pair, b=(*pair.b, replace(pair.b[0], bits=pair.a.scale)))
    assert offered(blackwell, mixed) == {1}
    assert offered(Context.from_target((8, 9)), pair) == {1}


def _one_product_summed_twice():
    """The corpus's W4A4 linear as a program, and the same with a second output, half of the same sum computed again."""
    import re
    from pathlib import Path

    from emmy.compiler.pipeline.search.golden import GoldenFile

    case = Path(__file__).parents[1] / "realization/cases/matmul/nvfp4-w4a4-packed-slab.json"
    document = GoldenFile.load(case, repository=False)
    once = document.executable(document.kernels[0], {})
    program = document.kernels[0].loop_ir
    node = program["nodes"][-1]
    nest = node["attrs"]["body"].splitlines()
    total = nest[-1].split()[-1]
    again = [re.sub(r"\b((?:in|idx|acc)\w*__\w+)\b", r"\1_b", line) for line in nest[2:-1]]
    node["attrs"]["body"] = "\n".join([*nest, *again, f"    half = 0.5 * {total}_b", "    halved[a0, a2] = half"])
    node["outputs"].append(["halved", *node["outputs"][0][1:]])
    program["outputs"].append("halved")
    twice = Graph.from_wire(program)
    for name in once.nodes.keys() - {"linear"}:  # the constants as the program binds them
        twice.nodes[name].op = once.nodes[name].op
    twice.inputs = list(once.inputs)
    return once, twice


def _summed_twice_pins(stage: str) -> dict:
    return {"FAST_MATH": False, "WORK": "w2x8", "TILE": "mma_m16n8k64_e2m1_f32/f1x2/k4", "REDUCE": "", "STAGE": stage}


@pytest.mark.parametrize("stage", ["d1/smem-async", "d2/smem-tma"])
def test_two_sums_of_one_product_are_two_channels_of_the_block_scaled_cell(stage):
    """A kernel may sum one product of packed operands twice, and the lift folds both over one loop: two channels over one
    weight edge. The pair has a side for each channel, so every channel's slabs and its per-tensor scale are there."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    _, twice = _one_product_summed_twice()
    with pinned_knobs(_summed_twice_pins(stage)):
        _, kernels = compile_with_kernels(twice, ctx=Context.from_target((12, 0)))
    (kernel,) = _native(kernels)
    slabs = {slab.name for slab in statements(kernel, Smem)}
    assert {"_b_smem", "_bs_smem", "_b1_smem", "_b1s_smem"} <= slabs


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.skipif((device_compute_capability() or (0, 0))[0] != 12, reason="block-scaled FP4 mma requires sm_12x")
def test_two_sums_of_one_product_are_each_the_sum():
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    once, twice = _one_product_summed_twice()
    rng, feed = np.random.default_rng(0), {}
    for name, node in twice.nodes.items():
        if name == "linear" or name.endswith("_f4_pairs"):
            continue
        shape = tuple(int(extent.as_static()) for extent in node.output.shape)
        # The bytes of positive e4m3 scales around one; every byte is a pair of codes.
        feed[name] = (
            rng.uniform(0.5, 2, shape).astype(np.float32)
            if name.endswith("_2")
            else rng.integers(*((0x30, 0x48) if "scale" in name else (0, 256)), shape, np.uint8)
        )
    outputs = []
    for graph in (once, twice):
        with pinned_knobs(_summed_twice_pins("d2/smem-async")):
            compiled, _ = compile_with_kernels(graph)
            outputs.append(CudaBackend().run(compiled, input_data=feed)[0].outputs)
    (single, both) = outputs
    assert np.abs(single["linear"]).max() > 1
    np.testing.assert_array_equal(both["linear"], single["linear"])
    np.testing.assert_array_equal(both["halved"], 0.5 * single["linear"])
