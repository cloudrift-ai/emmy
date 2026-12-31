"""The packed byte-slab stage over a block-scaled fp8 weight, and the fill's per-chunk statistic.

An fp8 weight whose scale changes every 128 elements along K cannot move its scale onto the
epilogue, so it reaches the tensor cores as a computed B. The packed byte-slab stage reads it the
way it reads a packed-pair weight: the bytes copy verbatim, the block scales fill a small f32 slab,
and the fragment load converts, scales and rounds once — the compute fill's own arithmetic, so the
two are bit-identical. The grouped activation quantize in front of it is a per-row statistic over
each 128-wide K group, which a staged chunk inside that group evaluates once per row.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from emmy.compiler.dtype import BF16, F8E4M3, F32
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.kernel.ir import FragmentLoad, Smem, WarpShuffle
from emmy.compiler.ir.schedule.packing import match_packed_kblock_b
from emmy.compiler.ir.schedule.views import cone_seam
from emmy.compiler.ir.stmt import Assign, Body, Let, Load, Loop, Write, parse_body
from tests.compiler.helpers import compile_with_kernels, requires_cuda, requires_sm, rootmost_cuts, statements

pytest.importorskip("torch")

K16 = "mma_m16n8k16_f16_f32"
K16_BF16 = "mma_m16n8k16_bf16_f32"


def _linear(tmp_path, *, m=16, k=256, n=256, dtype="bfloat16"):
    """``nn.Linear`` written as a block-FP8 checkpoint and read back: the weight's decode cone and
    the grouped dynamic activation in front of the matmul."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.loader.synthesize import quantize_and_spell

    code = f"nn.Linear({k},{n},bias=False,dtype=torch.{dtype})(torch.randn({m},{k},dtype=torch.{dtype}))"
    graph, _, bundle = graph_from_code(code)
    ckpt, spelled, marked = quantize_and_spell(graph, bundle, tmp_path / "ckpt", scheme="fp8-block")
    assert (spelled, marked) == (1, 1)
    return graph, bundle, ckpt


def _pins(place: str, stage: str, *, graph=None, atom: str = K16_BF16, chunk: str = "k8", reduce: str = "") -> dict:
    # The reduction is pinned, unsplit by default: a split is the kernel-set pick's call, which a prior refit moves.
    # The cut cuts ``graph``'s kernel at its root-most seam, the one at the frontier.
    return {
        **({"PLACE": "fuse"} if place == "fuse" else rootmost_cuts(graph)),
        "REDUCE": reduce,
        "WORK": "w1x4",
        "TILE": f"{atom}/f1x1/{chunk}",
        "STAGE": stage,
    }


def _lower(graph, pins):
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    with pinned_knobs(pins):
        return compile_with_kernels(graph, ctx=Context.from_target((12, 0)))[1]


@pytest.mark.parametrize(
    ("scale_index", "position", "block"),
    [
        ("n", "k", None),
        ("n / 128, k / 128", "k", 128),
        ("n", "128 * partition + k", None),
        ("n / 128, partition", "128 * partition + k", 128),
        ("n / 128, partition", "partition * 128 + k", 128),
        ("n / 128, partition / 2", "64 * partition + k", 64),
    ],
)
def test_an_fp8_weight_reads_as_one_value_bytes_only_under_a_k_block_scale(scale_index, position, block):
    """The decode cast of a stored fp8 byte times its scale: a scale that changes along K is a
    128-block reading one byte per element; one constant along K is not — it moves onto the
    epilogue instead. The slice of a split that lies inside one block reads the scale by the
    partition: that is one block of the slice's length."""
    cone = list(
        parse_body(
            f"""
            in0 = load w_scale[{scale_index}]
            in1 = load w_bits[n, {position}]
            v0 = from_f8e4m3(in1)
            v1 = multiply(in0, v0)
            """
        )
    )
    inputs = {"w_bits": Tensor("w_bits", (256, 256), F8E4M3), "w_scale": Tensor("w_scale", (2, 2) if block else (256,), F32)}
    read = match_packed_kblock_b(cone, "k", inputs)
    if block is None:
        assert read is None
    else:
        assert (read.per_byte, read.block, read.bits.input, str(read.factor)) == (1, block, "w_bits", "in0")


@pytest.mark.parametrize(("scale_index", "position"), [("n, k / 128", "k"), ("n, partition", "128 * partition + k")])
@pytest.mark.parametrize("factor", ["k", "in0"])
def test_a_factor_that_computes_with_k_is_no_block_scale(scale_index, position, factor):
    """The scale slab holds the factor once per block, so ``k`` in its arithmetic declines as ``k`` in an index does."""
    cone = list(
        parse_body(
            f"""
            in0 = load w_scale[{scale_index}]
            in1 = load w_bits[n, {position}]
            v0 = from_f8e4m3(in1)
            v1 = multiply(in0, {factor})
            v2 = multiply(v1, v0)
            """
        )
    )
    inputs = {"w_bits": Tensor("w_bits", (256, 256), F8E4M3), "w_scale": Tensor("w_scale", (256, 2), F32)}
    assert (match_packed_kblock_b(cone, "k", inputs) is None) == (factor == "k")


def test_the_cut_linear_lowers_to_the_fp8_byte_slab(tmp_path):
    """Under a copy stage the weight stages as raw e4m3 bytes in padded rows beside an f32 scale
    slab, and one drain reads both; no 16-bit weight tile and no packed-pair table appear."""
    graph, _, _ = _linear(tmp_path)
    kernels = _lower(graph, _pins("cut", "d2/smem-async", graph=graph))
    b_loads = [load for load in statements(kernels, FragmentLoad) if load.role == "b"]
    assert b_loads and all(
        load.staged and load.b_trans and (load.src_dtype, load.dtype) == (F8E4M3, BF16) and load.scale_buffer == "_bs_smem"
        for load in b_loads
    ), "one drain reads the e4m3 bytes and their scale"
    # tile_n = 32 rows of (128 bytes + the 16 B pad), two ring slots; one f32 scale per row.
    slabs = {smem.name: (smem.dtype.name, math.prod(smem.extents)) for smem in statements(kernels, Smem)}
    assert slabs["_b_smem"] == ("f8e4m3", 9216) and slabs["_bs_smem"] == ("f32", 32)
    assert not [load for load in statements(kernels, FragmentLoad) if load.src_dtype.name.startswith("f4")], "no packed-pair table"


def test_the_compute_fill_reads_the_weight_in_runs(tmp_path):
    """The compute fill lays its slab along K, the axis the stored weight is contiguous on: each lane's run of eight
    cells is one 8-byte load and one scale, not a byte and a scale from each of eight rows."""
    graph, _, _ = _linear(tmp_path)
    kernels = _lower(graph, _pins("cut", "d1/smem", graph=graph))
    widths = {
        name: {len(load.names) for load in statements(kernels, Load) if load.input == f"p_weight_{name}"} for name in ("bits", "scale")
    }
    assert widths == {"bits": {8}, "scale": {1}}
    assert len([load for load in statements(kernels, Load) if load.input == "p_weight_scale"]) == 1, "one block holds the run"


def test_the_scalar_drain_keeps_the_filled_weight_in_rows_along_n(tmp_path):
    """The scalar drain reads one cell a lane across N, so it fixes the slab's layout, whatever the weight's."""
    graph, _, _ = _linear(tmp_path)
    pins = {**_pins("cut", "d1/smem", graph=graph), "WORK": "t8x8", "TILE": "f2x4"}
    (slab,) = [smem for smem in statements(_lower(graph, pins), Smem) if smem.name == "_b_smem"]
    assert slab.extents[1] == 32 != slab.extents[0], "tile_n = 8 lanes x 4 registers along the row"


@pytest.mark.parametrize(
    ("reads", "n", "k", "trans"),
    [
        (("n, k", "n / 128, k / 128"), 256, 256, True),
        (("512 * (n / 256) + n % 256, k", "n / 128, k / 128"), 512, 256, True),
        (("256 * (n / 256) + n, k", "n / 128, k / 128"), 512, 256, True),
        (("k, n", "k / 128, n / 128"), 256, 256, False),
        (("n, k", "n, 0"), 256, 256, True),
        (("k, n", "k, 0"), 256, 256, False),
        (("n, k", "k, n"), 256, 256, False),
        (("n, k", "n / 128, k / 128"), 256, "k", False),
        (("k, n", "k / 128, n / 128"), 250, 256, True),
    ],
)
def test_a_filled_weight_runs_along_the_axis_it_is_stored_on(reads, n, k, trans):
    """The slab's rows run along the axis with fewer reads that leave their neighbours, however the index spells it;
    a scale constant over a run, or stored along either axis, turns nothing. The fill clamps a symbolic K and a tile
    past N, so those hold no run."""
    from emmy.compiler.ir.schedule import Tile, Work
    from emmy.compiler.ir.schedule.staging import filled_b_trans

    node, inputs, mn, ka = _block_fp8_node("m, k", (16, 1024), n=n, k=k, reads=reads)
    tile = Tile.parse(f"{K16_BF16}/f1x2/k8", Work.parse("w1x1")).at(*mn)
    assert filled_b_trans(node, tile, ka, inputs, BF16) == trans


def test_a_split_slice_one_block_long_lowers_to_the_fp8_byte_slab(tmp_path):
    """Each slice of a split of K into the scale blocks reads one scale per row: the same byte slab and scale slab
    as the unsplit matmul's, whose chunk is one block long too. A slice is one chunk, so its ring is one slot."""
    graph, _, _ = _linear(tmp_path)
    kernels = _lower(graph, _pins("cut", "d1/smem-async", graph=graph, reduce="g2k"))
    b_loads = [load for load in statements(kernels, FragmentLoad) if load.role == "b"]
    assert b_loads and all((load.src_dtype, load.scale_buffer) == (F8E4M3, "_bs_smem") for load in b_loads)
    assert {smem.name: math.prod(smem.extents) for smem in statements(kernels, Smem)}["_bs_smem"] == 32


def test_the_fused_quantize_refills_its_group_statistic_every_chunk(tmp_path):
    """Fused into the matmul, the activation's group maximum is a warp reduce at the head of each
    chunk's fill rather than a 128-element scan per slab cell."""
    graph, _, _ = _linear(tmp_path)
    ((grid,),) = [kernel.body for kernel in _lower(graph, _pins("fuse", "d2/smem-async")).values()]
    loop = next(i for i, stmt in enumerate(grid.body) if isinstance(stmt, Loop) and stmt.axis.name == "_ks")
    head, chunk = list(Body(grid.body[:loop]).iter()), list(Body((grid.body[loop],)).iter())
    ((state, extents),) = [(smem.name, smem.extents) for smem in head if isinstance(smem, Smem) and smem.name.startswith("_a_stat_")]
    assert extents == (16,)
    assert any(isinstance(stmt, WarpShuffle) for stmt in chunk), "a warp reduce at the head of each chunk's fill"
    assert any(isinstance(stmt, Write) and stmt.output == state for stmt in chunk), "the chunk refills the statistic"


def test_the_seam_reads_the_group_maximum_as_a_per_chunk_statistic(tmp_path):
    """The activation's group maximum varies with K only through its 128-wide group, so the seam
    splits it off the per-cell body as a chunk statistic over that block; the rest stays per cell."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph, _, _ = _linear(tmp_path)
    # The seam is the fused kernel's: the reduction is pinned unsplit, so the kernel-set pick (a prior's call on a
    # cold pool, which a refit moves) cannot hand this test a split's partial piece.
    with pinned_knobs({"PLACE": "fuse", "REDUCE": ""}):
        tiled = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut", "tile/schedule"]).run(graph, ctx=Context.from_target((12, 0)))
    tile = next(node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp))
    node = next(site.node for site in tile.sites if site.node.as_contraction() is not None)
    _pro, cell, _stats, (chunk_pro, chunk_stats, block) = cone_seam(node.operands[0], node.axis, tile.axes)
    assert block == 128 and len(chunk_stats) == 1
    assert chunk_stats[0] not in {name for stmt in cell for name in stmt.defines()}, "the cell reads the statistic, it never computes it"


def test_a_chunk_body_that_computes_a_row_statistic_does_not_reload_it(tmp_path):
    """A fused SwiGLU reads the SiLU constant both in the row prologue and inside its gate/up chunk
    body, which computes that value itself. The chunk refill bridges only what the body reads and
    does not define, so each name is declared once."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.context import Context
    from emmy.compiler.loader.synthesize import quantize_and_spell
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    code = (
        "from transformers import Qwen3Config\n"
        "from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP\n"
        "Qwen3MLP(Qwen3Config(hidden_size=256, intermediate_size=256)).half()(torch.randn(16, 256, dtype=torch.float16))"
    )
    graph, _, bundle = graph_from_code(code)
    quantize_and_spell(graph, bundle, tmp_path / "ckpt", scheme="fp8-block")
    # The claim is about the staged compute fill's chunk body, so the root is pinned to it and the reduction
    # unsplit: a cold pool this size is one seeded descent, not a choice of tier. The gate and up contractions
    # nested in the fill take no transport of their own.
    staged = {"STAGE@inner": "d1/smem", "STAGE@inner.1/map.1/inner": "", "STAGE@inner.1/map.2/reduce.1/inner": ""}
    with pinned_knobs({"PLACE": "fuse", "REDUCE": "", **staged}):
        _, kernels = compile_with_kernels(graph, ctx=Context.from_target((7, 0)))
    (kernel,) = kernels.values()
    assert any(smem.name.startswith("_a_stat_") for smem in statements(kernel, Smem))
    (chunk,) = [loop for loop in statements(kernel, Loop) if loop.axis.name == "_ks"]
    # Every scope of the chunk binds each value once (a fragment is a register set its loads refill, not a binding).
    for stmt in (chunk, *Body((chunk,)).iter()):
        for scope in stmt.nested():
            declared = [name for inner in scope if isinstance(inner, (Assign, Load, Let)) for name in inner.defines()]
            assert len(declared) == len(set(declared)), sorted(name for name in declared if declared.count(name) > 1)


def _run(graph, bundle, ckpt, pins):
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.loader.safetensors import load_constants_from_safetensors
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    backend = CudaBackend()
    with pinned_knobs(pins):
        compiled = backend.compile(graph)
    data = dict(load_constants_from_safetensors(compiled, str(ckpt)))
    x = bundle[1][0].detach()
    data[compiled.inputs[0]] = x.view(torch.uint16).numpy() if x.dtype == torch.bfloat16 else x.numpy()
    result, _ = backend.run(compiled, input_data=data)
    return np.asarray(result.outputs[compiled.outputs[0]])


@requires_cuda
@pytest.mark.parametrize("reduce", ["", "g4k", "g8k"])
@pytest.mark.parametrize(
    ("dtype", "atom", "stage"),
    [
        ("bfloat16", K16_BF16, "d2/smem-async"),
        ("float16", K16, "d2/smem-async"),
        pytest.param("bfloat16", K16_BF16, "d2/smem-tma", marks=requires_sm(9)),
    ],
)
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_the_byte_slab_matches_the_compute_fill_bit_for_bit(tmp_path, dtype, atom, stage, reduce):
    """The staged fp8 drain and the compute fill hand the tensor cores the same 16-bit values, so
    the matmul agrees to the bit on either copy transport and either fragment dtype, whole or split
    into slices of one scale block or half of one."""
    graph, bundle, ckpt = _linear(tmp_path, k=512, n=512, dtype=dtype)
    # Each slice streams two chunks, so a two-slot ring is one: a stream of one chunk holds one slot whatever the pin.
    pins = dict(atom=atom, reduce=reduce, chunk={"": "k8", "g4k": "k4", "g8k": "k2"}[reduce])
    staged = _run(graph.copy(), bundle, ckpt, _pins("cut", stage, graph=graph, **pins))
    filled = _run(graph.copy(), bundle, ckpt, _pins("cut", "d1/smem", graph=graph, **pins))
    assert np.array_equal(staged, filled)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@requires_sm(8)
def test_the_fused_quantize_matches_the_cut_one_bit_for_bit(tmp_path):
    """The per-chunk group statistic computes the activation the quantize kernel writes, value for
    value, so fusing it into the matmul's fill changes nothing the tensor cores see."""
    graph, bundle, ckpt = _linear(tmp_path, k=512, n=512)
    fused = _run(graph.copy(), bundle, ckpt, _pins("fuse", "d2/smem-async"))
    cut = _run(graph.copy(), bundle, ckpt, _pins("cut", "d2/smem-async", graph=graph))
    assert np.array_equal(fused, cut)


def _block_fp8_node(a_index: str, a_shape: tuple, *, n: int = 256, k: int | str = 256, reads=("n, k", "n / 128, k / 128")):
    """``x @ decode(w)`` over a 128x128 block-scaled fp8 weight, the activation ``x`` read at ``a_index``, the weight
    and its scale at ``reads``."""
    from emmy.compiler.dim import Dim
    from emmy.compiler.dtype import BF16
    from emmy.compiler.ir.axis import Axis
    from tests.compiler.terms import contraction, projection

    cone = projection(
        body=parse_body(
            f"""
            in0 = load w_scale[{reads[1]}]
            in1 = load w_bits[{reads[0]}]
            v0 = from_f8e4m3(in1)
            v1 = multiply(in0, v0)
            """
        )
    )
    ka = Axis("k", Dim(k))
    [a] = parse_body(f"bf16 a = load x[{a_index}]")
    node = contraction(ka, a, (cone, "acc"))
    inputs = {
        "x": Tensor("x", a_shape, BF16),
        "w_bits": Tensor("w_bits", (1024, 1024), F8E4M3),
        "w_scale": Tensor("w_scale", (1024, 1024), F32),
    }
    return node, inputs, (Axis("m", Dim(16)), Axis("n", Dim(n))), ka


@pytest.mark.parametrize(("a_index", "a_shape", "tma"), [("m, k", (16, 256), True), ("k", (256,), False)])
def test_a_row_less_activation_declines_the_tma_byte_slab(a_index, a_shape, tma):
    """A TMA box copies rows of each operand's gmem tensor. A width-1 product reads its activation as a bare vector,
    which no box of rows can address, so the byte-slab stage never offers TMA there (the descriptor refused it at
    launch: "shape [5120] cannot be collapsed to match box [16, 2, 64]"); cp.async copies the vector and resolves."""
    from emmy.compiler.ir.schedule import Stage, Tile, Work
    from emmy.compiler.ir.schedule.staging import resolve_warp_stage

    node, inputs, mn, ka = _block_fp8_node(a_index, a_shape)
    tile = Tile.parse(f"{K16_BF16}/f1x2/k8", Work.parse("w1x1")).at(*mn)
    assert (resolve_warp_stage(node, tile, Stage.parse("d2/smem-tma"), 100 * 1024, inputs, k_axis=ka) is not None) == tma
    assert resolve_warp_stage(node, tile, Stage.parse("d2/smem-async"), 100 * 1024, inputs, k_axis=ka) is not None
