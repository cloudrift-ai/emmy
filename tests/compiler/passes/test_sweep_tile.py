"""A contraction whose output rides a store's sweep takes a tile walked by a loop of the block: the grid tile, its
cells the block's threads, inside the loop of steps of a kernel that runs its recurrence itself."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.kernel.ir import MmaSyncPtx, Smem
from emmy.compiler.ir.schedule.classic.refusals import _swept_root_refusal
from emmy.compiler.ir.schedule.classic.schedule import classic_node_key, classic_stage_key, classic_state_keys
from emmy.compiler.ir.stmt import Let, Load, Loop, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import loaded_buffers
from emmy.compiler.pipeline import LOOP_PASSES, TILE_PASSES, LoweringError, Pipeline, RuleSkipped
from emmy.compiler.pipeline.fork import iter_leaves
from emmy.compiler.pipeline.passes.lowering.kernel._factor import _ordered
from emmy.compiler.pipeline.passes.lowering.kernel._stage import CtaTile, cp_async_fill
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import binder_refusal, compile_with_kernels, one_kernel, requires_cuda, tile_shapes

classic_forks = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").classic_forks

# A linear state over four chunks of sixteen rows; each chunk's output is the query against the state the chunk before
# left, normalized over its row. The norm mixes the state's columns, so the grid binds the batch alone and every
# product of a chunk rides the block's sweeps.
_LINEAR = """
import torch, torch.nn as nn
class Linear(nn.Module):
    def forward(self, q, k, v, state):
        q, k, v = q.reshape(4, 4, 16, 32), k.reshape(4, 4, 16, 32), v.reshape(4, 4, 16, 32)
        outs = []
        for c in range(4):
            o = q[:, c] @ state
            outs.append(o * torch.rsqrt((o * o).mean(-1, keepdim=True) + 1e-6))
            state = state + k[:, c].transpose(1, 2) @ v[:, c]
        return torch.stack(outs, 1)
m = Linear()
m(torch.randn(4, 64, 32) * 0.3, torch.randn(4, 64, 32) * 0.3, torch.randn(4, 64, 32) * 0.3, torch.randn(4, 32, 32))
"""
# The same, normalized over groups of sixteen columns: the output's column is read as two loops, its digits.
_GROUP = _LINEAR.replace(
    "            outs.append(o * torch.rsqrt((o * o).mean(-1, keepdim=True) + 1e-6))",
    "            g = o.reshape(4, 16, 2, 16)\n"
    "            outs.append((g * torch.rsqrt((g * g).mean(-1, keepdim=True) + 1e-6)).reshape(4, 16, 32))",
)
# Beside it, each chunk's scores of its queries against its keys: both operands run along the contraction in memory,
# which is what a fragment read straight from memory takes. In 16-bit operands that product takes an mma tile.
_BF16 = (
    _LINEAR.replace("torch.randn(4, 64, 32) * 0.3", "(torch.randn(4, 64, 32) * 0.3).bfloat16()")
    .replace("torch.randn(4, 32, 32))", "torch.randn(4, 32, 32).bfloat16())")
    .replace("        outs = []\n", "        outs, scores = [], []\n")
    .replace("            state = state +", "            scores.append(q[:, c] @ k[:, c].transpose(1, 2))\n            state = state +")
    .replace("return torch.stack(outs, 1)", "return torch.stack(outs, 1), torch.stack(scores, 1)")
)
# And a second product of the same kind, the values against the keys: two tiles in one kernel.
_TWO = (
    _BF16.replace("outs, scores = [], []", "outs, scores, pairs = [], [], []")
    .replace("            state = state +", "            pairs.append(v[:, c] @ k[:, c].transpose(1, 2))\n            state = state +")
    .replace("torch.stack(scores, 1)", "torch.stack(scores, 1), torch.stack(pairs, 1)")
)
# Two products sharing the queries: against the keys, and against themselves.
_SHARED = (
    _BF16.replace("outs, scores = [], []", "outs, scores, selfs = [], [], []")
    .replace("            state = state +", "            selfs.append(q[:, c] @ q[:, c].transpose(1, 2))\n            state = state +")
    .replace("torch.stack(scores, 1)", "torch.stack(scores, 1), torch.stack(selfs, 1)")
)
# Two heads in a block: the heads are a sweep beside each product's own two, which the block's threads share out.
_HEADS = """
import torch, torch.nn as nn
class Linear(nn.Module):
    def forward(self, q, k, v, state):
        q, k, v = q.reshape(4, 2, 4, 16, 32), k.reshape(4, 2, 4, 16, 32), v.reshape(4, 2, 4, 16, 32)
        outs, scores = [], []
        for c in range(4):
            o = q[:, :, c] @ state
            outs.append(o * torch.rsqrt((o * o).mean(-1, keepdim=True) + 1e-6))
            scores.append(q[:, :, c] @ k[:, :, c].transpose(-1, -2))
            state = state + k[:, :, c].transpose(-1, -2) @ v[:, :, c]
        return torch.stack(outs, 2), torch.stack(scores, 2).sum(1)
m = Linear()
x = (torch.randn(4, 2, 64, 32) * 0.3).bfloat16()
m(x, (torch.randn(4, 2, 64, 32) * 0.3).bfloat16(), (torch.randn(4, 2, 64, 32) * 0.3).bfloat16(), torch.randn(4, 2, 32, 32).bfloat16())
"""
# The same in f16; with the keys and values arriving as fp8 bytes the program converts; and with chunks of one row.
_F16 = _BF16.replace("bfloat16", "half")
_FP8 = _BF16.replace(
    "        q, k, v = q.reshape", "        k, v = k.to(torch.bfloat16), v.to(torch.bfloat16)\n        q, k, v = q.reshape"
).replace(
    "(torch.randn(4, 64, 32) * 0.3).bfloat16(), (torch.randn(4, 64, 32) * 0.3).bfloat16(), (torch.randn(4, 64, 32) * 0.3).bfloat16()",
    "(torch.randn(4, 64, 32) * 0.3).bfloat16(), (torch.randn(4, 64, 32) * 0.3).to(torch.float8_e4m3fn), "
    "(torch.randn(4, 64, 32) * 0.3).to(torch.float8_e4m3fn)",
)
# A batched product beside an unrelated one, in one kernel with no grid: the batch, which both operands index, is a
# loop of the sweep standing between the loops of the product's two sides.
_BATCH = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, a, b, x):
        return torch.einsum("bik,bkj->ibj", a, b), x * 2.0
m = M()
m(torch.randn(2, 8, 8), torch.randn(2, 8, 8), torch.randn(3))
"""
# Two products in one stored cell, beside a product stored alone and an output that leaves the kernel no grid: two
# regions over the sweep, one with two products.
_SUM = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, a, b, c, d, x):
        return a @ b + c @ d, a @ d, x * 2.0
m = M()
m(torch.randn(8, 8), torch.randn(8, 8), torch.randn(8, 8), torch.randn(8, 8), torch.randn(3))
"""
_FUSED = {"PLACE": "fuse"}
_ONE_ROW = _BF16.replace("4, 4, 16, 32", "4, 4, 1, 32").replace("torch.randn(4, 64, 32)", "torch.randn(4, 4, 32)")
_NAMES = ("q", "k", "v", "state")
_MMA = "mma_m16n8k16_bf16_f32"
CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")


def _kept(code: str, ctx=CTX):
    """The program, the pins that keep its step's values and cut nothing, and its one kernel, with the node id."""
    graph, keep, cut, node = _cut(code, ctx)
    return graph, keep, node, cut.nodes[node].op


def _cut(code: str, ctx=CTX, placed: dict[str, str] | None = None):
    """:func:`_kept`, with the graph the cut leaves in place of the kernel; ``placed`` pins its seams instead."""
    graph = graph_from_code(code)[0]
    (walk,) = [
        node for node in Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph, ctx=ctx).nodes.values() if isinstance(node.op, TileOp)
    ]
    kept = {seam.spelling: "keep" for seam in kernel_seams(walk.op) if "keep" in seam.values}
    keep = placed if placed is not None else {"PLACE": "fuse", **kept}
    with pinned_knobs({**keep, "FAST_MATH": "off"}):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph, ctx=ctx)
    (node,) = [node for node, n in cut.nodes.items() if isinstance(n.op, TileOp) and n.op.op is not None]
    return graph, keep, cut, node


def _swept_sites(piece: TileOp) -> list[int]:
    """The contraction sites of ``piece`` a tile over the sweep realizes: one sweep axis on each side, and a region
    of its own."""
    sched = piece.grid_sched
    return [
        site
        for site in piece.node_sites
        if (node := piece.sites[site].node).as_contraction() is not None and sched.swept(node) and _swept_root_refusal(piece, node) is None
    ]


def _row(keep: dict, piece: TileOp, tiles: dict[str, str], work: str) -> dict[str, str]:
    """The pins of the tiled products over the sweep, ``tiles`` by ``TILE`` key, every other product on no tile: the
    kept values, every state read straight from its buffer."""
    states = {key: "" for key in classic_state_keys(piece)}
    untiled = {classic_node_key(piece, "TILE", site): "" for site in piece.family_sites["TILE"]}
    return {**keep, **states, **untiled, "FAST_MATH": "off", "WORK": work, **tiles}


def _mma_tiles(keep: dict, node, piece: TileOp, ctx, work: str = "w1x2") -> dict[str, str]:
    """One mma tile of 16-bit operands at each site over the sweep the schedule offers one under ``work``, by ``TILE``
    key: the first the offer lists where every other product takes no tile."""
    keys = {classic_node_key(piece, "TILE", site) for site in _swept_sites(piece)}
    offers: dict[str, str] = {}
    for key in sorted(keys):
        with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": work, **dict.fromkeys(keys - {key}, "")}):
            leaves = (leaf.knobs for leaf in iter_leaves(classic_forks(piece, piece.knobs, ctx, node=node)))
            offers.update({key: next((str(row[key]) for row in leaves if str(row.get(key, "")).startswith(f"{_MMA}/")), "")})
    return {key: tile for key, tile in offers.items() if tile}


def test_a_product_over_the_sweep_offers_a_tile() -> None:
    """Every product rides the sweep, and a product with one sweep axis on each side is offered a tile there."""
    _, keep, node, piece = _kept(_LINEAR)
    assert not {axis.name for axis in piece.place.free} & {axis.name for spec in piece.output_specs for axis in spec.sweep}
    sites = _swept_sites(piece)
    assert sites
    keys = {classic_node_key(piece, "TILE", site) for site in sites}
    with pinned_knobs({**keep, "FAST_MATH": "off"}):
        leaves = iter_leaves(classic_forks(piece, piece.knobs, CTX, node=node))
        assert any(leaf.knobs.get(key) for leaf in leaves for key in keys)


def _state_site(piece: TileOp) -> int:
    """The site over the sweep of the query against the state."""
    (site,) = [
        site
        for site in _swept_sites(piece)
        if any((slab := edge.as_slab()) is not None and slab.load.input.startswith("s_") for edge in piece.sites[site].node.operands)
    ]
    return site


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a tile over the sweep is not offered; "
        "main offers it"
    ),
)
def test_a_coordinate_walked_by_its_digits_is_one_axis_of_the_tile() -> None:
    """Where the program reads the output's column in groups, the state's side may walk it as the loops of its digits.
    How many loops walk it is the normal form's to say. The tile takes the column as one axis, over the same extent as
    where one loop walks it, and the binder builds that tile."""
    tiled = {}
    for code in (_LINEAR, _GROUP):
        graph, keep, _, piece = _kept(code)
        site = _state_site(piece)
        node = piece.sites[site].node
        mn = piece.grid_sched.mn_of(node)
        with pinned_knobs(_row(keep, piece, {classic_node_key(piece, "TILE", site): "f2x2"}, "t16x8")):
            lowered = Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph, ctx=CTX)
        (kernel_op,) = [node.op for node in lowered.nodes.values() if isinstance(node.op, KernelOp)]
        units = {stmt.name for stmt in kernel_op.body.iter() if isinstance(stmt, Let)}
        assert {f"{axis.name}_u" for axis in mn} <= units
        tiled[code] = [axis.extent for axis in mn]
    assert tiled[_LINEAR] == tiled[_GROUP]


def test_a_tile_over_the_sweep_is_walked_inside_the_steps() -> None:
    """As the binder writes it, the tile's block axes are loops inside the loop of steps, and its units are read off
    the thread's position."""
    graph, keep, _, piece = _kept(_LINEAR)
    site = _swept_sites(piece)[0]
    with pinned_knobs(_row(keep, piece, {classic_node_key(piece, "TILE", site): "f2x2"}, "t16x8")):
        lowered = Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph, ctx=CTX)
    (kernel_op,) = [node.op for node in lowered.nodes.values() if isinstance(node.op, KernelOp)]
    mn = piece.grid_sched.mn_of(piece.sites[site].node)
    blocks = {f"{axis.name}_b" for axis in mn}
    loops = [stmt for stmt in kernel_op.body.iter() if isinstance(stmt, Loop)]
    rounds = [
        loop
        for loop in loops
        if loop.axis.name not in blocks and any(inner.axis.name in blocks for inner in loop.body.iter() if isinstance(inner, Loop))
    ]
    assert rounds, f"no loop of steps holds a loop over {sorted(blocks)}"
    units = {stmt.name for stmt in kernel_op.body.iter() if isinstance(stmt, Let)}
    assert {f"{axis.name}_u" for axis in mn} <= units


def _run(compiled, example, names: tuple[str, ...] = _NAMES) -> list[np.ndarray]:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    def fed(tensor: torch.Tensor) -> np.ndarray:
        return tensor.view(torch.int16).numpy().view(np.uint16) if tensor.dtype == torch.bfloat16 else tensor.numpy()

    result, _ = CudaBackend().run(compiled, input_data={name: fed(tensor) for name, tensor in zip(names, example, strict=True)})

    def read(value) -> np.ndarray:
        value = np.asarray(value)
        return torch.from_numpy(value.view(np.int16)).view(torch.bfloat16).double().numpy() if value.dtype == np.uint16 else value

    return [read(value) for value in result.outputs.values()]


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_scalar_tile_over_the_sweep_matches_the_exact_result_on_the_gpu() -> None:
    graph, keep, _, piece = _kept(_LINEAR, Context.probe())
    (module, example, _) = graph_from_code(_LINEAR)[2]
    with pinned_knobs(_row(keep, piece, {classic_node_key(piece, "TILE", _swept_sites(piece)[0]): "f2x2"}, "t16x8")):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example)).numpy()
    (got,) = _run(compiled, example)
    error = got.reshape(exact.shape) - exact
    assert float(np.sqrt(np.mean(error**2))) < 1e-4 * float(np.sqrt(np.mean(exact**2)))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a tile over the sweep is not offered; "
        "main offers it"
    ),
)
def test_a_tile_over_the_sweep_is_fed_by_a_ring_and_shares_out_the_block() -> None:
    """A tile over the sweep runs its K loop once a block of it and once a round, and a ring of two slots feeds it as
    it feeds the grid tile. TMA feeds it in one slot: a ring's last box copy would arrive on a barrier the next round
    initializes again. And never a buffer the kernel stores itself (the state): nothing fences its generic stores
    ahead of the box copy. Its cells are the block's threads, so a kernel with no ``WORK``, which shares out no
    sweep, takes none."""
    _, keep, node, piece = _kept(_BF16)
    stages = _offered_stages(keep, node, piece, CTX, _mma_tiles(keep, node, piece, CTX))
    assert any(value.startswith("d2/") for values in stages.values() for value in values), stages
    state_reads = {
        f"STAGE@{piece.sites[site].path}"
        for site in _swept_sites(piece)
        if {load.input for load in loaded_buffers(piece.sites[site].node)} & set(piece.own_buffers)
    }
    assert state_reads and all(not any("smem-tma" in value for value in stages.get(key, ())) for key in state_reads)
    assert any(value == "d1/smem-tma" for key, values in stages.items() if key not in state_reads for value in values)
    assert not any(value.startswith("d2/smem-tma") for values in stages.values() for value in values)
    key = classic_node_key(piece, "TILE", _swept_sites(piece)[0])
    with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": "", key: "f2x2"}):
        assert not any(leaf.knobs.get(key) for leaf in iter_leaves(classic_forks(piece, piece.knobs, CTX, node=node)))


def _offered_stages(keep: dict, node, piece: TileOp, ctx, tiles: dict[str, str], work: str = "w1x2") -> dict[str, set[str]]:
    """The stages the schedule offers each site over the sweep under ``tiles``, by ``STAGE`` key."""
    keys = {f"STAGE@{piece.sites[site].path}" for site in _swept_sites(piece)}
    offers: dict[str, set[str]] = {}
    with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": work, **tiles}):
        for count, leaf in enumerate(iter_leaves(classic_forks(piece, piece.knobs, ctx, node=node))):
            for key in keys & set(leaf.knobs):
                if leaf.knobs[key]:
                    offers.setdefault(key, set()).add(leaf.knobs[key])
            if count == 400:
                break
    return offers


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a tile over the sweep is not offered; "
        "main offers it"
    ),
)
def test_two_tiles_over_the_sweep_take_fragments_of_their_own() -> None:
    """Each tile's fragments and slabs take names of their own, so two tiles in one kernel never share one."""
    graph, keep, node, piece = _kept(_TWO)
    tiles = _mma_tiles(keep, node, piece, CTX)
    assert len(tiles) >= 2
    with pinned_knobs(_row(keep, piece, tiles, "w1x2")):
        lowered = Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph, ctx=CTX)
    (kernel_op,) = [node.op for node in lowered.nodes.values() if isinstance(node.op, KernelOp)]
    mmas = [stmt for stmt in kernel_op.body.iter() if isinstance(stmt, MmaSyncPtx)]
    assert len(mmas) >= 2
    assert len({mma.c_frag for mma in mmas}) == len(mmas)
    declared = [stmt.name for stmt in kernel_op.body.iter() if isinstance(stmt, Smem)]
    assert len(declared) == len(set(declared))


# The product that reads the state reads it straight from the buffer the kernel stores, as it reads an input: the
# schedule knows that buffer's layout. So the two-slot fill these three picked on it is no longer offered there, and
# no program here offers two staged products in one kernel. They need a program of their own.
_NO_FILL = pytest.mark.xfail(strict=True, reason="the state's product is read directly, so its two-slot fill is not offered")


@pytest.mark.known_gap(
    "one",
    "two-blocks",
    "two",
    "shared-operand",
    "heads",
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a tile over the sweep is not offered; "
        "main offers it"
    ),
)
@pytest.mark.known_gap(
    "heads-scalar",
    "column-by-digits",
    raises=LoweringError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so a product of each chunk stores one output. The binder has no form for a "
        "tile on more than one of them; main has one product there"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(
    ("code", "work", "kind", "stages"),
    [
        (_BF16, "w1x2", "mma", ()),
        (_BF16, "w2x1", "mma", ()),
        (_TWO, "w1x2", "mma", ()),
        (_SHARED, "w2x2", "mma", ()),
        (_HEADS, "w1x2", "mma", ()),
        (_HEADS, "t16x8", "scalar", ()),
        (_GROUP, "t16x8", "scalar", ()),
        pytest.param(_BF16, "w1x2", "mma", ("d2/smem-async", "d2/smem"), marks=_NO_FILL),
        pytest.param(_SHARED, "w2x2", "mma", ("d2/smem-async", "d2/smem"), marks=_NO_FILL),
        pytest.param(_BF16, "w1x2", "mma", ("d1/smem-tma", "d2/smem"), marks=_NO_FILL),
    ],
    ids=["one", "two-blocks", "two", "shared-operand", "heads", "heads-scalar", "column-by-digits", "ring", "rings-in-rounds", "tma"],
)
def test_a_tile_over_the_sweep_matches_eager_on_the_gpu(code: str, work: str, kind: str, stages: tuple[str, ...]) -> None:
    """The products over the sweep take a tile inside the steps, beside the state's products on the scalar tier: one
    product, one walked over two blocks, two products, two sharing an operand, two heads in a block whose sweep
    the threads share out, and a product whose column the program reads in groups, as two digit loops. And products
    fed by a ring of two slots, each site the first of ``stages`` it is offered: a cp.async ring beside the state's
    two-slot fill, the two in rounds back to back that refill their slots at once, and one slot of TMA."""
    ctx = Context.probe()
    graph, keep, node, piece = _kept(code, ctx)
    if kind == "mma":
        tiles = _mma_tiles(keep, node, piece, ctx, work)
    else:
        tiles = {classic_node_key(piece, "TILE", site): "f2x2" for site in _swept_sites(piece)}
    assert tiles
    if stages:
        offered = _offered_stages(keep, node, piece, ctx, tiles, work)
        picked = {key: next(stage for stage in stages if stage in values) for key, values in offered.items() if set(stages) & values}
        assert set(picked.values()) == set(stages), offered
        tiles = {**tiles, **picked}
    (module, example, _) = graph_from_code(code)[2]
    with pinned_knobs(_row(keep, piece, tiles, work)):
        (bound,) = [
            n.op
            for n in Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph, ctx=ctx).nodes.values()
            if isinstance(n.op, KernelOp)
        ]
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    # Each tile is built: an mma tile's fragments under its own names, a scalar tile's units read off the thread's
    # position (a unit coordinate that is always 0 folds away).
    if kind == "mma":
        frags = {str(stmt.c_frag).split("_c")[0] for stmt in bound.body.iter() if isinstance(stmt, MmaSyncPtx)}
        assert len(frags) == sum(key.startswith("TILE") for key in tiles), frags
    else:
        units = {stmt.name for stmt in bound.body.iter() if isinstance(stmt, Let)}
        mns = [piece.grid_sched.mn_of(piece.sites[site].node) for site in _swept_sites(piece)]
        assert all({f"{axis.name}_u" for axis in mn} & units for mn in mns)
    with torch.no_grad():
        outs = module.cuda()(*(tensor.cuda() for tensor in example))
    eager = [out.double().cpu() for out in (outs if isinstance(outs, tuple) else (outs,))]
    for have, want in zip(_run(compiled, example), eager, strict=True):
        torch.testing.assert_close(torch.from_numpy(have).double().reshape(want.shape), want, rtol=2e-2, atol=2e-2)


def test_a_state_in_shared_memory_copied_into_a_slab_is_refused_and_the_next_row_taken(monkeypatch) -> None:
    """A row holds the state in shared memory and stages a product that reads the state in a slab: the copy loads four
    cells at once, and the padded rows of the state do not align them. The lowering declines the row, and the pick goes
    on to one it can write. It was an error of the code generator, which ended the compile."""
    import emmy.compiler.pipeline.search.policy.greedy as policy  # noqa: PLC0415 — the picks are made through its module

    graph, keep, node, piece = _kept(_LINEAR)
    (site, *_) = (
        site for site in _swept_sites(piece) if {load.input for load in loaded_buffers(piece.sites[site].node)} & set(piece.own_buffers)
    )
    tile, stage = classic_node_key(piece, "TILE", site), f"STAGE@{piece.sites[site].path}"
    pins = {**keep, "FAST_MATH": "off", "WORK": "t64x8", tile: "f2x2", **dict.fromkeys(classic_state_keys(piece), "d1/smem")}
    picks: list[str] = []
    ranked = policy._stream_tiers

    def copied_first(fp, prior, blocked, db):
        rows = ((leaf, policy.leaf_knobs(leaf)) for leaf in iter_leaves(fp.options))
        found = next(((leaf, knobs) for leaf, knobs in rows if knobs.get(stage) == "d1/smem"), None) if not picks else None
        leaf, knobs, *told = (*found, 0.0, "model") if found else ranked(fp, prior, blocked, db)
        picks.append(str((knobs or {}).get(stage)))
        return leaf, knobs, *told

    monkeypatch.setattr(policy, "_stream_tiers", copied_first)
    with pinned_knobs(pins):
        compiled, kernels = compile_with_kernels(graph, ctx=CTX)
    assert len(kernels) == 1 and picks[0] == "d1/smem" and len(picks) > 1
    assert picks[-1] != "d1/smem"


def test_an_async_copy_past_the_edge_of_its_source_is_refused_where_it_is_narrower_than_16_bytes() -> None:
    """A copy that reads past the last row of its source writes zeros there, which only the 16-byte copy does."""

    def fill(columns: int):
        cta = CtaTile(linear_tid=Var("tid"), n_threads=8)
        inside = lambda row, col: BinaryExpression("<", row, Literal(4, "int"))  # noqa: E731
        return cp_async_fill(
            slab="s", shape=(8, columns), src="a", gmem_index=lambda r, c: (r, c), cta=cta, elem_bytes=2, name="a", valid=inside
        )

    assert fill(8)
    with pytest.raises(RuleSkipped, match="copies 8 bytes at once") as refused:
        fill(4)
    assert refused.value.reject


def test_a_load_is_the_part_of_the_loop_it_stands_in() -> None:
    """The tile's stores and the others of one loop are ordered by the buffers one part stores and the other loads.
    Here the other part loads ``b`` ahead of its own store of it, and the tile loads it after, in a statement that
    prints the same: the tile goes after the other part, which is right only when each load is its own part's."""
    (loop,) = parse_body(
        """for i in 0..4:
    for j in 0..2:
        x = load b[i]
        u[i, j] = x
    w = load c[i]
    b[i] = w
    for j in 0..2:
        x = load b[i]
        t[i, j] = x
"""
    )
    loads = [stmt for stmt in loop.body.iter() if isinstance(stmt, Load)]
    assert str(loads[0]) == str(loads[-1])
    tile = {(stmt.output, tuple(stmt.index)) for stmt in loop.body.iter() if isinstance(stmt, Write) and stmt.output == "t"}
    assert _ordered(loop, tile) is False


_NORM = """
import torch, torch.nn as nn
class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(128).half())
    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).half() * self.weight
m = Norm()
m(torch.randn(64, 128).half())
"""


def test_a_packed_reduce_launches_each_cell_once() -> None:
    """``WORK=t32x4`` packs four cells of a 32-wide cooperative reduce in one block: 128 threads. The threads that
    share out a sweep count the inventory the same way, so the block never counts its cells twice."""
    with pinned_knobs({"FAST_MATH": "off", "WORK": "t32x4", "REDUCE": "coop"}):
        lowered = Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph_from_code(_NORM)[0], ctx=CTX)
    (kernel_op,) = [node.op for node in lowered.nodes.values() if isinstance(node.op, KernelOp)]
    assert kernel_op.body[0].block_threads == 128


_SLOW = pytest.mark.sweep  # minutes each: the offer of a 16-bit product holds hundreds of register shapes


@pytest.mark.parametrize(
    ("code", "placed", "tiled"),
    [
        (_LINEAR, None, True),
        (_HEADS, None, True),
        # A chunk of one row: no product over the sweep has a side to tile.
        (_ONE_ROW, None, False),
        # A batch between the sides' loops, walked around the tile.
        (_BATCH, _FUSED, True),
        # One tile writes the cells of the two products' region: the other product takes none.
        (_SUM, _FUSED, True),
        pytest.param(_BF16, None, True, marks=_SLOW),
        pytest.param(_F16, None, True, marks=_SLOW),
        pytest.param(_FP8, None, True, marks=_SLOW),
        pytest.param(_TWO, None, True, marks=_SLOW),
        pytest.param(_SHARED, None, True, marks=_SLOW),
    ],
    ids=["f32", "heads", "one-row", "batch", "sum", "bf16", "f16", "fp8", "two", "shared-operand"],
)
def test_every_offered_tile_over_the_sweep_binds(code: str, placed: dict[str, str] | None, tiled: bool) -> None:
    """What a site offers, the binder builds: every offered row with a tile over the sweep binds, with no refusal and
    no name its kernel reads unbound."""
    _, keep, cut, node = _cut(code, placed=placed)
    assert _refused_rows(cut, node, keep) == ([], tiled)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("tile", ["f26x2", "f1x2"])
def test_a_loop_of_the_sweep_between_the_sides_stands_around_the_tile(tile: str) -> None:
    """The batch of a product stands between the loops of its two sides, in a kernel with no grid: the tile is laid
    where the outer side's loop stood, and the batch's loop around it."""
    ctx = Context.probe()
    graph, _, cut, node = _cut(_BATCH, ctx, placed=_FUSED)
    piece = cut.nodes[node].op
    (root,) = [piece.sites[site].node for site in piece.node_sites if piece.sites[site].node.as_contraction() is not None]
    assert _swept_root_refusal(piece, root) is None
    pins = {**_FUSED, "TILE": tile, "WORK": "t16x8"}
    with pinned_knobs(pins):
        (bound,) = [
            n.op
            for n in Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph, ctx=ctx).nodes.values()
            if isinstance(n.op, KernelOp)
        ]
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    units = {stmt.name for stmt in bound.body.iter() if isinstance(stmt, Let)}
    assert {f"{axis.name}_u" for axis in piece.grid_sched.mn_of(root)} & units
    (module, example, _) = graph_from_code(_BATCH)[2]
    with torch.no_grad():
        eager = [out.double() for out in module(*example)]
    for have, want in zip(_run(compiled, example, ("a", "b", "x")), eager, strict=True):
        torch.testing.assert_close(torch.from_numpy(have).double().reshape(want.shape), want, rtol=1e-4, atol=1e-4)


# A product that seeds a state, whose three steps run behind it in the same loops: the tile stores the first slot of
# the buffer the steps read and store.
_SEEDED = """for i in 0..16:
    for j in 0..32:
        for k in 0..32:
            p = load a[i, k]
            q = load b[k, j]
            r = p * q
            c <- add(c, r) over k
        s[0, i, j] = c
        for t in 0..3:
            u = load s[t, i, j]
            v = load x[t, i, j]
            w = u * v
            s[t + 1, i, j] = w
        d = load s[3, i, j]
        o[i, j] = d
for h in 0..3:
    e = load y[h]
    f = e * e
    z[h] = f
"""


def _seeded(ctx=CTX):
    """The program of :data:`_SEEDED`, its one kernel with its schedule open, and its node."""
    inputs = {"a": (16, 32), "b": (32, 32), "x": (3, 16, 32), "y": (3,)}
    graph = one_kernel(parse_body(_SEEDED), inputs, {"o": (16, 32), "s": (4, 16, 32), "z": (3,)})
    with pinned_knobs(_FUSED):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph, ctx=ctx)
    return graph, cut, *(node for node, n in cut.nodes.items() if isinstance(n.op, TileOp))


def test_every_offered_tile_that_seeds_a_state_binds() -> None:
    """The tile stores the seed ahead of every step, so the steps run behind it: they store other cells of its buffer."""
    _, cut, node = _seeded()
    assert _refused_rows(cut, node, _FUSED) == ([], True)


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_tile_that_seeds_a_state_matches_its_steps_on_the_gpu() -> None:
    graph, _, _ = _seeded(Context.probe())
    with pinned_knobs({**_FUSED, "FAST_MATH": "off", "TILE": "f2x2", "WORK": "t16x8"}):
        compiled, kernels = compile_with_kernels(graph)
    assert "f2x2" in {str(node.op.knobs.get("TILE")) for node in compiled.nodes.values()}
    a, b, x, y = example = (torch.randn(16, 32), torch.randn(32, 32), torch.randn(3, 16, 32), torch.randn(3))
    out, _, squares = _run(compiled, example, ("a", "b", "x", "y"))
    np.testing.assert_allclose(out, (a @ b * x.prod(0)).numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(squares, (y * y).numpy(), rtol=1e-6)


# Golden program 7's arm that leaves one kernel running both of its Gated DeltaNet recurrences: the cuts of what
# FlashInfer's kernel takes as inputs, and the values that read the recurrences kept.
_PROGRAM_7_ARM = dict(
    pin.split("=")
    for pin in (
        "PLACE@s_7f186568b49d=cut,PLACE@s_e1db3ee622b3=cut,PLACE@s_b228028b6ede=cut,PLACE@s_2de635798e88=cut,"
        "PLACE@s_92b115fb672a.1=cut,PLACE@s_70eaf026222d=cut,PLACE@s_16e2514968c5=cut,PLACE@s_53f5275d1ff7=cut,"
        "PLACE@s_dffde2a1b851=cut,PLACE@s_2992e273b359=cut,PLACE@s_4fdc97db0869=cut,PLACE@s_92b115fb672a.2=cut,"
        "PLACE@s_2cbcd47f4e1e=cut,PLACE@s_f6a4080eb9b4=cut,PLACE@store.1=cut,PLACE@s_9163bb792db3=keep,"
        "PLACE@s_6dea92b181e5=keep,PLACE@s_f834f62ac577=keep,PLACE@s_f73693a6d8b2=keep,PLACE@s_176f8ceda344=keep,"
        "PLACE@s_991851a5eeb1=keep,PLACE@s_4110eeae4d03=keep,PLACE@s_d09c752432bb=keep,PLACE@s_15c0a712305f=keep,"
        "PLACE@s_efec9009ad78=keep,PLACE@s_9cbd71e3e943=keep,PLACE@s_a7bc417f5c28=keep,PLACE@s_9f4795592e4e=keep,"
        "PLACE@s_ea295cbbc2d4=keep,PLACE@s_aa1bd1062f9d=keep,PLACE@s_353dd3045051=keep,PLACE@s_b568d1dd261a=keep"
    ).split(",")
)


@_SLOW
def test_every_offered_tile_over_the_sweep_of_program_7_binds() -> None:
    """The same of the recurrence kernel of golden program 7 (Qwen3.8's Gated DeltaNet layer)."""
    from emmy.compiler.pipeline.search.golden import GoldenFile  # noqa: PLC0415

    graph = GoldenFile.load("recipes/Qwen3.8-27B-NVFP4/golden/rtx5090_sm120.json").program(7)
    with pinned_knobs(_PROGRAM_7_ARM):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph, ctx=CTX)
    (node,) = [node for node, n in cut.nodes.items() if isinstance(n.op, TileOp) and n.op.op is not None and n.op.own_buffers]
    assert _refused_rows(cut, node, _PROGRAM_7_ARM) == ([], True)


def _refused_rows(cut, node, pins: dict) -> tuple[list[str], bool]:
    """The refusal of the first offered row of ``cut``'s kernel ``node`` with a tile over the sweep that the binder
    refuses, if there is one, and whether any row had one. A row stands for every row that agrees with it on what the
    binder's walk of the tiles reads: each tile's atom and units, the kernel's ``WORK`` and its operands' stages. The
    rest is register counts. One decline is no refusal here: a copy past the edge of its source that is narrower than
    16 bytes, which the lowering leaves to the pick's next row."""
    root = cut.nodes[node]
    piece = root.op
    sites = sorted(piece.swept_sites)
    stages = [classic_stage_key(piece, edge) for site in sites for edge in piece.incident_edges[site] if edge in piece.stage_edges]
    seen = set()
    with pinned_knobs(pins):
        for leaf in iter_leaves(classic_forks(piece, piece.knobs, CTX, node=node)):
            tiles = tile_shapes(leaf, sites)
            key = (tiles, str(leaf.knobs.get("WORK")), tuple(str(leaf.knobs.get(stage)) for stage in stages))
            if not any(tiles) or key in seen:
                continue
            seen.add(key)
            try:
                refusal = binder_refusal(leaf, root)
            except RuleSkipped as declined:
                if "bytes at once, and only a copy of 16 zeros" not in str(declined):
                    raise
                continue
            if refusal is not None:
                return [refusal], True
    return [], bool(seen)
