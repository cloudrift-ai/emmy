"""A contraction whose output rides a store's sweep takes a tile walked by a loop of the block: the grid tile, its
cells the block's threads, inside the rounds of a kernel that runs its recurrence itself."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.kernel.ir import MmaSyncPtx, Smem
from emmy.compiler.ir.schedule.classic.refusals import _swept_root_refusal
from emmy.compiler.ir.schedule.classic.schedule import classic_node_key, classic_state_keys
from emmy.compiler.ir.stmt import Let, Loop
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, TILE_PASSES, Pipeline
from emmy.compiler.pipeline.fork import iter_leaves
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, requires_cuda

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
_NAMES = ("q", "k", "v", "state")
_MMA = "mma_m16n8k16_bf16_f32"
CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")


def _kept(code: str, ctx=CTX):
    """The program, the pins that keep its step's values, and its one kernel after the cut, with the node id."""
    graph = graph_from_code(code)[0]
    (walk,) = [
        node for node in Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph, ctx=ctx).nodes.values() if isinstance(node.op, TileOp)
    ]
    keep = {seam.spelling: "keep" for seam in kernel_seams(walk.op) if "keep" in seam.values}
    with pinned_knobs({**keep, "FAST_MATH": "off"}):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph, ctx=ctx)
    ((node, piece),) = [(node, n.op) for node, n in cut.nodes.items() if isinstance(n.op, TileOp) and n.op.op is not None]
    return graph, keep, node, piece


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
    key: the first the offer lists."""
    keys = {classic_node_key(piece, "TILE", site) for site in _swept_sites(piece)}
    offers: dict[str, str] = {}
    with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": work}):
        for leaf in iter_leaves(classic_forks(piece, piece.knobs, ctx, node=node)):
            offers.update((key, leaf.knobs[key]) for key in keys - set(offers) if str(leaf.knobs.get(key, "")).startswith(f"{_MMA}/"))
            if set(offers) == keys:
                break
    return offers


def test_a_product_over_the_sweep_offers_a_tile() -> None:
    """Every product rides the sweep, and a product with one sweep axis on each side is offered a tile there."""
    _, keep, node, piece = _kept(_LINEAR)
    assert not {axis.name for axis in piece.place.free} & {axis.name for spec in piece.output_specs for axis in spec.sweep}
    sites = _swept_sites(piece)
    assert sites
    keys = {classic_node_key(piece, "TILE", site) for site in sites}
    with pinned_knobs({**keep, "FAST_MATH": "off"}):
        leaves = list(iter_leaves(classic_forks(piece, piece.knobs, CTX, node=node)))
    assert any(leaf.knobs.get(key) for leaf in leaves for key in keys)


def test_a_tile_over_the_sweep_is_walked_inside_the_rounds() -> None:
    """As the binder writes it, the tile's block axes are loops inside the loop of rounds, and its units are read off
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
    assert rounds, f"no loop of rounds holds a loop over {sorted(blocks)}"
    units = {stmt.name for stmt in kernel_op.body.iter() if isinstance(stmt, Let)}
    assert {f"{axis.name}_u" for axis in mn} <= units


def _run(compiled, example) -> list[np.ndarray]:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    def fed(tensor: torch.Tensor) -> np.ndarray:
        return tensor.view(torch.int16).numpy().view(np.uint16) if tensor.dtype == torch.bfloat16 else tensor.numpy()

    result, _ = CudaBackend().run(compiled, input_data={name: fed(tensor) for name, tensor in zip(_NAMES, example, strict=True)})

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


def test_a_tile_over_the_sweep_fills_one_slot_and_shares_out_the_block() -> None:
    """A tile over the sweep runs its K loop once a block of it and once a round, so its operands fill one slot inside
    each step, never through TMA; and its cells are the block's threads, so the direct inventory, which shares out no
    sweep, takes none."""
    _, keep, node, piece = _kept(_BF16)
    keys = {classic_node_key(piece, "TILE", site) for site in _swept_sites(piece)}
    tiled = 0
    with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": "w1x2"}):
        for leaf in iter_leaves(classic_forks(piece, piece.knobs, CTX, node=node)):
            if any(leaf.knobs.get(key) for key in keys):
                tiled += 1
                stages = [value for key, value in leaf.knobs.items() if key.startswith("STAGE@") and value]
                assert all(value.split("/")[0] == "d1" and "smem-tma" not in value for value in stages), stages
            if tiled == 200:
                break
    assert tiled
    key = next(iter(keys))
    with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": "", key: "f2x2"}):
        assert not any(leaf.knobs.get(key) for leaf in iter_leaves(classic_forks(piece, piece.knobs, CTX, node=node)))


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


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(
    ("code", "work", "kind"),
    [
        (_BF16, "w1x2", "mma"),
        (_BF16, "w2x1", "mma"),
        (_TWO, "w1x2", "mma"),
        (_SHARED, "w2x2", "mma"),
        (_HEADS, "w1x2", "mma"),
        (_HEADS, "t16x8", "scalar"),
    ],
    ids=["one", "two-blocks", "two", "shared-operand", "heads", "heads-scalar"],
)
def test_a_tile_over_the_sweep_matches_eager_on_the_gpu(code: str, work: str, kind: str) -> None:
    """The products over the sweep take a tile inside the rounds, beside the state's products on the scalar tier: one
    product, one walked over two blocks, two products, two sharing an operand, and two heads in a block whose sweep
    the threads share out."""
    ctx = Context.probe()
    graph, keep, node, piece = _kept(code, ctx)
    if kind == "mma":
        tiles = _mma_tiles(keep, node, piece, ctx, work)
    else:
        tiles = {classic_node_key(piece, "TILE", site): "f2x2" for site in _swept_sites(piece)}
    assert tiles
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
        assert len(frags) == len(tiles), frags
    else:
        units = {stmt.name for stmt in bound.body.iter() if isinstance(stmt, Let)}
        mns = [piece.grid_sched.mn_of(piece.sites[site].node) for site in _swept_sites(piece)]
        assert all({f"{axis.name}_u" for axis in mn} & units for mn in mns)
    with torch.no_grad():
        eager = [out.double().cpu() for out in module.cuda()(*(tensor.cuda() for tensor in example))]
    for have, want in zip(_run(compiled, example), eager, strict=True):
        torch.testing.assert_close(torch.from_numpy(have).reshape(want.shape), want, rtol=2e-2, atol=2e-2)
