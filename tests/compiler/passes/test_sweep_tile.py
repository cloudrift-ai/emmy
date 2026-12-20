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


def _mma_tiles(keep: dict, node, piece: TileOp, ctx) -> dict[str, str]:
    """One mma tile of 16-bit operands at each site over the sweep the schedule offers one, by ``TILE`` key: the
    first the offer lists."""
    keys = {classic_node_key(piece, "TILE", site) for site in _swept_sites(piece)}
    offers: dict[str, str] = {}
    with pinned_knobs({**keep, "FAST_MATH": "off", "WORK": "w1x2"}):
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


def test_two_tiles_over_the_sweep_stage_through_slabs_of_their_own() -> None:
    """Each tile's slabs, descriptors and barriers take names of their own, so two tiles in one kernel never share a
    buffer."""
    graph, keep, node, piece = _kept(_TWO)
    tiles = _mma_tiles(keep, node, piece, CTX)
    assert len(tiles) >= 2
    with pinned_knobs(_row(keep, piece, tiles, "w1x2")):
        lowered = Pipeline.build([*TILE_PASSES, "lowering/materialize"]).run(graph, ctx=CTX)
    (kernel_op,) = [node.op for node in lowered.nodes.values() if isinstance(node.op, KernelOp)]
    declared = [stmt.name for stmt in kernel_op.body.iter() if isinstance(stmt, Smem)]
    assert len([stmt for stmt in kernel_op.body.iter() if isinstance(stmt, MmaSyncPtx)]) >= 2
    assert len(declared) == len(set(declared))


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("code", [_BF16, _TWO], ids=["one", "two"])
def test_a_tensor_core_tile_over_the_sweep_matches_eager_on_the_gpu(code: str) -> None:
    """The scores take an mma tile inside the rounds, beside the state's products on the scalar tier; with two
    products of the kind, each takes its own."""
    ctx = Context.probe()
    graph, keep, node, piece = _kept(code, ctx)
    tiles = _mma_tiles(keep, node, piece, ctx)
    assert tiles
    (module, example, _) = graph_from_code(code)[2]
    with pinned_knobs(_row(keep, piece, tiles, "w1x2")):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    with torch.no_grad():
        eager = [out.double().cpu() for out in module.cuda()(*(tensor.cuda() for tensor in example))]
    for have, want in zip(_run(compiled, example), eager, strict=True):
        torch.testing.assert_close(torch.from_numpy(have).reshape(want.shape), want, rtol=2e-2, atol=2e-2)
