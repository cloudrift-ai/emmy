"""An unrolled recurrence fuses with its producers and its readers into one kernel, rolled or written out.

A chunked delta rule traces as a Python loop. Fusion writes the chain of its states out where the kernel ends written
out, and else reads the chain: one step between two of the states, the steps one body at a stride, which it replaces
with a recurrence. Either is a right body, so a traced chain is held to one kernel and to its values. A recurrence is
a value like any other, so the kernel that holds it merges with what it reads and what reads it.
The lift holds that kernel whole, each recurrence a loop of its term; cut out, a recurrence is the kernel of its
own steps. The numerics are checked against eager PyTorch. Steps that are not one body at a stride stay available
for ordinary fusion. A chain of one function taken again and again may be written out or rolled: either is a right
body, and it is held to its values alone.
"""

from __future__ import annotations

import random
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.kernel import KernelOp, Smem, Sync
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions, own_steps, stored_in_place
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Body, Call, Load, Loop, Write, normalize_body, parse_body, written_out
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, TILE_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._row import one_step
from emmy.compiler.pipeline.passes.tile._split import state_ports
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, kernel_seams, output_map, realize, region_seams
from emmy.compiler.tensor import Tensor
from tests.compiler.helpers import (
    compile_with_kernels,
    host_kernel,
    key,
    launched,
    launched_walk,
    requires_cuda,
    same_computation,
    state_pins,
    statements,
    text,
    uncut,
)
from tests.compiler.ir.loop.gated_delta_rule import by_hand

_CUT = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut")

_DELTA = """
import torch, torch.nn as nn
class Delta(nn.Module):
    # the inter-chunk half of a gated delta rule: S carried across chunks of C tokens
    def forward(self, q, k, v, g):
        B, T, D = q.shape
        C = {chunk}
        S = torch.zeros(B, D, D, dtype=q.dtype)
        outs = []
        for c in range(T // C):
            qc, kc, vc = q[:, c*C:(c+1)*C], k[:, c*C:(c+1)*C], v[:, c*C:(c+1)*C]
            gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]
            outs.append(qc @ S)
            S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc
        return {ret}
m = Delta()
m(torch.randn({b}, {t}, {d}), torch.randn({b}, {t}, {d}), torch.randn({b}, {t}, {d}), torch.randn({b}, {t}))
"""


def _delta(b: int = 2, t: int = 16, d: int = 8, chunk: int = 4, cat: bool = False) -> str:
    """The delta rule returning every chunk's output as its own tensor, or (``cat``) joined into one."""
    return _DELTA.format(b=b, t=t, d=d, chunk=chunk, ret="torch.cat(outs, 1)" if cat else "tuple(outs)")


def _recurrences(body) -> list:
    """The recurrences ``body`` holds, read with every other subroutine written out."""
    return [target for target in definitions(written_out(body)) if target.seed is not None]


def _steps_and_cells(state) -> tuple[int, list[int]]:
    """How many steps ``state`` takes, and the extents of its cells. The cells stand in the order of their content,
    which no test reads."""
    steps, *cells = (axis.extent.as_static() for axis in state.axes)
    return steps, sorted(cells)


def _carriers(graph) -> list[LoopOp]:
    return [node.op for node in graph.nodes.values() if isinstance(node.op, LoopOp) and _recurrences(node.op.body)]


def _kernels(graph) -> list[LoopOp]:
    return [node.op for node in graph.nodes.values() if isinstance(node.op, LoopOp)]


def _lifted(graph):
    """``graph`` through fusion and the lift, which holds every kernel fusion makes, its recurrences included."""
    return Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph)


def _one_kernel(graph) -> TileOp:
    """The one Tile kernel of a lifted ``graph``, which runs its recurrences in one launch."""
    (kernel,) = (node.op for node in graph.nodes.values() if isinstance(node.op, TileOp))
    assert kernel.own_buffers, "a recurrence's steps are a loop of the term, its state a buffer of the kernel's own"
    return kernel


def _apart(code: str, at: int) -> dict[str, str]:
    """The pin that cuts the ``at``-th output of the program ``code`` off the one kernel it lowers to: its output region's
    seam."""
    graph = graph_from_code(code)[0]
    lifted = _lifted(graph)
    (whole,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    return {seam.spelling: "cut" for seam in region_seams(whole.op.with_io(lifted, whole)) if graph.outputs[at] in seam.outputs}


@pytest.mark.parametrize(
    ("expression", "want"),
    [
        ("0.5*x*(1+torch.tanh(0.797*(x+0.044*x*x*x)))", lambda x: 0.5 * x * (1 + np.tanh(0.797 * (x + 0.044 * x * x * x)))),
        ("torch.tanh(torch.tanh(torch.tanh(torch.tanh(x))))", lambda x: np.tanh(np.tanh(np.tanh(np.tanh(x))))),
    ],
)
def test_a_chain_of_one_function_fuses_into_one_kernel_and_keeps_its_values(expression: str, want) -> None:
    """No body is owed for the chain: written out or one recurrence, the kernel is held to what it computes."""
    from emmy.compiler.backend.numpy import NumpyBackend

    graph, _, _ = graph_from_code(f"x=torch.randn(8);{expression}")
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    kernels = [node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp)]
    assert len(kernels) == 1

    x = np.linspace(-2, 2, 8, dtype=np.float32)
    backend = NumpyBackend()
    got = next(iter(backend.run(backend.compile(fused), input_data={"x": x})[0].outputs.values()))
    np.testing.assert_allclose(got, want(x), rtol=1e-6, atol=1e-6)


def _only_kernel(graph) -> TileOp:
    """The one Tile kernel of a lifted ``graph``, its chain of states rolled or written out."""
    (kernel,) = (node.op for node in graph.nodes.values() if isinstance(node.op, TileOp))
    return kernel


def test_an_unrolled_delta_rule_fuses_into_one_kernel() -> None:
    graph, _, _ = graph_from_code(_delta())
    graph = Pipeline.build(LOOP_PASSES).run(graph)

    # The states and the chunks' outputs that read them are one kernel: a stored edge is no boundary.
    (kernel,) = _kernels(graph)
    assert len(kernel.outputs) == 4 and set(kernel.inputs) == {"q", "k", "v", "g"}


def test_a_step_with_a_float_offset_fuses_and_matches_eager() -> None:
    """A step's float offset (an epsilon) stays the number it is instead of truncating to an integer."""
    code = _delta().replace("S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc", "S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc + 1e-3")
    graph, _, (module, _, _) = graph_from_code(code)
    graph = _lifted(graph)
    _only_kernel(graph)
    arrays = _run(graph)
    reference = torch.cat(module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))), 1).numpy()
    np.testing.assert_allclose(np.concatenate([arrays[name] for name in graph.outputs], axis=1), reference, rtol=1e-4, atol=1e-5)


def _run(graph, given: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Every buffer of ``graph``, its Tile kernels run as Loop IR, from ``given`` inputs or random ones."""
    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = dict(given or {})
    for node in graph.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp) and node.outputs[0].name not in arrays:
            tensor = node.outputs[0]
            shape = tuple(dim.as_static() for dim in tensor.shape)
            fill = rng.standard_normal(shape) * 0.5 if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[tensor.name] = fill.astype(tensor.dtype.np)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, TileOp):
            # The serial axis is the outermost loop of the closed program, so a read one launch
            # back sees every cell the previous step stored.
            loop = host_kernel(node)
            shapes = {
                name: tuple(dim.as_static() for dim in tensor.shape) for name, tensor in zip(node.buffer_names(), node.outputs, strict=True)
            }
            result = execute_loop_op_cpp(loop, arrays, shapes)
            arrays.update(zip(loop.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    return arrays


@pytest.mark.parametrize(("b", "t", "d", "chunk"), [(1, 6, 4, 2), (2, 16, 8, 4)])
def test_the_kernel_of_an_unrolled_delta_rule_matches_eager(b: int, t: int, d: int, chunk: int) -> None:
    graph, _, (module, _, _) = graph_from_code(_delta(b, t, d, chunk))
    graph = _lifted(graph)
    _only_kernel(graph)

    arrays = _run(graph)

    reference = torch.cat(module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))), 1).numpy()
    chunks = np.concatenate([arrays[name] for name in graph.outputs], axis=1)
    np.testing.assert_allclose(chunks, reference, rtol=1e-4, atol=1e-5)


#: The delta rule beside an output that reads none of its state: fusion makes them one kernel.
_BESIDE = _DELTA.format(b=2, t=16, d=8, chunk=4, ret="torch.cat(outs, 1), S, v * 2")


def _inputs(graph) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        tensor.name: (rng.standard_normal(tuple(dim.as_static() for dim in tensor.shape)) * 0.3).astype(np.float32)
        for tensor in map(graph.buffer, graph.inputs)
    }


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
def test_a_kernel_that_holds_a_recurrence_parts_its_outputs_where_they_share_no_step() -> None:
    """An output region counts a recurrence as computed in common, through any reduction: the chunks' outputs read the
    state through a product and the last state is its last step, so the two are one region, and the doubled values,
    which read none of it, are another. Cut there, one piece runs the steps and the other runs none, and both compute
    what the program does, as the kernel itself does: the seed and the last state are stored over the same cells, one
    ahead of the steps and one behind them. With the recurrence cut as well, each output is a region of its own."""
    graph, _, (module, _, _) = graph_from_code(_BESIDE)
    lifted = _lifted(graph)
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    seams = cuttable_seams(node.op)
    regions = [seam for seam in seams if seam.outputs]
    assert sorted(len(seam.outputs) for seam in regions) == [1, 2]
    (state,) = (seam.target for seam in seams if seam.target is not None and seam.target.seed is not None)
    assert len(region_seams(node.op, (state,))) == 3

    cut = realize(node, regions[:1])
    pieces = [piece.op for piece in cut.nodes.values() if isinstance(piece.op, TileOp)]
    assert sorted(bool(piece.own_buffers) for piece in pieces) == [False, True], "the steps run in one piece alone"
    given = _inputs(lifted)
    reference = module(*(torch.from_numpy(given[name]) for name in ("q", "k", "v", "g")))
    renamed = output_map(node)
    for arrays, names in ((_run(lifted, given), lifted.outputs), (_run(cut, given), [renamed[name] for name in lifted.outputs])):
        for name, want in zip(names, reference, strict=True):
            np.testing.assert_allclose(arrays[name].reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-5)


def _steps(code: str, pins: dict, ctx: Context | None = None) -> tuple[Graph, str, KernelOp]:
    """``code`` compiled for the card under ``pins``, every placement fork beyond them keeping what its kernel holds
    (the live card's context unless ``ctx`` names one): the program, and the node id and Kernel IR of the one kernel
    that runs the steps itself, which keeps buffers of its own wherever its schedule says."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, _ = graph_from_code(code)
    with pinned_knobs({"FAST_MATH": False, **pins}):
        compiled, kernels = compile_with_kernels(graph, ctx=ctx, decide=uncut())
    ((node_id, kernel),) = (
        (node_id, kernels[node_id])
        for node_id, node in compiled.nodes.items()
        if isinstance(node.op, CudaOp) and not node.op.serial and _scheduled(node.op).own_buffers
    )
    return compiled, node_id, kernel


def _scheduled(op) -> TileOp:
    """The scheduled kernel ``op`` is lowered from."""
    return next(source for source in op.source_chain() if isinstance(source, TileOp))


def _steps_on_the_gpu(code: str, pins: dict, inputs: tuple[str, ...] = ("q", "k", "v", "g")) -> tuple[CudaOp, KernelOp]:
    """:func:`_steps` on the live card, and the outputs match eager. Returns that kernel's CUDA op and its Kernel IR."""
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(code)
    arrays = _inputs(graph)
    compiled, node_id, kernel = _steps(code, pins)
    result, _ = run_program(compiled, arrays)
    reference = module(*(torch.from_numpy(arrays[name]) for name in inputs))
    for got, want in zip(result.outputs.values(), reference if isinstance(reference, tuple) else (reference,), strict=True):
        np.testing.assert_allclose(np.asarray(got).reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-4)
    return compiled.nodes[node_id].op, kernel


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
def test_where_nothing_is_measured_the_pick_cuts_the_steps_of_a_kernel_with_a_grid() -> None:
    """A kernel with a grid keeps its recurrences at the lift, and its placement fork offers keeping them whole. The
    pick takes that arm on evidence or a pin alone (``greedy.recurrence_unmeasured``): where none of its arms is
    measured, it cuts every recurrence out, as it does for a kernel with no grid."""
    from types import SimpleNamespace  # noqa: PLC0415

    from emmy.compiler.pipeline.search.policy.greedy import recurrence_unmeasured  # noqa: PLC0415

    lifted = _lifted(graph_from_code(_BESIDE)[0])
    (whole,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    assert whole.op.own_buffers and any(axis.extent != 1 for axis in whole.op.place.free), "the lift keeps it, gridded"
    whole.op = whole.op.with_io(lifted, whole)
    options = _CUT._placement_forks(whole, whole.op)
    assert {"PLACE": "fuse"} in [option.knobs for option in options]
    _, pins = launched(lifted)
    fork = SimpleNamespace(root_op=whole.op, options=options, match=SimpleNamespace(root=whole))
    assert recurrence_unmeasured(fork).knobs == pins
    assert recurrence_unmeasured(SimpleNamespace(**{**vars(fork), "options": options[1:2]})) is None, "a fork the pins decided is no ballot"


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
def test_a_retired_cut_of_the_steps_is_not_built_again_by_the_policy() -> None:
    """The policy builds its cut of the steps off the ballot (``greedy.recurrence_unmeasured``). Once a retry retires
    that decision at the kernel's fork, the fork decides again over the rest: the decision is not built again."""
    from emmy.compiler.pipeline.pipeline import Run, _choice_knobs  # noqa: PLC0415
    from emmy.compiler.pipeline.search.policy.greedy import greedy_decide, tile_identity  # noqa: PLC0415

    graph = graph_from_code(_BESIDE)[0]
    _, pins = launched(_lifted(graph_from_code(_BESIDE)[0]))
    taken: list[dict] = []

    def watching(decide):
        def at(fork):
            chosen = decide(fork)
            if fork.root_op is not None and fork.root_op.own_buffers:
                taken.append((fork.node_id, dict(chosen.knobs), tile_identity(_choice_knobs(chosen, chosen, fork.root_op))))
            return chosen

        return at

    pipeline = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"])
    Run(pipeline=pipeline, ctx=Context.from_target((12, 0))).resolve(
        graph.copy(), watching(greedy_decide(prior=None, placement_prior=None))
    )
    ((node_id, knobs, identity),) = taken[:1]
    assert knobs == pins, "unretired, the policy cuts the steps apart"
    taken.clear()
    retired = greedy_decide({node_id: {identity}}, prior=None, placement_prior=None)
    Run(pipeline=pipeline, ctx=Context.from_target((12, 0))).resolve(graph.copy(), watching(retired))
    assert taken and taken[0][1] != pins


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_region_that_runs_the_steps_matches_eager_on_the_gpu() -> None:
    # No tile over the sweep: the binder refuses some of those rows here, and a compile then picks another.
    _steps_on_the_gpu(_BESIDE, {**_apart(_BESIDE, 2), "TILE": ""})


#: The delta rule beside the largest value of each block of four of a chunk's outputs, the heads and their values one
#: coordinate as a quantized output reads them, and beside the queries summed over the heads.
_GROUPED = _DELTA.format(b=2, t=16, d=8, chunk=4, ret="torch.cat(outs, 1).transpose(0, 1).reshape(16, 4, 4).abs().amax(-1), S, q.sum(0)")


def _heads_apart() -> dict[str, str]:
    """The sum over the heads cut off as a region of its own: the kernel that runs the steps then has the heads as its
    grid."""
    return _apart(_GROUPED, 2)


def _matches_eager(graph, module, arrays) -> None:
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g")))
    for name, want in zip(graph.outputs, reference, strict=True):
        np.testing.assert_allclose(arrays[name].reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
def test_a_nest_that_reads_the_heads_in_groups_shares_their_batch() -> None:
    """The blocks' loop runs over a coordinate that spells a head and a block of its values in one, and reads the
    state at that coordinate over the blocks a head holds. It is a loop over the heads around a loop over a head's
    blocks, so the heads are a batch every nest shares. The sum over the heads shares none: cut off as a region of
    its own (its output region's seam), it leaves the kernel that runs the steps the heads as its grid."""
    from emmy.compiler.pipeline.pipeline import Run  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_GROUPED)
    whole = _one_kernel(_lifted(graph_from_code(_GROUPED)[0]))
    assert not whole.place.free, "the sum over the heads leaves the whole kernel no grid"
    with pinned_knobs(_heads_apart()):
        run = Run(pipeline=Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]), ctx=Context.from_target((12, 0)))
        cut, _ = run.resolve(graph, uncut())
    kernels = [node.op for node in cut.nodes.values() if isinstance(node.op, TileOp)]
    (steps,) = (kernel for kernel in kernels if kernel.own_buffers)
    assert len(kernels) == 2, "the steps run in the kernel of the outputs that read them"
    assert [axis.extent.as_static() for axis in steps.place.free] == [2], "the heads"
    _matches_eager(cut, module, _run(cut, _inputs(cut)))


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_nest_that_reads_the_heads_in_groups_matches_eager_on_the_gpu() -> None:
    _steps_on_the_gpu(_GROUPED, _heads_apart())


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("width", [32, 128])
def test_a_sweep_width_gives_each_head_a_block_of_its_own_on_the_gpu(width: int) -> None:
    """Under a sweep width (``WORK=t<n>``) each cell of a kernel that runs its steps itself is a block of ``n``
    threads, which share the loops of each round and meet at its end: one block a head."""
    steps, _ = _steps_on_the_gpu(_GROUPED, {**_heads_apart(), "WORK": f"t{width}"})
    assert (steps.grid[0], steps.block[0]) == ((2,), (width,)), "two heads, a block each"


@pytest.mark.parametrize("seed", ["torch.ones(B, D, D, dtype=q.dtype)", "torch.full((B, D, D), 0.5, dtype=q.dtype)"])
def test_a_recurrence_that_starts_from_a_fill_starts_from_that_fill(seed: str) -> None:
    """The state starts from a filled tensor, which the body states as a literal and no kernel reads as an input.
    It is no layout of zeros: the kernel starts from the fill, not from zero."""
    graph, _, (module, _, _) = graph_from_code(_delta(1, 6, 4, 2).replace("torch.zeros(B, D, D, dtype=q.dtype)", seed))
    graph = _lifted(graph)
    _only_kernel(graph)

    arrays = _run(graph)

    reference = torch.cat(module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))), 1).numpy()
    chunks = np.concatenate([arrays[name] for name in graph.outputs], axis=1)
    np.testing.assert_allclose(chunks, reference, rtol=1e-4, atol=1e-5)


_HALF = _delta().replace("torch.randn(2, 16, 8)", "torch.randn(2, 16, 8).half()").replace("torch.randn(2, 16)", "torch.randn(2, 16).half()")

_COUNT = """
import torch, torch.nn as nn
class Count(nn.Module):
    # how many values of each column were positive so far, a chunk of four rows a step
    def forward(self, x):
        count = torch.zeros(x.shape[0], x.shape[2], dtype=torch.int64)
        outs = []
        for c in range(4):
            count = count + (x[:, c*4:(c+1)*4] > 0).sum(1)
            outs.append(count)
        return tuple(outs)
m = Count()
m(torch.randn(2, 16, 8))
"""


def test_a_half_precision_state_matches_eager() -> None:
    """The delta rule over half-precision tensors is the kernel it is over f32 ones."""
    graph, _, (module, _, _) = graph_from_code(_HALF)
    lifted = _lifted(graph)
    # Where the kernel keeps the state in a buffer of its own, it keeps it at the state's own type.
    _only_kernel(lifted)
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    assert {str(tensor.dtype) for tensor in node.outputs if tensor.name not in lifted.outputs} <= {"f16"}
    arrays = _run(lifted)
    assert arrays["q"].dtype == np.float16
    reference = torch.cat(module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))), 1).numpy()
    chunks = np.concatenate([arrays[name] for name in graph.outputs], axis=1)
    np.testing.assert_allclose(chunks.astype(np.float32), reference.astype(np.float32), rtol=2e-2, atol=2e-2)


def test_an_integer_count_matches_eager() -> None:
    """A count a chunk adds to, every chunk's count an output of the one kernel."""
    graph, _, (module, _, _) = graph_from_code(_COUNT)
    lifted = _lifted(graph)
    _only_kernel(lifted)
    # Every count is stored as the integer it is.
    assert all(str(tensor.dtype) == "i64" for node in lifted.nodes.values() if isinstance(node.op, TileOp) for tensor in node.outputs)
    arrays = _run(lifted)
    reference = module(torch.from_numpy(arrays["x"]))
    for name, want in zip(graph.outputs, reference, strict=True):
        np.testing.assert_array_equal(arrays[name].reshape(want.shape), want.numpy())


_INT_CUMSUM = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, x):
        return torch.cumsum(x.to(torch.int64), 1)
m = M()
m(torch.randn(2, 16, 8))
"""

_SHIFTED_COUNT = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, m):
        return torch.cumsum(m, dim=-1) - 1
m = M()
m(torch.ones(2, 16, dtype=torch.int64))
"""

_BIG_COUNT = _COUNT.replace(
    "torch.zeros(x.shape[0], x.shape[2], dtype=torch.int64)", "torch.full((x.shape[0], x.shape[2]), 16777217, dtype=torch.int64)"
)


def test_an_integer_running_sum_is_a_scan() -> None:
    """A running sum of integers starts from a zero bound at its type, which is no number written in place: it is
    still a sum the lift reads as an ordered reduction, with no buffer of the kernel's own."""
    graph, _, _ = graph_from_code(_INT_CUMSUM)
    (kernel,) = (node.op for node in _lifted(graph).nodes.values() if isinstance(node.op, TileOp))
    assert kernel.own_buffers == ()


_BOUNDED_STEPS = """
import torch, torch.nn as nn
class M(nn.Module):
    # each bucket's count, their running sum, and for each bound how many running sums are under it
    def forward(self, x):
        c = (x.unsqueeze(0) == torch.arange(4).unsqueeze(1)).long().sum(dim=1)
        s = c.cumsum(0)
        return (s.unsqueeze(0) <= torch.arange(8).unsqueeze(1)).long().sum(dim=1)
m = M()
m(torch.tensor([0, 1, 1, 3, 3, 3, 0, 2]))
"""


_SUM_OF_SUMS = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, x):
        return x.cumsum(0).sum()
m = M()
m(torch.tensor([0, 1, 1, 3, 3, 3, 0, 2]))
"""


_STEPS_AND_SUM_IN_ONE_LOOP = pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710): the storing form keeps a recurrence's per-step store and the sum over its steps in one "
        "loop, and the lift refuses a per-step store that observes more than the carried state"
    ),
)


@pytest.mark.parametrize(
    "code",
    [_BOUNDED_STEPS, pytest.param(_SUM_OF_SUMS, marks=_STEPS_AND_SUM_IN_ONE_LOOP)],
    ids=["bounded-count", "sum-of-sums"],
)
def test_a_running_sum_the_step_computes_from_stays_a_recurrence(code: str) -> None:
    """A step that compares the running sum with a bound and counts the result, or adds the running sum itself to
    another sum, reads the running state for more than a store: no scan's observer has a place for that, so the sum
    stays a recurrence, and the kernel lifts and computes what the program does."""
    graph, _, (module, _, _) = graph_from_code(code)
    lifted = _lifted(graph)
    x = np.array([0, 1, 1, 3, 3, 3, 0, 2], dtype=np.int64)
    arrays = _run(lifted, {"x": x})
    (name,) = graph.outputs
    want = module(torch.from_numpy(x)).numpy()
    np.testing.assert_array_equal(arrays[name].reshape(want.shape), want)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, scan-no-port): a running sum with a number taken off is lifted with no buffer of its "
        "own (own_ports), so it cannot be launched once a step; main launches it so"
    ),
)
def test_a_port_holds_a_slot_for_every_step_of_a_symbolic_count() -> None:
    """Launched once a step, a recurrence over ``seq_len`` steps stores step ``t`` in slot ``t + 1`` of its port: the
    port has ``1 + seq_len`` slots, the slot of the seed among them. In one launch it needs two."""
    from emmy.compiler.pipeline.passes.tile._fromloop import in_fewest_slots, own_ports, ported  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import launched as launched_once  # noqa: PLC0415

    graph, _, _ = graph_from_code(_SHIFTED_COUNT, dynamic_shapes={"m": {1: torch.export.Dim("seq_len", min=2, max=4096)}})
    lifted = _lifted(graph)
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    (port,) = own_ports(node.op, node.id).values()
    once = launched_once(node.op, node.id)
    assert once is not None and str(once.outputs[port].shape[0]) == "1 + seq_len"
    held, in_place = in_fewest_slots(ported(node.op, own_ports(node.op, node.id)))
    assert held.outputs[port].shape[0] == 2 and not in_place


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
def test_an_integer_state_is_kept_at_its_own_type() -> None:
    """A count that starts from a number is no running sum: it is a recurrence with an integer state. The roll takes
    it as it takes any chain. The kernel keeps the state in a buffer of its own at the state's type, and its step
    reads that buffer as an integer: past 2^24 a float would hold another integer. Cut out, the recurrence's kernel
    can be launched once a step, and each launch reads the state's port at the state's type too."""
    graph, _, _ = graph_from_code(_BIG_COUNT)
    (rolled,) = _kernels(Pipeline.build(LOOP_PASSES).run(graph))
    (state,) = _recurrences(rolled.body)
    assert _steps_and_cells(state) == (4, [2, 8])

    graph, _, _ = graph_from_code(_BIG_COUNT)
    lifted = _lifted(graph)
    kernel = _one_kernel(lifted)
    (node,) = (node for node in lifted.nodes.values() if node.op is kernel)
    assert [str(tensor.dtype) for tensor in node.outputs if tensor.name not in lifted.outputs] == ["i64"]
    from emmy.compiler.ir.tile.ir import loaded_buffers  # noqa: PLC0415

    assert {str(load.dtype) for load in loaded_buffers(kernel.op) if load.input in kernel.own_buffers} == {"i64"}
    from emmy.compiler.pipeline.passes.tile._fromloop import own_ports  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import launched as launched_once  # noqa: PLC0415

    walk, _ = launched_walk(lifted)
    ports = set(own_ports(walk.op, walk.id).values())
    once = launched_once(walk.op, walk.id)
    assert ports and {str(load.dtype) for load in loaded_buffers(once.op) if load.input in ports} == {"i64"}
    # The launch picks the port or the seed: the seed is read at the state's type, or the pick would be a float.
    seeds = [stmt for stmt in once.stored_body.iter() if any(name.endswith("__seed") for name in stmt.defines())]
    assert seeds and {str(stmt.dtype) for stmt in seeds} == {"i64"}


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_an_integer_state_past_what_a_float_holds_is_exact_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    graph, _, (module, example, _) = graph_from_code(_BIG_COUNT)
    compiled, _ = compile_with_kernels(graph)
    result, _ = CudaBackend().run(compiled, input_data={"x": example[0].numpy()})
    for got, want in zip(result.outputs.values(), module(*example), strict=True):
        np.testing.assert_array_equal(np.asarray(got).reshape(want.shape), want.numpy())


_SINKHORN = """
import torch, torch.nn as nn
class Sinkhorn(nn.Module):
    # alternating row and column normalization, from a softmax rather than a zero state
    def forward(self, scores):
        x = torch.softmax(scores, dim=-1)
        for _ in range({iters}):
            x = x / x.sum(-1, keepdim=True)
            x = x / x.sum(-2, keepdim=True)
        return x
m = Sinkhorn()
m(torch.randn({n}, {r}, {c}))
"""

_PREFIX = """
import torch, torch.nn as nn
class Prefix(nn.Module):
    # row k of the output is the sum of the first k + 1 rows of the input plus the row before it: an
    # in-place chain that reads its state a row back, and whose masks and reduction extents grow by
    # one each step
    def forward(self, x):
        out = torch.zeros({t}, {d})
        for k in range(1, {t}):
            out = out.clone()
            out[k] = x[:k + 1].sum(0) + out[k - 1]
        return out
m = Prefix()
m(torch.randn({t}, {d}))
"""


def _lifted_output(code: str, *inputs: str) -> tuple[np.ndarray, np.ndarray]:
    """The program's output through its one kernel, run as Loop IR after the lift, beside eager."""
    graph, _, (module, _, _) = graph_from_code(code)
    graph = _lifted(graph)
    _only_kernel(graph)
    arrays = _run(graph)
    reference = module(*(torch.from_numpy(arrays[name]) for name in inputs)).numpy()
    (out,) = graph.outputs
    return arrays[out].reshape(reference.shape), reference


@pytest.mark.xfail(
    strict=True,
    reason=(
        "known gap (#1710, roll-seed): fusion refuses a traced chain whose seed is a computed value once it has to "
        "be rolled (UnfusableStmt 'a recurrence's seed is a subroutine over its cell', splice_loops): Sinkhorn of "
        "8 or 20 iterations does not compile (4 is written out and right), main compiles 20"
    ),
)
def test_a_recurrence_from_a_traced_state_with_alternating_steps_fuses_and_matches_eager() -> None:
    """Sinkhorn: the state is the softmax rather than zeros, so the seed is the softmax the kernel
    computes before its first step, and a row step and a column step alternate, so the step
    the chain repeats is two states long."""
    got, reference = _lifted_output(_SINKHORN.format(iters=4, n=2, r=3, c=3), "scores")
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)

    # At the twenty iterations of a real model every step written out would re-derive every earlier one through two
    # reductions, so there the chain is one recurrence.
    graph, _, _ = graph_from_code(_SINKHORN.format(iters=20, n=2, r=3, c=3))
    (longer,) = _carriers(Pipeline.build(LOOP_PASSES).run(graph))
    (twenty,) = _recurrences(longer.body)
    assert twenty.axes[0].extent.as_static() == 20


def test_a_chain_whose_masks_and_extents_grow_with_the_step_matches_eager() -> None:
    """The step's mask bounds are literals that advance by one each step, and its reduction covers one more row."""
    got, reference = _lifted_output(_PREFIX.format(t=6, d=4), "x")
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)


_INVERSE = """
import torch, torch.nn as nn
class Inverse(nn.Module):
    # forward substitution, a row a step: the inverse of a unit lower triangular matrix, as a chunked
    # gated delta rule computes it. A step reads rows of its state above the one it writes.
    def forward(self, a):
        a = a.tril(-1)
        for i in range(1, {n}):
            row = a[..., i, :i].clone()
            sub = a[..., :i, :i].clone()
            a = a.clone()
            a[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        return a + torch.eye({n})
m = Inverse()
m(torch.randn(2, {n}, {n}) * 0.1)
"""


_STORING = """\
sub zero(p0 in 0..4, p1 in 0..4) -> v0:
  let f32 v0 = 0.0
sub state(p0 in 0..3, p1 in 0..4, p2 in 0..4) -> v3 seed zero[]:
  in0 = load k[p0, p1, p2]
  v1 = recur(p0 - 1, p1, p2)
  v3 = in0 + v1
for a0 in 0..3:
  for a1 in 0..4:
    for a2 in 0..4:
      v0 = call state[k](a0, a1, a2)
      states[a0, a1, a2] = v0
    for a3 in 0..4:
      for a4 in 0..4:
        v1 = call state[k](a0 - 1, a4, a3)
        in0 = load q[a0, a1, a4]
        v2 = in0 * v1
        acc0 <- add(acc0, v2) over a4
      kept[a0, a1, a3] = acc0
"""


def test_a_kernel_that_stores_a_state_and_reads_it_a_step_back_runs_it_step_by_step() -> None:
    """A recurrence's storing kernel: the state stored at its step, and a value that reads the state one step back at
    another cell. The kernel runs the recurrence step by step, so the lift cuts nothing out of it. A read at the
    step's own other cells, or at a step of the reader's choice, is of a state the kernel has not stored there."""
    body = parse_body(_STORING)
    assert [target.name for target in own_steps(body)] == ["state"]
    assert not own_steps(parse_body(_STORING.replace("(a0 - 1, a4, a3)", "(a0, a4, a3)")))
    assert not own_steps(parse_body(_STORING.replace("(a0 - 1, a4, a3)", "(2, a4, a3)")))


def test_a_kernel_reads_the_state_of_a_recurrence_it_does_not_run_step_by_step() -> None:
    """A read at the step's own other cells makes the kernel run the recurrence ahead of the rest, over its cells.
    Every call of it is then a read of that state, the one at the step's own coordinates too: a call that ran the
    step where it stands would store the state a second time, from a nest that reads what later nests store."""
    body = parse_body(_STORING.replace("(a0 - 1, a4, a3)", "(a0, a4, a3)"))
    stored, seeds = stored_in_place(body)
    (state,) = seeds  # the state is named as its recurrence, which is named by its content
    assert [write.output for write in stored.writes].count(state) == 1

    rng = np.random.default_rng(0)
    k, q = rng.random((3, 4, 4), dtype=np.float32), rng.random((3, 4, 4), dtype=np.float32)
    states = np.cumsum(k, axis=0)
    kernel = LoopOp(body=body)
    got = dict(zip(kernel.outputs, execute_loop_op_cpp(kernel, {"k": k, "q": q}, dict.fromkeys(kernel.outputs, states.shape)), strict=True))
    np.testing.assert_allclose(got["states"], states, rtol=1e-5)
    np.testing.assert_allclose(got["kept"], np.einsum("sik,skj->sij", q, states), rtol=1e-5)


def test_a_recurrence_cut_out_is_stored_as_its_reader_walks_it() -> None:
    """A kernel that reads a recurrence at the step's own other cells, inside a reduction, runs the recurrence ahead
    of the rest, over its cells: a reduction holds no store. Cut out, the recurrence is a kernel of its own whose
    workspace the cut's one layout rule lays out: each coordinate by the innermost loop of the reader that its
    argument reads. The reader here folds over the state's first cell, so the workspace holds the state with its two
    cells the other way round, and both arms compute what the program does."""
    from emmy.compiler.graph import Graph, Tensor  # noqa: PLC0415

    lines = _STORING.replace("(a0 - 1, a4, a3)", "(a0, a4, a3)").splitlines(keepends=True)
    text = "".join(line for line in lines if "states[" not in line and "(a0, a1, a2)" not in line and "for a2" not in line)
    graph = Graph()
    for name in ("k", "q"):
        graph.add_node(InputOp(), [], Tensor(name, (3, 4, 4), "f32"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(text)), ["k", "q"], Tensor("kept", (3, 4, 4), "f32"), node_id="kept")
    graph.inputs, graph.outputs = ["k", "q"], ["kept"]

    lifted = Pipeline.build(["tile/lift"]).run(graph)
    (whole,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    (seam,) = cuttable_seams(whole.op)
    rng = np.random.default_rng(0)
    given = {"k": rng.random((3, 4, 4), dtype=np.float32), "q": rng.random((3, 4, 4), dtype=np.float32)}
    states = np.cumsum(given["k"], axis=0)
    want = np.einsum("sik,skj->sij", given["q"], states)
    np.testing.assert_allclose(_run(lifted, given)["kept"], want, rtol=1e-5)

    cut = realize(whole, (seam,))
    assert len([node for node in cut.nodes.values() if isinstance(node.op, TileOp)]) == 2, "the recurrence's, and its reader"
    arrays = _run(cut, given)
    (workspace,) = (name for name in arrays if name not in ("k", "q") and name not in cut.outputs)
    np.testing.assert_allclose(arrays[workspace], states.transpose(0, 2, 1), rtol=1e-5)
    (out,) = cut.outputs
    np.testing.assert_allclose(arrays[out], want, rtol=1e-5)


def test_a_storing_kernel_written_out_stores_each_step_ahead_of_what_reads_it() -> None:
    """A kernel that stores a state step first and an output that keeps the step last: its stores do not agree on
    where the step stands. Wherever the written body has it, each step stands behind the one it reads, and the kernel
    stores what it did."""
    given = parse_body(
        """
            for a0 in 0..4:
                x = load X[a0]
                for a1 in 0..4:
                    for r in 0..4:
                        y = load Y[a1, r]
                        acc <- add(acc, y)
                    for t in 0..3:
                        old = load s[t - 1, a0, a1]
                        moved = add(old, x)
                        v = add(moved, acc)
                        s[t, a0, a1] = v
                        kept[a1, a0, t] = v
            """
    )
    assert same_computation(written_out(given), given)


def test_a_recurrence_whose_states_only_the_next_step_reads_is_one_kernel_and_matches_eager() -> None:
    """Nothing reads a row substitution's state but the next row's: the producer, the rows and the reader are one
    kernel."""
    got, reference = _lifted_output(_INVERSE.format(n=8), "a")
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)


def _state_shapes(graph) -> tuple[list[int], list[int]]:
    """The shape of the one state of ``graph``'s one kernel: as its term holds it, and as its Kernel IR does."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    with pinned_knobs({"STAGE": ""}):
        lowered, _ = compile_with_kernels(
            graph.copy(), passes=[*TILE_PASSES, "lowering/materialize"], decide=uncut(), ctx=Context.from_target((12, 0))
        )
    found = []
    for each in (_lifted(graph), lowered):
        # The one kernel's port: the one buffer of its node the graph returns no value of.
        kernels = (node for node in each.nodes.values() if not isinstance(node.op, InputOp | ConstantOp))
        (port,) = (tensor for node in kernels for tensor in node.outputs if tensor.name not in each.outputs)
        found.append([dim.as_static() for dim in port.shape])
    return found[0], found[1]


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the kernel holds no recurrence and takes minutes to lower; under 35 s on "
        "main. Not run: it takes up to 16 minutes"
    ),
)
def test_a_triangular_solve_is_updated_in_place() -> None:
    """A step of the solve stores one row and reads the rows above it, so its state stands in one slot. The term holds a
    slot for the seed and for every step, so it stores each cell once."""
    term, kernel = _state_shapes(graph_from_code(_INVERSE.format(n=8))[0])
    assert term == [8, 2, 8, 8] and kernel == [1, 2, 8, 8], "the slots, then the batch and the cells"


# A step stores the cells its test names and keeps the others: what it loads decides the slots.
_CHANGED = {
    "the cells below the one it stores": ("i == p0 + 1", "for j in 0..p0 + 1 of 5", "j", 1),
    "the cell it stores": ("i == p0 + 1", "for j in 0..p0 + 2 of 6", "j", 2),
    "a neighbour's cell the same step stores": ("i <= p0", "for j in 0..1", "5 - i", 2),
}


def _changed(case: str):
    """A recurrence over five steps whose step stores the cells one test names, and its steps by hand."""
    test, loop, read, slots = _CHANGED[case]
    text = f"""\
sub start(b in 0..2, i in 0..6) -> v0:
  v0 = load x[b, i]
sub state(p0 in 0..5, b in 0..2, i in 0..6) -> v4 seed start[x]:
  in0 = load k[p0, b, i]
  {loop}:
    v1 = recur(p0 - 1, b, {read})
    in1 = load w[p0, j]
    v2 = in1 * v1
    acc <- add(acc, v2) over j
  v3 = acc + in0
  old = recur(p0 - 1, b, i)
  v4 = select:
    v3 when {test}
    old when true
for b in 0..2:
  for i in 0..6:
    v0 = call state[k, w, x](4, b, i)
    last[b, i] = v0
"""
    shapes = {"x": (2, 6), "k": (5, 2, 6), "w": (5, 6)}
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(text)), list(shapes), Tensor("last", (2, 6), "f32"), node_id="last")
    graph.inputs, graph.outputs = list(shapes), ["last"]
    rng = np.random.default_rng(0)
    given = {name: rng.random(shape, dtype=np.float32) for name, shape in shapes.items()}
    state = given["x"]
    for p0 in range(5):
        old, state = state, state.copy()
        for i in range(6):
            reads = {"5 - i": [5 - i], "j": range(int(loop.split("p0 + ")[1][0]) + p0) if "p0" in loop else ()}[read]
            if eval(test, {"i": i, "p0": p0}):
                state[:, i] = sum(given["w"][p0, j] * old[:, at] for j, at in enumerate(reads)) + given["k"][p0, :, i]
    return graph, given, state, slots


@pytest.mark.parametrize("case", _CHANGED)
def test_a_state_needs_a_second_slot_where_a_step_loads_a_cell_it_stores(case: str) -> None:
    graph, given, state, slots = _changed(case)
    term, kernel = _state_shapes(graph)
    assert term == [6, 2, 6] and kernel == [slots, 2, 6], "the slots, then the batch and the cells"
    np.testing.assert_allclose(_run(_lifted(graph), given)["last"], state, rtol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("work", ["", "t8"])
@pytest.mark.parametrize("case", _CHANGED)
def test_a_state_in_its_fewest_slots_matches_on_the_gpu(case: str, work: str) -> None:
    """Under a sweep width every thread of the block runs every round."""
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, given, state, _ = _changed(case)
    with pinned_knobs({"FAST_MATH": False, "WORK": work, "STAGE": ""}):
        compiled, _ = compile_with_kernels(graph, decide=uncut())
        result, _ = run_program(compiled, given)
    np.testing.assert_allclose(np.asarray(result.outputs["last"]).reshape(2, 6), state, rtol=1e-5)


def test_a_state_read_at_an_earlier_step_after_the_steps_keeps_every_slot() -> None:
    text = """\
sub zero(b in 0..2, i in 0..4) -> v0:
  let f32 v0 = 0.0
sub state(t in 0..5, b in 0..2, i in 0..4) -> v3 seed zero[]:
  for k in 0..4:
    v1 = recur(t - 1, b, k)
    acc <- add(acc, v1) over k
  in0 = load k[t, b, i]
  v3 = in0 + acc
for b in 0..2:
  for i in 0..4:
    v0 = call state[k](4, b, i)
    v1 = call state[k](2, b, i)
    v2 = v0 * v1
    last[b, i] = v2
"""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("k", (5, 2, 4), "f32"), node_id="k")
    graph.add_node(LoopOp(body=parse_body(text)), ["k"], Tensor("last", (2, 4), "f32"), node_id="last")
    graph.inputs, graph.outputs = ["k"], ["last"]
    term, kernel = _state_shapes(graph)
    assert term == kernel == [6, 2, 4]


@pytest.mark.parametrize("test", ["in0 < 0.5", "i == p0 + 1"])
def test_a_state_whose_steps_load_no_cell_but_the_one_they_keep_holds_two_slots(test: str) -> None:
    """The load of the cell kept is what says the steps run in order, so the slot it reads stands."""
    text = f"""\
sub start(b in 0..2, i in 0..6) -> v0:
  v0 = load x[b, i]
sub state(p0 in 0..5, b in 0..2, i in 0..6) -> v2 seed start[x]:
  in0 = load k[p0, b, i]
  v1 = in0 * 2.0
  old = recur(p0 - 1, b, i)
  v2 = select:
    v1 when {test}
    old when true
for b in 0..2:
  for i in 0..6:
    v0 = call state[k, x](4, b, i)
    last[b, i] = v0
"""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (2, 6), "f32"), node_id="x")
    graph.add_node(InputOp(), [], Tensor("k", (5, 2, 6), "f32"), node_id="k")
    graph.add_node(LoopOp(body=parse_body(text)), ["x", "k"], Tensor("last", (2, 6), "f32"), node_id="last")
    graph.inputs, graph.outputs = ["x", "k"], ["last"]
    assert _state_shapes(graph)[1] == [2, 2, 6]


def _steps_back(back: int, cells: int = 4) -> tuple[Graph, dict[str, np.ndarray], np.ndarray]:
    """A state whose step reads it ``back`` steps back, and its steps by hand: a step before the first is the seed."""
    text = f"""\
sub start(i in 0..{cells}) -> v0:
  v0 = load x[i]
sub state(p0 in 0..5, i in 0..{cells}) -> v1 seed start[x]:
  in0 = load k[p0, i]
  r0 = recur(p0 - {back}, i)
  v1 = in0 + r0
for i in 0..{cells}:
  v0 = call state[k, x](4, i)
  last[i] = v0
"""
    shapes = {"x": (cells,), "k": (5, cells)}
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(text)), list(shapes), Tensor("last", (cells,), "f32"), node_id="last")
    graph.inputs, graph.outputs = list(shapes), ["last"]
    rng = np.random.default_rng(0)
    given = {name: rng.random(shape, dtype=np.float32) for name, shape in shapes.items()}
    steps = [given["x"]] * back
    for p0 in range(5):
        steps.append(given["k"][p0] + steps[-back])
    return graph, given, steps[-1]


@pytest.mark.parametrize("back", [1, 2, 3])
def test_a_step_that_reads_its_state_steps_back_before_the_first_reads_the_seed(back: int) -> None:
    """The storing kernel holds the seed in one slot ahead of the first step: a read of a step before it reads that
    slot, on the host runner of the Loop IR and in the lifted kernel."""
    graph, given, want = _steps_back(back)
    (op,) = (node.op for node in graph.nodes.values() if isinstance(node.op, LoopOp))
    np.testing.assert_allclose(np.asarray(execute_loop_op_cpp(op, given, {"last": want.shape})), want, rtol=1e-5)
    np.testing.assert_allclose(_run(_lifted(graph), given)["last"], want, rtol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("back", "work", "stage"), [(2, "", ""), (2, "t128", ""), (3, "t128", "d1/smem")])
def test_a_step_that_reads_its_state_steps_back_matches_on_the_gpu(back: int, work: str, stage: str) -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, given, want = _steps_back(back, 256)
    with pinned_knobs({"FAST_MATH": False, "WORK": work, "STAGE": stage}):
        compiled, _ = compile_with_kernels(graph, decide=uncut())
        result, _ = run_program(compiled, given)
    np.testing.assert_allclose(np.asarray(result.outputs["last"]).reshape(want.shape), want, rtol=1e-5)


def _reads_column_0(columns: int = 6, back: int = 1) -> tuple[Graph, dict[str, np.ndarray], np.ndarray]:
    """A recurrence whose steps read column 0 of its state ``back`` steps back, whatever column they store, and its
    steps by hand. The normal form keeps the loop over the columns inside the steps; where it stands around them, column
    0 is an earlier round of each, and the lift moves it inside them where the read is one step back."""
    text = f"""\
sub start(b in 0..2, i in 0..6, j in 0..{columns}) -> v0:
  v0 = load x[b, i, j]
sub state(p0 in 0..5, b in 0..2, i in 0..6, j in 0..{columns}) -> v2 seed start[x]:
  in0 = load k[p0, b, i, j]
  r0 = recur(p0 - {back}, b, p0 + 1, 0)
  v1 = in0 + r0
  old = recur(p0 - 1, b, i, j)
  v2 = select:
    v1 when i == p0
    old when true
for b in 0..2:
  for i in 0..6:
    for j in 0..{columns}:
      v0 = call state[k, x](4, b, i, j)
      last[b, i, j] = v0
"""
    shapes = {"x": (2, 6, columns), "k": (5, 2, 6, columns)}
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(text)), list(shapes), Tensor("last", (2, 6, columns), "f32"), node_id="last")
    graph.inputs, graph.outputs = list(shapes), ["last"]
    rng = np.random.default_rng(0)
    given = {name: rng.random(shape, dtype=np.float32) for name, shape in shapes.items()}
    states = [given["x"]] * back
    for p0 in range(5):
        state = states[-1].copy()
        state[:, p0] = given["k"][p0, :, p0] + states[-back][:, p0 + 1, :1]
        states.append(state)
    return graph, given, states[-1]


@pytest.fixture(params=["ahead", "inside"])
def fill(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Where the column-0 program's storing kernel has the loop over the columns: in each nest its own, inside the
    steps, or one around the seed, the steps and the reader, whose rounds then read what an earlier round of it
    stored. The writer gives one of the two and the other is made of it here: both are one kernel to the lift."""
    fromloop = import_module("emmy.compiler.pipeline.passes.tile._fromloop")
    seeded = fromloop.seeded

    def each_its_own(nests: Body, seeds: dict) -> tuple[Body, dict]:
        body, extents = seeded(nests, seeds)
        (batch,) = body
        (columns,) = batch.body
        seed, steps, last = columns.body
        own = (
            columns.replace(body=Body((seed,))),
            steps.replace(body=Body((columns.replace(body=steps.body),))),
            columns.replace(body=Body((last,))),
        )
        return Body((batch.replace(body=Body(own)),)), extents

    if request.param == "ahead":
        monkeypatch.setattr(fromloop, "seeded", each_its_own)
    return request.param


def test_the_steps_of_a_state_that_read_another_column_stand_outside_the_columns(fill: str) -> None:
    """Every column's step ``p0`` runs before any column's next, so each reads column 0 as step ``p0`` left it. A
    step changes one row and reads another: the state stands in one slot."""
    graph, given, state = _reads_column_0()
    assert _state_shapes(graph)[1] == [1, 2, 6, 6]
    np.testing.assert_allclose(_run(_lifted(graph), given)["last"], state, rtol=1e-5)


def test_the_threads_of_a_block_share_out_the_columns_of_each_step_and_wait_once_a_step(fill: str) -> None:
    """Every thread runs every step in order, and a barrier ends each, since the next reads what any thread stored
    in it. The columns of a step are shared out."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, _ = _reads_column_0()
    with pinned_knobs({"WORK": "t8", "STAGE": ""}):
        lowered, _ = compile_with_kernels(
            graph, passes=[*TILE_PASSES, "lowering/materialize"], decide=uncut(), ctx=Context.from_target((12, 0))
        )
    (kernel,) = (node.op for node in lowered.nodes.values() if isinstance(node.op, KernelOp))
    (steps,) = (loop for loop in kernel.body.iter_of_type(Loop) if isinstance(loop.body[-1], Sync))
    (columns,) = (loop for loop in steps.body if isinstance(loop, Loop))
    assert not steps.walk()[0].free_vars()
    assert columns.walk()[0].free_vars(), "a column's thread is the lane its walk starts at"


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("work", "stage"), [("", ""), ("t128", ""), ("t128", "d1/smem")])
def test_a_state_whose_steps_read_another_column_matches_on_the_gpu(work: str, stage: str, fill: str) -> None:
    """Under a block of four warps: the threads of one warp run in step, so they meet no race."""
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, given, state = _reads_column_0(128)
    with pinned_knobs({"FAST_MATH": False, "WORK": work, "STAGE": stage}):
        compiled, _ = compile_with_kernels(graph, decide=uncut())
        result, _ = run_program(compiled, given)
    np.testing.assert_allclose(np.asarray(result.outputs["last"]).reshape(state.shape), state, rtol=1e-5)


def test_a_loop_whose_rounds_run_in_order_is_no_placement_axis(fill: str) -> None:
    """A step that reads column 0 two steps back keeps the loop over the columns around the steps where it stands there.
    With the seed inside that loop, the loop is the only statement under the batch: it stays a loop of the kernel,
    which runs its rounds in order, and is no axis of the grid, whose blocks run at once."""
    graph, given, state = _reads_column_0(back=2)
    (tile,) = (node.op for node in _lifted(graph).nodes.values() if isinstance(node.op, TileOp))
    assert [axis.extent for axis in tile.place.free] == [2]
    np.testing.assert_allclose(_run(_lifted(graph), given)["last"], state, rtol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("work", "stage"), [("", ""), ("t128", ""), ("t128", "d1/smem")])
def test_a_loop_whose_rounds_run_in_order_matches_on_the_gpu(work: str, stage: str, fill: str) -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, given, state = _reads_column_0(128, back=2)
    with pinned_knobs({"FAST_MATH": False, "WORK": work, "STAGE": stage}):
        compiled, _ = compile_with_kernels(graph, decide=uncut())
        result, _ = run_program(compiled, given)
    np.testing.assert_allclose(np.asarray(result.outputs["last"]).reshape(state.shape), state, rtol=1e-5)


def _read_past_the_steps(n: int = 6) -> tuple[Graph, dict[str, np.ndarray], np.ndarray]:
    """Two recurrences, the second's steps reading its column 0 and the first at another row, and a value of the first
    read beside the second's steps and again after them; the Loop IR run on the host is the reference. The loop over
    the columns stays around the second's steps, since the value would stand in another loop than its reader."""
    text = f"""\
sub start(b in 0..2, i in 0..{n}, j in 0..{n}) -> v0:
  v0 = load x[b, i, j]
sub start2(b in 0..2, i in 0..{n}, j in 0..{n}) -> v0:
  v0 = load y[b, i, j]
sub one(p0 in 0..5, b in 0..2, i in 0..{n}, j in 0..{n}) -> v4 seed start[x]:
  in0 = load k[p0, b, i, j]
  for s in 0..p0 + 1 of 5:
    r0 = recur(p0 - 1, b, j, j)
    w0 = load w[p0, s]
    t0 = r0 * w0
    acc0 <- add(acc0, t0) over s
  v3 = in0 + acc0
  old = recur(p0 - 1, b, i, j)
  v4 = select:
    v3 when i == p0 + 1 && j <= p0
    old when true
sub two(p0 in 0..5, b in 0..2, i in 0..{n}, j in 0..{n}) -> v4 seed start2[y]:
  in0 = load k[p0, b, j, i]
  for s in 0..p0 of 4:
    r0 = recur(p0 - 1, b, i, 0)
    w0 = call one[k, w, x](p0, b, (i + 1) % {n}, j)
    t0 = r0 * w0
    acc0 <- add(acc0, t0) over s
  v3 = in0 + acc0
  old = recur(p0 - 1, b, i, j)
  v4 = select:
    v3 when i < 3
    old when true
for b in 0..2:
  for i in 0..{n}:
    for j in 0..{n}:
      v0 = call two[k, w, x, y](4, b, i, j)
      v1 = call one[k, w, x](4, b, i, j)
      v2 = v0 + v1
      last[b, i, j] = v2
"""
    shapes = {"x": (2, n, n), "y": (2, n, n), "k": (5, 2, n, n), "w": (5, 6)}
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    op = LoopOp(body=parse_body(text))
    graph.add_node(op, list(shapes), Tensor("last", (2, n, n), "f32"), node_id="last")
    graph.inputs, graph.outputs = list(shapes), ["last"]
    rng = np.random.default_rng(0)
    given = {name: (rng.random(shape, dtype=np.float32) * (0.3 if name == "w" else 1)).astype(np.float32) for name, shape in shapes.items()}
    return graph, given, np.asarray(execute_loop_op_cpp(op, given, {"last": (2, n, n)}))


def test_a_loop_whose_value_is_read_past_the_steps_stays_around_them() -> None:
    graph, given, want = _read_past_the_steps()
    np.testing.assert_allclose(_run(_lifted(graph), given)["last"], want, rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("work", "stage"), [("", ""), ("t128", ""), ("t256", "")])
def test_a_loop_whose_value_is_read_past_the_steps_runs_its_rounds_in_order_on_the_gpu(work: str, stage: str) -> None:
    """Past one warp, threads that shared out the columns would race: every thread runs every column in order."""
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, given, want = _read_past_the_steps(128)
    with pinned_knobs({"FAST_MATH": False, "WORK": work, "STAGE": stage}):
        compiled, _ = compile_with_kernels(graph, decide=uncut())
        result, _ = run_program(compiled, given)
    np.testing.assert_allclose(np.asarray(result.outputs["last"]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, all-slots): a state read by the nest of another output keeps a slot for every step (6) "
        "where two are enough, since the two nests do not share the steps' loop (in_fewest_slots); more memory "
        "than main"
    ),
)
@pytest.mark.parametrize("read", ["a0", "a0 - 1"])
def test_a_state_in_two_slots_is_read_in_its_step_by_the_nest_of_another_output(read: str) -> None:
    """What a step outputs is stored in a nest of its own, which reads the state at this step or the one before, at
    every cell. The two nests share the steps, so each read finds its slot before a later step stores over it."""
    text = f"""\
sub zero(b in 0..2, p1 in 0..4, p2 in 0..4) -> v0:
  let f32 v0 = 0.0
sub state(p0 in 0..5, b in 0..2, p1 in 0..4, p2 in 0..4) -> v3 seed zero[]:
  in0 = load k[p0, b, p1, p2]
  v1 = recur(p0 - 1, b, p2, p1)
  v2 = v1 * 0.5
  v3 = in0 + v2
for b in 0..2:
  for a1 in 0..4:
    for a2 in 0..4:
      v0 = call state[k](4, b, a1, a2)
      last[b, a1, a2] = v0
for b in 0..2:
  for a0 in 0..5:
    for a1 in 0..4:
      for a3 in 0..4:
        for a4 in 0..4:
          v1 = call state[k]({read}, b, a4, a3)
          in0 = load q[a0, b, a1, a4]
          v2 = in0 * v1
          acc0 <- add(acc0, v2) over a4
        kept[a0, b, a1, a3] = acc0
"""
    graph = Graph()
    for name in ("k", "q"):
        graph.add_node(InputOp(), [], Tensor(name, (5, 2, 4, 4), "f32"), node_id=name)
    outputs = {"last": Tensor("last", (2, 4, 4), "f32"), "kept": Tensor("kept", (5, 2, 4, 4), "f32")}
    graph.add_node(LoopOp(body=parse_body(text)), ["k", "q"], outputs=outputs.values(), node_id="last")
    graph.inputs, graph.outputs = ["k", "q"], list(outputs)
    term, kernel = _state_shapes(graph)
    assert term == [6, 2, 4, 4] and kernel == [2, 2, 4, 4], "the slots, then the batch and the cells"
    lifted = _lifted(graph)

    rng = np.random.default_rng(0)
    given = {name: rng.random((5, 2, 4, 4), dtype=np.float32) for name in ("k", "q")}
    states = [np.zeros((2, 4, 4), dtype=np.float32)]
    for added in given["k"]:
        states.append(states[-1].transpose(0, 2, 1) * 0.5 + added)
    reads = states[1:] if read == "a0" else states[:-1]
    got = _run(lifted, given)
    np.testing.assert_allclose(got["last"], states[-1], rtol=1e-5)
    np.testing.assert_allclose(got["kept"], np.einsum("sbik,sbkj->sbij", given["q"], np.stack(reads)), rtol=1e-5)


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the kernel holds no recurrence and takes minutes to lower; under 35 s on "
        "main. Not run: on a card it does not end in 4 minutes"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_triangular_solve_updated_in_place_matches_eager_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_INVERSE.format(n=8))
    arrays = {"a": (np.random.default_rng(0).standard_normal((2, 8, 8)) * 0.1).astype(np.float32)}
    with pinned_knobs({"FAST_MATH": False}):
        compiled, _ = compile_with_kernels(graph, decide=uncut())
        result, _ = run_program(compiled, arrays)
    assert any(node.op.own_buffers and not node.op.serial for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    (got,) = result.outputs.values()
    np.testing.assert_allclose(np.asarray(got).reshape(2, 8, 8), module(torch.from_numpy(arrays["a"])).numpy(), rtol=1e-4, atol=1e-5)


_NESTED = """
import torch, torch.nn as nn
class Delta(nn.Module):
    # a chunked delta rule whose step solves its chunk by forward substitution, a row a step: a recurrence over
    # the rows of a chunk inside the step of the recurrence over the chunks
    def forward(self, q, k, v, g, s0):
        C = {chunk}
        S = s0
        eye = torch.eye(C, dtype=q.dtype)
        outs = []
        for c in range(q.shape[1] // C):
            qc, kc, vc = q[:, c*C:(c+1)*C], k[:, c*C:(c+1)*C], v[:, c*C:(c+1)*C]
            gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]
            inv = -(kc @ kc.transpose(1, 2)).tril(-1)
            for i in range(1, C):
                row = inv[:, i, :i].clone()
                sub = inv[:, :i, :i].clone()
                inv[:, i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
            u = (inv + eye) @ (vc - kc @ S)
            outs.append(qc @ S + (qc @ kc.transpose(1, 2)).tril() @ u)
            S = S * torch.exp(gc) + kc.transpose(1, 2) @ u
        return torch.cat(outs, 1), S
m = Delta()
m(torch.randn(1, {t}, {d}), torch.randn(1, {t}, {d}), torch.randn(1, {t}, {d}), torch.randn(1, {t}), torch.randn(1, {d}, {d}))
"""


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of rows inside a chain of chunks is not rolled into "
        "two recurrences of one kernel; main rolls both"
    ),
)
def test_a_recurrence_inside_the_step_of_another_rolls_into_one_kernel_and_matches_eager() -> None:
    """The rows of a chunk roll first, into a recurrence that starts from what the chunk computes. The chunks then
    roll over steps that each hold it: one kernel holds both recurrences, the rows with the chunk among their cells
    and their seed the value the chunk starts them from."""
    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=8, chunk=8))
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    (rolled,) = _kernels(graph)
    chunks, rows = sorted(_recurrences(rolled.body), key=lambda target: len(target.axes))
    assert (chunks.axes[0].extent.as_static(), rows.axes[0].extent.as_static()) == (4, 7), (
        "every chunk a step, and every row after the first"
    )
    # The chunk is one of the rows' cells, wherever the order of their content puts it.
    cells = [axis.extent.as_static() for axis in rows.axes[1:]]
    assert 4 in cells and not set(rows.seed.buffers) & set(rolled.outputs), "the rows are a value of the chunk"

    rng = np.random.default_rng(0)
    arrays = {}
    for node in graph.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp):
            shape = tuple(dim.as_static() for dim in node.outputs[0].shape)
            fill = rng.standard_normal(shape) * 0.3 if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[node.outputs[0].name] = fill.astype(np.float32)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, LoopOp):
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(node.op, arrays, shapes)
            arrays.update(zip(node.op.outputs, result if isinstance(result, tuple) else (result,), strict=True))

    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for name, want in zip(graph.outputs, reference, strict=True):
        np.testing.assert_allclose(arrays[name], want.numpy(), rtol=1e-4, atol=1e-5)


# A state as wide as a chunk, and one wider: the kernel that carries the chunks then stores two outputs of two shapes,
# whose regions the lift re-forms on the coordinates they read the state at.
_NESTED_SIZES = pytest.mark.parametrize("d", [8, 16])


@pytest.mark.known_gap(
    "16",
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the pick takes minutes and finds no recurrence to part; under 35 s on main. "
        "Not run: it takes up to 4 minutes"
    ),
)
@pytest.mark.known_gap(
    "8",
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the pick takes minutes and finds no recurrence to part; under 35 s on main. "
        "Not run: it takes up to 5 minutes"
    ),
)
@_NESTED_SIZES
def test_where_nothing_is_measured_the_pick_cuts_out_a_recurrence_its_kernel_has_no_grid_for(d: int) -> None:
    """One sequence of one head: the kernel that holds the chunks and the rows inside their steps has no grid, and
    runs every cell of every step in one block; it cannot be launched once a step either. Where nothing is measured,
    the pick cuts each recurrence out (``greedy.recurrence_unmeasured``). The rows read nothing the chunks carry: one
    kernel runs them with the chunk among the state's cells, starting from a buffer of every chunk's seed that only
    it reads; the kernel of the chunks' steps reads the state each chunk's rows end with, and the kernel of the
    outputs reads both. Each kernel of a recurrence's steps keeps them whole: the split of its steps is another
    fork."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=d, chunk=8))
    whole = _one_kernel(_lifted(graph_from_code(_NESTED.format(t=32, d=d, chunk=8))[0]))
    assert not whole.place.free and one_step(whole) is None, "no grid, and no launch a step"
    with pinned_knobs(state_pins(graph, {"REDUCE": ""})):
        graph = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph)
    walks = {node_id: one_step(node.op) for node_id, node in graph.nodes.items() if isinstance(node.op, TileOp)}
    (rows_id, rows), (_, chunks) = sorted(
        ((node_id, step) for node_id, step in walks.items() if step is not None),
        key=lambda found: -found[1].place.serial[0].extent.as_static(),
    )
    assert [tile.place.serial[0].extent.as_static() for tile in (rows, chunks)] == [7, 4]
    (state,) = rows.states
    (seed,) = state.seed.buffers
    assert 4 in [dim.as_static() for dim in graph.buffer(seed).shape], "the seed of every chunk"
    assert not graph.buffer_users(seed) - {rows_id}

    arrays = _run(graph)
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for name, want in zip(graph.outputs, reference, strict=True):
        np.testing.assert_allclose(arrays[name].reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement, and the work it runs grows about 9 times a row, so the kernel at size 8 does not end "
        "within the 62 s the runtime gives a launch. Not run at either size: the launch holds the card until "
        "its process is killed"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@_NESTED_SIZES
def test_a_recurrence_inside_the_step_of_another_matches_eager_on_the_gpu(d: int) -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=d, chunk=8))
    rng = np.random.default_rng(0)
    arrays = {
        tensor.name: (rng.standard_normal(tuple(dim.as_static() for dim in tensor.shape)) * 0.3).astype(np.float32)
        for tensor in map(graph.buffer, graph.inputs)
    }

    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(CUDA_PASSES).run(graph), arrays)

    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for got, want in zip(result.outputs.values(), reference, strict=True):
        np.testing.assert_allclose(np.asarray(got).reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of steps that ends written out is not rolled, so the kernel "
        "holds no recurrence, and what it runs does not end within the 62 s the runtime gives a launch. Not run: the "
        "launch holds the card until its process is killed"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_kernel_of_the_rows_matches_eager_under_a_work_split_over_both_its_axes() -> None:
    """The kernel the lift cuts the rows into reads the keys of the row its step takes, whatever row a thread
    stores. Under a work split over both axes of the state that operand is shared along one of them, and a TMA box
    over the split's rows deposited the keys of later rows: every step was wrong. The stage is no longer offered
    there, and the split is right with the stage the pick takes instead."""
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=16, chunk=8))
    rng = np.random.default_rng(0)
    arrays = {
        tensor.name: (rng.standard_normal(tuple(dim.as_static() for dim in tensor.shape)) * 0.3).astype(np.float32)
        for tensor in map(graph.buffer, graph.inputs)
    }
    pins = {"FAST_MATH": False, "WORK": "t16x8", "TILE@map.1/inner": "f1"}
    with pinned_knobs({**pins, **state_pins(graph, {"STAGE": "serial"}, pins=pins)}):
        compiled = Pipeline.build(CUDA_PASSES).run(graph)
        result, _ = run_program(compiled, arrays)

    (rows,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp) and node.op.serial)
    staged = [value for key, value in rows.knobs.items() if key.partition("@")[0] == "STAGE"]
    assert rows.knobs["WORK"] == "t16x8" and staged and not any("tma" in value for value in staged)
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for got, want in zip(result.outputs.values(), reference, strict=True):
        np.testing.assert_allclose(np.asarray(got).reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-4)


def test_steps_that_are_not_one_body_at_a_stride_do_not_roll() -> None:
    """The second chunk decays by a different tensor, so its step is not the first step read one
    stride later. Rolling it would fold ``h`` where the program said ``g``."""
    code = (
        _delta()
        .replace("def forward(self, q, k, v, g):", "def forward(self, q, k, v, g, h):")
        .replace("gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]", "gc = (g if c % 2 == 0 else h)[:, c*C:(c+1)*C].sum(1)[:, None, None]")
        .replace("torch.randn(2, 16))", "torch.randn(2, 16), torch.randn(2, 16))")
    )
    graph, _, _ = graph_from_code(code)

    assert not _carriers(Pipeline.build(LOOP_PASSES).run(graph))


_GATED_DELTA_RULE = """
import torch, torch.nn as nn
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
class GatedDeltaRule(nn.Module):
    def forward(self, q, k, v, g, beta):
        out, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=4, use_qk_l2norm_in_kernel=True)
        return out
m = GatedDeltaRule()
m(torch.randn(1, 16, 2, 8), torch.randn(1, 16, 2, 8), torch.randn(1, 16, 2, 8), -torch.rand(1, 16, 2), torch.rand(1, 16, 2))
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a recurrence of every row and every chunk (it holds 2 of 3 chunks and 5 of "
        "7 rows) is not offered; main offers it"
    ),
)
def test_the_chunked_gated_delta_rule_of_a_real_model_rolls_and_matches_eager() -> None:
    """Qwen3.5's own chunk rule. Its step contracts over the previous state (``k_cumdecay @ S``),
    its zero state enters the first step through a broadcast that belongs to the step, it keeps
    a second value per step (``v_new``) beside the state, and it reads a running sum of the decays. The decays'
    sum, the rows of each chunk's substitution, the chunks' state and the outputs that read them are one kernel.
    Run as Loop IR, where a recurrence executes as it is spelled; as the one Tile kernel the lift holds, its three
    recurrences loops of its term; and with each cut out into the kernel of its own steps."""
    code = _GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", "32, 2")
    graph, _, (module, _, _) = graph_from_code(code)
    fused = Pipeline.build(LOOP_PASSES).run(graph)

    (rolled,) = _kernels(fused)
    decays, chunks, rows = sorted(_recurrences(rolled.body), key=lambda target: len(target.axes))
    assert [target.axes[0].extent.as_static() for target in (decays, chunks, rows)] == [8, 3, 7]
    # The value a chunk computes beside its state (``v_new``) is one subroutine: the state's step calls it, and the
    # output of a chunk, a subroutine itself, calls it naming the state.
    bodies = (rolled.body, *(target.body for target in definitions(rolled.body)))
    (named,) = (stmt for body in bodies for stmt in body.iter_of_type(Call) if stmt.recur is not None)
    state = named.recur
    assert named.target.open and [axis.extent.as_static() for axis in state.axes] == [axis.extent.as_static() for axis in chunks.axes]
    assert [stmt.recur for stmt in state.body.iter_of_type(Call) if stmt.target is named.target] == [None]

    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {}
    for node in fused.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp):
            shape = tuple(dim.as_static() for dim in node.outputs[0].shape)
            fill = rng.random(shape) if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[node.outputs[0].name] = fill.astype(np.float32)
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "beta"))).numpy()
    (out,) = fused.outputs
    got = execute_loop_op_cpp(rolled, arrays, {out: reference.shape})
    np.testing.assert_allclose(np.asarray(got).reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)

    lifted = Pipeline.build(["tile/lift"]).run(fused)
    assert len(_one_kernel(lifted).own_buffers) == 3, "the decays' sum, the rows and the chunks"
    np.testing.assert_allclose(_run(lifted, arrays)[out].reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)

    pieces, _ = launched(lifted)
    tiles = [node.op for node in pieces.nodes.values() if isinstance(node.op, TileOp)]
    walks = [tile for tile in tiles if one_step(tile) is not None]
    walks.sort(key=lambda tile: one_step(tile).place.serial[0].extent.as_static())
    serial = [axis.extent.as_static() for tile in walks for axis in one_step(tile).place.serial]
    # Cut out, the chunks' state stores every step it has, and nothing reads the one the last chunk leaves.
    assert serial == [3, 7], "the rows and the chunks can be launched once a step; the decays' sum is one ordered reduction"
    # A step holds what it reads of the kernel's other values in place, and each is a seam: whether it is stored
    # once or computed again by every cell of every step is the cut's choice. The rows read their own state alone.
    assert [bool(cuttable_seams(tile)) for tile in walks] == [True, False]
    (placed,) = pieces.outputs
    np.testing.assert_allclose(_run(pieces, arrays)[placed].reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)


#: One chunk of the gated delta rule, as the goldens trace a prefill: the decays' running sum and the solve's rows, and
#: no state carried across chunks.
_ONE_CHUNK = _GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", "8, 2")


#: Each kernel a block a head runs, with every buffer of its own in shared memory: its code, its inputs and how many
#: buffers it holds there.
_HELD = {
    "grouped": (_GROUPED, ("q", "k", "v", "g"), 1),
    "gated": (_GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", "32, 2"), ("q", "k", "v", "g", "beta"), 3),
    "one chunk": (_ONE_CHUNK, ("q", "k", "v", "g", "beta"), 2),
}


def _held_pins(case: str) -> dict:
    """Each buffer of the kernel's own in shared memory, at a sweep width."""
    pins = {"FAST_MATH": False, "WORK": "t32", **(_heads_apart() if case == "grouped" else {})}
    return {**pins, **state_pins(graph_from_code(_HELD[case][0])[0], {"STAGE": "d1/smem"}, pins=pins)}


def _held(kernel: KernelOp) -> set[str]:
    """The buffers ``kernel`` holds in shared memory, each stored and loaded again inside the launch."""
    held = {stmt.name for stmt in kernel.body.iter() if isinstance(stmt, Smem)}
    stored = {stmt.output for stmt in kernel.body.iter() if isinstance(stmt, Write)}
    assert stored & {stmt.input for stmt in kernel.body.iter() if isinstance(stmt, Load)} == held
    return held


@pytest.mark.known_gap(
    "grouped",
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
@pytest.mark.known_gap(
    "gated",
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the kernel holds no recurrence and takes minutes to lower; under 35 s on "
        "main. Not run: on a card it does not end in 4 minutes"
    ),
)
@pytest.mark.known_gap(
    "one chunk",
    raises=AssertionError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("case", list(_HELD))
def test_a_sweep_width_keeps_the_buffers_of_the_kernels_own_in_shared_memory_on_the_gpu(case: str) -> None:
    """A block a head holds every cell of its head's states, so each buffer of the kernel's own may live in the
    block's shared memory (``STAGE@<state>=d1/smem`` at each), the head the grid binds
    dropped from its index: the delta rule's state, and the gated delta rule's decays' running sum, rows and chunks.
    In one chunk the decays' seed is one value a head, which every lane of the block stores. No buffer of the
    kernel's own is left in global memory, and the outputs match eager."""
    code, inputs, buffers = _HELD[case]
    steps, kernel = _steps_on_the_gpu(code, _held_pins(case), inputs)
    assert len(_held(kernel)) == buffers and (steps.grid[0], steps.block[0]) == ((2,), (32,)), "a block a head"


@pytest.mark.known_gap(
    "grouped",
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
@pytest.mark.known_gap(
    "one chunk",
    "every value kept",
    raises=AssertionError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
@pytest.mark.known_gap(
    "gated",
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the test does not end; under 35 s on main. Not run: it does not end in an "
        "hour"
    ),
)
@pytest.mark.parametrize("case", [*_HELD, "every value kept"])
def test_a_buffer_held_in_shared_memory_is_no_buffer_the_launch_owns(case: str) -> None:
    """Compiled for the card, which needs no card: the kernel that runs the steps itself holds each buffer of its own
    in shared memory, and its CUDA op names none of them. ``CudaOp.own_buffers`` is the node's buffers the launch
    stores and loads again, which the slab planner keeps for it (``KernelLaunch.own``); a slab is none of them."""
    from emmy.compiler.backend.plan import plan_from_graph  # noqa: PLC0415

    if case == "every value kept":
        pins, buffers = _every_value_held()
        code = _ONE_CHUNK
    else:
        (code, _, buffers), pins = _HELD[case], _held_pins(case)
    compiled, node_id, kernel = _steps(code, pins, Context.from_target((12, 0)))
    assert len(_held(kernel)) == buffers
    assert compiled.nodes[node_id].op.own_buffers == ()
    (launch,) = (launch for launch in plan_from_graph(compiled).launches if launch.node_id == node_id)
    assert launch.own == ()


def test_a_kept_value_s_storage_is_addressed_by_its_content() -> None:
    """The key of a buffer's storage names what the buffer holds, a state or a value the kernel keeps, so a row says
    the same of the kernel whatever its graph names its buffers."""
    from emmy.compiler.pipeline.passes.tile._row import lift_kernel  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph = graph_from_code(_ONE_CHUNK)[0]
    keep = _every_value_kept(_lifted(graph))
    with pinned_knobs(keep):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph.copy())
    (tile,) = (node.op for node in cut.nodes.values() if isinstance(node.op, TileOp) and node.op.own_buffers)
    kept = [name for name in tile.loop.outputs if "__kept_" in name]
    renamed = lift_kernel(tile.loop.rename_buffers({name: f"other_{at}" for at, name in enumerate(kept)}))
    assert len(kept) == len(keep) and len(set(tile.state_routes)) == len(tile.own_buffers)
    assert renamed.state_routes == tile.state_routes and all(route.startswith("s_") for route in tile.state_routes)


def _one_held() -> dict:
    """The pins of the chunk rule's two states, the one of more cells in shared memory and the other in global memory.
    A state's key is its content's, so the order of the keys says nothing of which state a key is: the kernel tells
    the cells of each."""
    pins = _held_pins("one chunk")
    compiled, node_id, _ = _steps(_ONE_CHUNK, pins, Context.from_target((12, 0)))
    scheduled = _scheduled(compiled.nodes[node_id].op)
    cells = {
        key: np.prod([dim.as_static() for dim in scheduled.outputs[name].shape])
        for key in pins
        if key.startswith("STAGE@")
        for name in scheduled.own_buffers
        if name.endswith(key.removeprefix("STAGE@"))
    }
    return {**pins, min(cells, key=cells.__getitem__): ""}


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
def test_each_buffer_of_the_kernels_own_has_its_own_storage() -> None:
    """One state in shared memory, each row of it a column longer than the state's so that threads a row apart meet no
    bank conflict, and the other in global memory: a buffer the launch owns."""
    compiled, node_id, kernel = _steps(_ONE_CHUNK, _one_held(), Context.from_target((12, 0)))
    (held,) = (stmt for stmt in kernel.body.iter() if isinstance(stmt, Smem))
    (owned,) = compiled.nodes[node_id].op.own_buffers
    scheduled = _scheduled(compiled.nodes[node_id].op)
    (state,) = (name for name in scheduled.own_buffers if f"{name}__held" == held.name)
    assert owned != state and held.extents[-1] == scheduled.outputs[state].shape[-1].as_static() + 1


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_state_in_shared_memory_beside_one_in_global_memory_matches_eager_on_the_gpu() -> None:
    _steps_on_the_gpu(_ONE_CHUNK, _one_held(), _HELD["one chunk"][1])


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
def test_the_buffers_shared_memory_holds_fit_together() -> None:
    """Each buffer is offered shared memory where a block's room holds it alone, and no row keeps more there than the
    room holds together: with room for either state and not both, every row holds one, or none."""
    from emmy.compiler.pipeline.passes.tile._row import schedule_terms  # noqa: PLC0415

    (node,) = (node for node in _lifted(graph_from_code(_ONE_CHUNK)[0]).nodes.values() if isinstance(node.op, TileOp))

    def rows(room: int) -> tuple[dict[str, int], set[frozenset[str]]]:
        ctx = replace(Context.from_target((12, 0)), max_dynamic_smem=room)
        term = schedule_terms(node.op, ctx, node.id)[0]
        site = term.kernel_site
        kernels = set(site.offered())
        assert len(kernels) <= site.bound and all(site.offers(kernel) for kernel in kernels)
        assert set(site.drawn(random.Random(0))) <= kernels
        return dict(term.state_bytes), {kernel.held for kernel in kernels}

    taken, held = rows(1 << 20)
    first, second = map(frozenset, zip(taken))
    assert held == {frozenset(), first, second, first | second}
    assert rows(max(taken.values())) == (taken, {frozenset(), first, second})


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
def test_pins_that_name_buffers_for_shared_memory_no_row_can_hold_are_an_error() -> None:
    """Refused with the sizes where the schedule first reads the kernel, in a piece of a cut too, since each key names
    one buffer by its content: no other row of the kernel is tried. A row the compile follows is refused quietly."""
    from emmy.compiler.ir.schedule.classic import ClassicProblem, ClassicScheduleContext  # noqa: PLC0415
    from emmy.compiler.ir.schedule.classic.schedule import classic_state_keys  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import schedule_terms  # noqa: PLC0415

    (node,) = (node for node in _lifted(graph_from_code(_ONE_CHUNK)[0]).nodes.values() if isinstance(node.op, TileOp))
    sizes = schedule_terms(node.op, Context.from_target((12, 0)), node.id)[0].state_bytes
    room = max(sizes.values())
    ctx = replace(Context.from_target((12, 0)), max_dynamic_smem=room)
    term = schedule_terms(node.op, ctx, node.id)[0]
    named = dict.fromkeys(classic_state_keys(term.tile), "d1/smem")
    row = {"WORK": "t8", **named}

    def first(problem: ClassicProblem):
        return next(ClassicScheduleContext(term.tile, ctx, problem).extensions(), None)

    for validate in (True, False):
        with pytest.raises(ValueError, match=f"keep {sum(sizes.values())} bytes in shared memory, and a block has {room}: "):
            first(replace(term, row=row, validate_pins=validate))
    assert term.with_row(row, strict=True).kernel_site.kernels == ()
    one = {"WORK": "", **named, next(iter(named)): ""}
    with pytest.raises(ValueError, match="takes a WORK of threads, not ''"):
        first(replace(term, row=one))
    with pytest.raises(ValueError, match="takes a WORK of threads"):
        first(replace(term, row=one, validate_pins=False))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
def test_a_row_the_lowered_kernel_has_no_room_for_is_not_taken(monkeypatch) -> None:
    """The room the schedule reads is of the kernel's own buffers alone. Where the lowered kernel needs more, the row
    is declined and its kernel is left unlowered, which moves the pick on: none is built that says it keeps a buffer
    where it does not."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    monkeypatch.setattr(KernelOp, "smem_bytes", lambda op: 1 << 20 if op.smem_buffers else 0)
    with pinned_knobs(_held_pins("one chunk")):
        compiled, _ = compile_with_kernels(graph_from_code(_ONE_CHUNK)[0], ctx=Context.from_target((12, 0)), decide=uncut())
    ops = [node.op for node in compiled.nodes.values()]
    assert any(isinstance(op, TileOp) for op in ops) and not any(isinstance(op, CudaOp) for op in ops)


def test_a_block_owns_the_cells_its_coordinates_spell_as_digits() -> None:
    """A position the block coordinates fill as the digits of one coordinate is the block's own, as one they fill
    alone. One that also moves with a coordinate of the cells, or that two accesses fill otherwise, is not."""
    from emmy.compiler.pipeline.passes.tile._fromloop import block_positions  # noqa: PLC0415

    a, b, row = Var("a"), Var("b"), Var("row")
    block, three = {"a": 4, "b": 3}, Literal(3, "int")
    assert block_positions([(a * three + b, row), (a * three + b, row + Literal(1, "int"))], block) == (0,)
    assert block_positions([(a, b, row)], block) == (0, 1)
    assert block_positions([(a * three + b + row, row)], block) is None
    assert block_positions([(a * three + b, row), (b * Literal(4, "int") + a, row)], block) is None
    assert block_positions([(a * Literal(2, "int") + b, row)], block) is None


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the kernel holds no recurrence and takes minutes to lower; under 35 s on "
        "main. Not run: it takes up to 17 minutes"
    ),
)
def test_a_state_kept_in_global_memory_is_a_buffer_the_launch_owns() -> None:
    """Compiled for the card, which needs no card: a state the kernel keeps in global memory is one of the node's
    buffers the launch stores and loads again, so its CUDA op and the slab planner both name it."""
    from emmy.compiler.backend.plan import plan_from_graph  # noqa: PLC0415

    compiled, node_id, _ = _steps(_INVERSE.format(n=8), {}, Context.from_target((12, 0)))
    node = compiled.nodes[node_id]
    assert node.op.own_buffers and set(node.op.own_buffers) < set(node.buffer_names())
    (launch,) = (launch for launch in plan_from_graph(compiled).launches if launch.node_id == node_id)
    assert launch.own == node.op.own_buffers


def _every_value_kept(lifted) -> dict[str, str]:
    """The ``PLACE`` pins that keep every value the kernel of ``lifted`` that runs its recurrences can keep."""
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp) and node.op.own_buffers)
    return {seam.spelling: "keep" for seam in kernel_seams(node.op) if "keep" in seam.values}


def _every_value_held() -> tuple[dict[str, str], int]:
    """The pins that keep every value of the chunk rule's kernel, and how many buffers of its own it holds in shared
    memory: its two states and one a kept value. Its products take no tile: the bare pin reaches every product,
    wherever the form places it."""
    graph = graph_from_code(_ONE_CHUNK)[0]
    keep = _every_value_kept(_lifted(graph))
    pins = {**keep, "TILE": "", "WORK": "t32"}
    return {**pins, **state_pins(graph, {"STAGE": "d1/smem"}, pins=pins)}, 2 + len(keep)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
def test_a_kernel_that_runs_its_recurrences_keeps_every_value_that_reads_one() -> None:
    """The values that read the decays' running sum or the solve's rows are no seam of a cut: each runs after the steps
    it reads. Kept, the kernel computes each once into a buffer of its own, one decision keeping them all, and the
    output matches eager: a kept value that reads another is stored after it, and the rows, whose steps run ahead of
    the rest, after both."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_ONE_CHUNK)
    lifted = _lifted(graph)
    pins = _every_value_kept(lifted)
    assert len(pins) > 2
    with pinned_knobs(pins):
        kept = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph)
    (node,) = (node for node in kept.nodes.values() if isinstance(node.op, TileOp))
    assert len(node.op.own_buffers) == 2 + len(pins), "the two recurrences' states and a buffer for each kept value"
    arrays = _inputs(lifted)
    (out,) = kept.outputs
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "beta")))
    np.testing.assert_allclose(_run(kept, arrays)[out].reshape(reference.shape), reference.numpy(), rtol=1e-4, atol=1e-5)


#: A state whose step mixes its cells, and its last step stored.
_MIXED_STATE = """
sub start(b in 0..2, c in 0..8) -> z:
  z = load S[b, c]
sub walk(t in 0..4, b in 0..2, c in 0..8) -> v seed start[S]:
  for k in 0..8:
    old = recur(t - 1, b, k)
    w = load W[c, k]
    p = old * w
    s <- add(s, p) over k
  x = load X[t, b, c]
  v = s + x
for b in 0..2:
  for c in 0..8:
    v = call walk[W, X, S](3, b, c)
    out[b, c] = v
"""


@pytest.mark.parametrize(
    ("beside", "shape"),
    [
        ("for i in 0..5:\n  for j in 0..7:\n    y = load Y[i, j]\n    e = exp(y)\n    two[i, j] = e", (5, 7)),
        ("for a in 0..2:\n  for j in 0..7:\n    y = load Y[a, j]\n    e = exp(y)\n    two[a, j] = e", (2, 7)),
        ("for a in 0..2:\n  for d in 0..8:\n    u = call walk[W, X, S](3, 1 - a, 7 - d)\n    e = exp(u)\n    two[d, a] = e", (8, 2)),
    ],
    ids=["another computation", "the batch alone", "the state turned round"],
)
def test_a_kernel_whose_nests_share_no_loop_with_its_state_lifts_and_compiles(beside: str, shape: tuple[int, ...]) -> None:
    """The normal form leaves a nest apart where it shares no loop of the state's cells. The lift parts the outputs or
    cuts the steps out where that leaves no grid, and what it makes computes what the kernel does."""
    rng = np.random.default_rng(0)
    shapes = {"S": (2, 8), "W": (8, 8), "X": (4, 2, 8), "Y": shape}
    given = {name: (rng.standard_normal(held) * 0.3).astype(np.float32) for name, held in shapes.items()}
    body, outputs = parse_body(_MIXED_STATE + beside), {"out": (2, 8), "two": shape}

    def graph() -> Graph:
        made = Graph()
        for name, held in shapes.items():
            made.add_node(op=InputOp(), inputs=[], output=Tensor(name, held, F32), node_id=name)
        stored = tuple(Tensor(name, held, F32) for name, held in outputs.items())
        made.add_node(op=LoopOp(body=normalize_body(body)), inputs=list(shapes), outputs=stored, node_id="out")
        made.inputs, made.outputs = list(shapes), list(outputs)
        return made

    got = _run(Pipeline.build(["tile/lift"]).run(graph()), given)
    for name, want in zip(outputs, execute_loop_op_cpp(LoopOp(body=body), given, outputs), strict=True):
        np.testing.assert_allclose(got[name].reshape(outputs[name]), np.asarray(want).reshape(outputs[name]), rtol=1e-5)
    for decide in (uncut(), None):
        _, kernels = compile_with_kernels(graph(), decide=decide, ctx=Context.from_target((8, 9)))
        assert kernels


@pytest.mark.parametrize(("at", "reached"), [("t", (1, 0)), ("t + 1", (1, 1)), ("4 * t + j", (4, 0))])
def test_a_buffer_stored_over_a_symbolic_extent_reaches_its_last_cell(at: str, reached: tuple[int, int]) -> None:
    """The node owns a buffer of as many cells as the kernel's stores reach, whatever the extent is."""
    read = at.replace("j", "k")
    kernel = LoopOp(
        body=parse_body(
            f"""
for t in 0..n:
  for j in 0..4:
    x = load X[t, j]
    e = exp(x)
    own[{at}] = e
  for j in 0..4:
    for k in 0..4:
      y = load own[{read}]
      w = load W[j, k]
      p = y * w
      a <- add(a, p) over k
    out[t, j] = a
"""
        )
    )
    (port,) = state_ports(lift_loop_op(kernel), "kernel")
    (cells,) = port.shape
    for n in (1, 3, 8):
        assert cells.expression.eval({"n": n}) == reached[0] * n + reached[1]


def test_a_buffer_stored_at_the_digits_of_a_coordinate_has_a_slot_for_each() -> None:
    """One loop that walks two stores at its digits: the node owns the quotients by the remainders."""
    kernel = LoopOp(
        body=parse_body(
            """
for p in 0..90:
  x = load X[p]
  e = exp(x)
  own[p / 48, p % 48] = e
for i in 0..2:
  for k in 0..42:
    y = load own[i, k]
    a <- add(a, y) over k
  out[i] = a
"""
        )
    )
    (port,) = state_ports(lift_loop_op(kernel), "kernel")
    assert tuple(cells.as_static() for cells in port.shape) == (2, 48)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, mask-clamp): a step under a mask keeps the clamp of its mask in every index (`c ? b : "
        "0`; the writer does not use the select's test), so own_cells sees no cell of the block's own and shared "
        "memory for a state, or a value to keep, is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_kernel_that_keeps_every_value_that_reads_a_recurrence_matches_eager_on_the_gpu() -> None:
    pins, buffers = _every_value_held()
    _, kernel = _steps_on_the_gpu(_ONE_CHUNK, pins, ("q", "k", "v", "g", "beta"))
    assert len(_held(kernel)) == buffers


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, key-lost-match): the traced chunk rule and the one written by hand, equal to PyTorch "
        "both: one computation, two keys"
    ),
)
@pytest.mark.parametrize(("chunk", "tokens"), [(4, 32), (8, 32), (64, 256)])
def test_the_traced_chunk_rule_is_the_body_written_by_hand(chunk: int, tokens: int) -> None:
    """The kernel the model's own chunk rule fuses into has the key of the rule written by hand, at a small chunk and
    at the size the model runs. The trace unrolls every chunk and every row of a chunk; the hand text holds neither
    loop twice."""
    code = _GATED_DELTA_RULE.replace("chunk_size=4", f"chunk_size={chunk}").replace("16, 2", f"{tokens}, 2")
    graph, _, _ = graph_from_code(code)
    (rolled,) = _kernels(Pipeline.build(LOOP_PASSES).run(graph))
    (output,) = rolled.outputs
    hand = parse_body(by_hand(chunk, tokens // chunk)).rename_buffers({"out": output})
    assert key(rolled.body) == key(hand)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kernel of its steps, or its own buffer, is not offered; main offers it"
    ),
)
def test_the_rolled_kernel_lowers_to_one_launch_per_step() -> None:
    """Cut out, the recurrence is the kernel of its own steps, launched once a step. Its serial axis reaches the CUDA
    op as a runtime ``int`` and a launch count; the body holds no loop over it, and reads the slot the step before
    stored behind the guard, the seed ahead of the first step."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, _ = graph_from_code(_delta())
    _, steps = launched(_lifted(graph_from_code(_delta())[0]))
    with pinned_knobs(steps):
        lowered, kernels = compile_with_kernels(graph, ctx=Context.from_target((9, 0)))

    ((node_id, step),) = ((node_id, node.op) for node_id, node in lowered.nodes.items() if isinstance(node.op, CudaOp) and node.op.serial)
    ((axis, launches),) = step.serial
    assert launches == 3 and axis in step.runtime_args
    assert not [loop for loop in statements(kernels[node_id], Loop) if loop.axis.name == axis]
    assert axis in text(kernels[node_id]), "the body reads the step it runs"
    assert f"when 0 < {axis}" in text(kernels[node_id])  # the comparison in its canonical form


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_rolled_kernel_matches_eager_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_delta(cat=True))
    rng = np.random.default_rng(0)
    arrays = {name: (rng.standard_normal((2, 16) if name == "g" else (2, 16, 8)) * 0.5).astype(np.float32) for name in ("q", "k", "v", "g")}

    # The schedule is the prior's, and the numbers are held to f32: fast math off, since under it a pick may keep
    # the state in registers behind an atom that reads ten bits of each operand.
    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(CUDA_PASSES).run(graph), arrays)

    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))).numpy()
    (out,) = result.outputs.values()
    np.testing.assert_allclose(np.asarray(out).reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)


def _cases() -> dict[str, str]:
    """The programs of this file, each a case of what the roll takes or leaves, by name."""
    offset = _delta().replace("S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc", "S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc + 1e-3")
    apart = (
        _delta()
        .replace("def forward(self, q, k, v, g):", "def forward(self, q, k, v, g, h):")
        .replace("gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]", "gc = (g if c % 2 == 0 else h)[:, c*C:(c+1)*C].sum(1)[:, None, None]")
        .replace("torch.randn(2, 16))", "torch.randn(2, 16), torch.randn(2, 16))")
    )
    return {
        "four chunks": _delta(),
        "three chunks": _delta(2, 12, 8, 4),
        "a fill": _delta(1, 6, 4, 2).replace("torch.zeros(B, D, D, dtype=q.dtype)", "torch.ones(B, D, D, dtype=q.dtype)"),
        "a float offset": offset,
        "alternating steps": _SINKHORN.format(iters=4, n=2, r=3, c=3),
        "steps that grow": _PREFIX.format(t=6, d=4),
        "forward substitution": _INVERSE.format(n=8),
        "a recurrence in a step": _NESTED.format(t=32, d=8, chunk=8),
        "the gated delta rule": _GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", "32, 2"),
        "a half-precision state": _HALF,
        "an integer count": _COUNT,
        "no cell read twice": "x=torch.randn(8);torch.tanh(torch.tanh(torch.tanh(torch.tanh(x))))",
        "another tensor every other step": apart,
    }


_FORMS = """
import hashlib
from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from tests.compiler.passes.test_roll_recurrence import _cases
for name, code in _cases().items():
    graph, _, _ = graph_from_code(code)
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    forms = sorted(hashlib.sha1(str(node.op.body).encode()).hexdigest() for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    print(name, *forms)
"""


def test_every_case_is_the_same_kernels_under_five_hash_seeds(tmp_path) -> None:
    """The form reads no order a hash gives: each program of this file fuses into the same kernels, by their text,
    in five interpreters with five hash seeds."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    def forms(seed: int):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "CUDA_VISIBLE_DEVICES": "", "EMMY_TUNE_DB": str(tmp_path / f"{seed}.db")}
        return subprocess.Popen([sys.executable, "-c", _FORMS], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    seen = set()
    for running in [forms(seed) for seed in range(1, 6)]:
        out, err = running.communicate(timeout=600)
        assert running.returncode == 0, err[-800:]
        assert len(out.splitlines()) == len(_cases())
        seen.add(out)
    assert len(seen) == 1, "\n---\n".join(sorted(seen))
