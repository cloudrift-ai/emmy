"""``tile/cut/030_cut`` on a kernel that runs a state's steps: a subroutine that reads no state is a seam.

The lift holds every recurrence as a loop of the term, its state a buffer of the kernel's own. A kernel can also be
launched once a step where it is the kernel of that state's steps (``_row.one_step``): what the cut of a recurrence
leaves, or a kernel whose one loop reads the state back. Uncut, a recurrence's steps are a loop of the kernel that
reads it (``test_steps_in_a_launch.py``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.stmt import Write
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._row import one_step
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, launched_walk, requires_cuda

_WALK = """
import torch, torch.nn as nn
class Walk(nn.Module):
    # a state walked over four chunks; a step multiplies it by the chunk's Gram matrix and adds a product of the
    # chunk's keys and values: neither product reads the state
    def forward(self, k, v, state):
        for c in range(4):
            kc, vc = k[:, c*4:(c+1)*4], v[:, c*4:(c+1)*4]
            state = state + (kc.transpose(1, 2) @ kc) @ state + kc.transpose(1, 2) @ vc
        return state
m = Walk()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8))
"""
_NAMES = ("k", "v", "state")


def _tiles(graph) -> list:
    return [node for node in graph.nodes.values() if isinstance(node.op, TileOp) and node.op.op is not None]


def _walk(graph):
    """The kernel of the state's steps and its seams, with the pin that makes it: the state is read at its last
    step alone, so the lift holds it as a loop of one kernel, and cut out it is the kernel of its own steps, which
    can be launched once a step."""
    walk, state = launched_walk(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))
    return walk, cuttable_seams(walk.op), state


def _state_seams(tile: TileOp) -> list:
    return [seam for seam in cuttable_seams(tile) if seam.target is not None and seam.target.seed is not None]


def _cuts(walk, seams) -> dict[str, str]:
    """The pins that cut every seam of ``walk``, each named on its kernel."""
    sites = (seam.spelling.partition("@")[2] for seam in seams)
    return {f"PLACE@{walk.op.name}" + (f"/{site}" if site else ""): "cut" for site in sites}


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
def test_the_lift_stores_every_step_ahead_of_what_reads_the_last_one() -> None:
    """The state's start and the output share the loop over its cells, and the steps stand between the two: the loop
    runs once ahead of the steps and once after them."""
    (walk,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph_from_code(_WALK)[0]))
    start, step, output = (stmt.output for stmt in walk.op.stored_body.iter() if isinstance(stmt, Write))
    assert start == step != output


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
def test_a_subroutine_that_reads_no_state_is_a_seam_of_the_kernel_of_its_steps() -> None:
    """The two products of the chunk's own operands are the same at whichever step reads them, so each is a seam.
    The product with the state runs inside the step, after the step before it, and is none."""
    walk, seams, _ = _walk(graph_from_code(_WALK)[0])
    assert len(seams) == 2 and not any(
        target.seed is not None for seam in seams for target in (seam.target, *definitions(seam.target.body))
    )
    steps = one_step(walk.op).place.serial[0].extent
    assert all(steps in [axis.extent for axis in seam.target.axes] for seam in seams), "each reads its chunk by the step"


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
def test_a_cut_computes_the_subroutine_ahead_of_the_loop_for_every_step() -> None:
    """The kernel of a subroutine that reads no state has no buffer of its own and no step to launch: it computes
    every step's cells ahead, the step a coordinate of its workspace. The kernel that keeps the state reads them back,
    and keeps the buffer the state starts from among its inputs."""
    graph = graph_from_code(_WALK)[0]
    walk, seams, state = _walk(graph)
    (seed,) = (buffer for spec in one_step(walk.op).states for buffer in spec.seed.buffers)
    with pinned_knobs({**state, **_cuts(walk, seams)}):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph)
    (keeps,) = (node for node in _tiles(cut) if one_step(node.op) is not None)
    step = one_step(keeps.op)
    steps = step.place.serial[0].extent.as_static()
    workspaces = [name for name in keeps.inputs if isinstance(cut.producer(name).op, TileOp)]
    assert len(workspaces) == 2 and all(cut.buffer(name).shape[0].as_static() == steps for name in workspaces)
    ahead = [cut.producer(name).op for name in workspaces]
    assert not any(tile.own_buffers or one_step(tile) is not None for tile in ahead)
    assert seed in keeps.inputs and not cuttable_seams(keeps.op), "what is left of the step reads the state"
    (state,) = step.states
    (port,) = (tensor for tensor in keeps.outputs if tensor.name not in {spec.write.output for spec in keeps.op.output_specs})
    cells = [step.axis_of(cell.name).extent for cell in state.write.index[1:]]
    assert list(port.shape[1:]) == cells, "the state's buffer is laid out as the kernel that keeps the state stores it"
    assert port.shape[0].as_static() == steps + 1, "the seed in its first slot, each step in the slot after it"


def _held(got, want: torch.Tensor) -> None:
    want = want.double().numpy()
    error = np.asarray(got).reshape(want.shape) - want
    assert float(np.sqrt(np.mean(error**2))) < 1e-4 * float(np.sqrt(np.mean(want**2)))


def test_the_walk_matches_eager_on_every_backend(run_graph) -> None:
    graph, _, (module, example, _) = graph_from_code(_WALK)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    (got,) = run_graph(graph, {name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)}).values()
    _held(got, exact)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_cut_kernels_match_eager_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    graph, _, (module, example, _) = graph_from_code(_WALK)
    walk, seams, state = _walk(graph)
    # No split across the sequence, which would part the walk itself into kernels of its own.
    state = {**state, "REDUCE": "", "FAST_MATH": "off"}
    with pinned_knobs({**state, f"PLACE@{walk.op.name}": "fuse"}):
        _, fused = compile_with_kernels(graph)
    with pinned_knobs({**state, **_cuts(walk, seams)}):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == len(fused) + 1, "the two subroutines are one kernel ahead of the walk"
    result, _ = CudaBackend().run(compiled, input_data={name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)})
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    (got,) = result.outputs.values()
    _held(got, exact)


_READ_BACK = """
import torch, torch.nn as nn
class ReadBack(nn.Module):
    # four chunks of four rows, the chunk a dimension of its own; a chunk's output reads the state the chunk before
    # left, as a matrix and as its transpose, and no output holds the state. Nothing reads the state the last chunk
    # leaves, so the state has three steps
    def forward(self, q, k, state):
        q, k = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            outs.append(q[:, c] @ state + q[:, c] @ state.transpose(1, 2))
            state = state + k[:, c].transpose(1, 2) @ (k[:, c] @ state)
        return torch.stack(outs, 1)
m = ReadBack()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8))
"""
_READ_BACK_NAMES = ("q", "k", "state")


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
def test_a_state_read_only_steps_back_runs_in_the_loop_that_reads_it() -> None:
    """The output reads the state a step back at two cells, and no call of the state stands at a step of its own. The
    kernel runs the state all the same: its step runs in the loop the output reads it back along, after the output,
    so the lift holds one kernel, and launched once a step its serial axis is the output's steps. The loop runs one
    step more than the state has, since nothing reads the last one."""
    from emmy.compiler.ir.loop import LoopOp  # noqa: PLC0415
    from emmy.compiler.ir.loop.assembly import recurrences  # noqa: PLC0415
    from emmy.compiler.ir.stmt import written_out  # noqa: PLC0415

    graph = graph_from_code(_READ_BACK)[0]
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    (kernel,) = (node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    body = written_out(kernel.body)
    (state,) = recurrences(body)
    (walk,) = _tiles(Pipeline.build(["tile/lift"]).run(fused))
    (steps,) = one_step(walk.op).place.serial
    assert steps.extent.as_static() == 4 and state.axes[0].extent.as_static() == 3


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
def test_a_state_read_only_steps_back_is_a_seam_and_cut_out_it_is_the_kernel_of_its_own_steps() -> None:
    """No output holds such a state, so keeping it in the kernel that reads it is a choice: the state is a seam.
    Cut, it is a kernel of its own that stores every step in a workspace, the kernel that stores the output has no
    step to launch and reads that workspace, and no port of the state is left on it."""
    graph = graph_from_code(_READ_BACK)[0]
    (walk,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))
    (seam,) = _state_seams(walk.op)
    with pinned_knobs({f"PLACE@{walk.op.name}/{seam.spelling.partition('@')[2]}": "cut", "PLACE": "fuse"}):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph)
    (keeps,) = (node for node in _tiles(cut) if one_step(node.op) is not None)
    (reads,) = (node for node in _tiles(cut) if one_step(node.op) is None)
    assert not reads.op.own_buffers
    (workspace,) = (tensor for tensor in keeps.outputs if tensor.name in reads.inputs)
    assert workspace.name in reads.inputs and sorted(dim.as_static() for dim in workspace.shape) == [2, 3, 8, 8], "every step is stored"
    assert [tensor.name for tensor in reads.outputs] == list(cut.outputs)


def test_a_state_read_only_steps_back_matches_eager_on_every_backend(run_graph) -> None:
    graph, _, (module, example, _) = graph_from_code(_READ_BACK)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(_READ_BACK_NAMES, example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    _held(got, exact)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step or a seam of the state is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("state", ["kept", "cut"])
def test_a_state_read_only_steps_back_matches_eager_on_the_gpu_kept_and_cut(state: str) -> None:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    graph, _, (module, example, _) = graph_from_code(_READ_BACK)
    (walk,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))
    (seam,) = _state_seams(walk.op)
    placed = {f"PLACE@{walk.op.name}/{seam.spelling.partition('@')[2]}": "cut"} if state == "cut" else {}
    with pinned_knobs({"PLACE": "fuse", **placed, "FAST_MATH": "off"}):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == (2 if state == "cut" else 1)
    result, _ = CudaBackend().run(
        compiled, input_data={name: tensor.numpy() for name, tensor in zip(_READ_BACK_NAMES, example, strict=True)}
    )
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    (got,) = result.outputs.values()
    _held(got, exact)


_TWO_READ_BACK = """
import torch, torch.nn as nn
class TwoReadBack(nn.Module):
    # as ReadBack, with two states the output reads a chunk back, each as a matrix and as its transpose
    def forward(self, q, k, one, two):
        q, k = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            outs.append(q[:, c] @ one + q[:, c] @ one.transpose(1, 2) + q[:, c] @ two + q[:, c] @ two.transpose(1, 2))
            one = one + k[:, c].transpose(1, 2) @ (k[:, c] @ one)
            two = 0.5 * two + k[:, c].transpose(1, 2) @ k[:, c]
        return torch.stack(outs, 1)
m = TwoReadBack()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8), torch.randn(2, 8, 8))
"""


def test_two_states_read_back_along_one_loop_are_one_kernel_and_match_eager(run_graph) -> None:
    """Two states the output reads a step back along one loop: neither takes the other's place."""
    graph, _, (module, example, _) = graph_from_code(_TWO_READ_BACK)
    assert len(_tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))) == 1
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("q", "k", "one", "two"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    _held(got, exact)
