"""``tile/cut/030_cut`` on a value of a step: the kernel keeps it, computed once a step in a buffer of its own."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.stmt import Write
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, kept_seams, owned_by_a_block
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, requires_cuda

_KEPT = """
import torch, torch.nn as nn
class Kept(nn.Module):
    # four chunks of four rows, the chunk a dimension of its own; a chunk's new values read the state the chunk
    # before left, and both the chunk's output and the state's step read them
    def forward(self, q, k, v, state):
        q, k, v = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8), v.reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            new = v[:, c] - k[:, c] @ state
            outs.append(q[:, c] @ state + (q[:, c] @ k[:, c].transpose(1, 2)) @ new)
            state = state + k[:, c].transpose(1, 2) @ new
        return torch.stack(outs, 1)
m = Kept()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8))
"""
_NAMES = ("q", "k", "v", "state")


def _tiles(graph) -> list:
    return [node for node in graph.nodes.values() if isinstance(node.op, TileOp) and node.op.op is not None]


def _walk(graph):
    """The lifted kernel that carries the state."""
    (walk,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))
    return walk


def _keep(walk) -> dict[str, str]:
    """The pins that keep every value of a step of ``walk``."""
    return {seam.spelling: "keep" for seam in kept_seams(walk.op)}


def _held(got, want: torch.Tensor) -> None:
    want = want.double().numpy()
    error = np.asarray(got).reshape(want.shape) - want
    assert float(np.sqrt(np.mean(error**2))) < 1e-4 * float(np.sqrt(np.mean(want**2)))


def test_a_state_steps_over_the_cells_the_loops_around_its_step_loop_do_not_bind() -> None:
    """The batch is a loop around the loop the output reads the state back along, and every read of the state is at
    that loop's batch. So a round of the batch loop runs the step of its own batch alone: the batch is a grid axis
    every store of the kernel rides, the state's too, and the state's step sweeps its two other cells."""
    walk = _walk(graph_from_code(_KEPT)[0])
    (batch,) = walk.op.place.free
    (state,) = walk.op.states
    assert batch.extent.as_static() == 2 and batch.name in {index.name for index in state.write.index}
    assert len(state.sweep) == 2 and batch.name not in {axis.name for axis in state.sweep}


def test_a_value_of_a_step_is_a_seam_the_kernel_keeps_and_no_cut_takes() -> None:
    """The new values read the state a step back, so no kernel of their own can compute them ahead of the steps: they
    are no seam of a cut. They are a seam all the same, with one arm: the kernel keeps them."""
    walk = _walk(graph_from_code(_KEPT)[0])
    (seam,) = kept_seams(walk.op)
    assert seam.spelling.startswith("PLACE@s_")
    assert seam.spelling not in {cut.spelling for cut in cuttable_seams(walk.op)}


def test_the_kernel_that_keeps_a_value_stores_it_once_a_step_ahead_of_what_loads_it() -> None:
    """Kept, the value is computed once a step into a buffer of the kernel's own, and the state's step and the output
    load it. The kernel is a new one with its placement decided, one block owns each cell of the buffer with every
    reader of it, and the term's lowering puts the loop that stores the buffer ahead of the loops that load it: the
    order of the kernel's stores."""
    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs(_keep(_walk(graph))):
        (kept,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph))
    (buffer,) = (tensor.name for tensor in kept.outputs if "__kept_" in tensor.name)
    assert kept.op.carries and kept.op.placement_decided and owned_by_a_block(kept.op, buffer)
    body = kept.op.stored_body
    touched = [stmt for stmt in body.iter() if buffer in (getattr(stmt, "input", None), getattr(stmt, "output", None))]
    stores = [stmt for stmt in touched if isinstance(stmt, Write)]
    assert len(stores) == 1 and touched[0] is stores[0] and len(touched) == 3, "one store, then the output's load and the step's"


def test_a_keep_pin_that_names_no_value_of_this_kernel_leaves_it_fused() -> None:
    """A seam's key is its content's, so a keep pin that names none of this kernel's values of a step addresses
    another kernel: this one computes its value in each reader, and no buffer is added."""
    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs({"PLACE@s_ffffffffffff": "keep"}):
        (fused,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph))
    assert fused.op.carries and not any("__kept_" in tensor.name for tensor in fused.outputs)


def test_a_bare_keep_pin_is_refused_by_name() -> None:
    """``keep`` names its seam: a bare ``PLACE=keep`` says which value of no kernel."""
    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs({"PLACE": "keep"}), pytest.raises(ValueError, match="'keep' at a value"):
        Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph)


def test_a_kept_value_matches_eager_on_every_backend(run_graph) -> None:
    graph, _, (module, example, _) = graph_from_code(_KEPT)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)}
    with pinned_knobs(_keep(_walk(graph))):
        (got,) = run_graph(graph, feed).values()
    _held(got, exact)


def test_a_barrier_stands_between_the_loop_that_stores_a_kept_value_and_the_loop_that_loads_it() -> None:
    """Spread over a block's threads, one thread stores a column of the kept value and another loads it in the
    state's step. A barrier stands between the two loops, and the pass that drops the barriers that fence no shared
    memory keeps it."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.ir.kernel.ir import Sync  # noqa: PLC0415
    from emmy.compiler.ir.stmt import Load  # noqa: PLC0415
    from tests.compiler.helpers import statements  # noqa: PLC0415

    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs({**_keep(_walk(graph)), "WORK": "t32", "FAST_MATH": "off"}):
        _, kernels = compile_with_kernels(graph, ctx=Context.from_target((12, 0)))

    def mark(stmt) -> str:
        if isinstance(stmt, Sync):
            return "sync"
        if isinstance(stmt, Write) and "__kept_" in stmt.output:
            return "store"
        return "load" if isinstance(stmt, Load) and "__kept_" in stmt.input else ""

    marks = [found for stmt in statements(kernels) if (found := mark(stmt))]
    (barrier,) = (at for at, found in enumerate(marks) if found == "sync")
    assert "store" in marks[:barrier] and set(marks[barrier + 1 :]) == {"load"}, "the state's step loads what every thread stored"


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("work", ["", "t32"])
def test_a_kept_value_matches_eager_on_the_gpu(work: str) -> None:
    """One thread to a cell, and spread over a block's threads, where the barrier is what makes it right."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    graph, _, (module, example, _) = graph_from_code(_KEPT)
    with pinned_knobs({**_keep(_walk(graph)), "FAST_MATH": "off", **({"WORK": work} if work else {})}):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    result, _ = CudaBackend().run(compiled, input_data={name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)})
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    (got,) = result.outputs.values()
    _held(got, exact)


_TWO_KEPT = """
import torch, torch.nn as nn
class TwoKept(nn.Module):
    # two states, each as _KEPT's, one output that reads both: one kernel with a value of each state's step
    def forward(self, q, k, v, s, t):
        q, k, v = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8), v.reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            new = v[:, c] - k[:, c] @ s
            other = q[:, c] - v[:, c] @ t
            outs.append(q[:, c] @ s + (q[:, c] @ k[:, c].transpose(1, 2)) @ new + k[:, c] @ t + (k[:, c] @ v[:, c].transpose(1, 2)) @ other)
            s = s + k[:, c].transpose(1, 2) @ new
            t = t + v[:, c].transpose(1, 2) @ other
        return torch.stack(outs, 1)
m = TwoKept()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8), torch.randn(2, 8, 8))
"""


def test_a_recorded_keep_of_several_values_is_offered_again_as_one_arm() -> None:
    """A measured route that keeps several values of one kernel is one decision: the cut pass offers it again as the
    arm that keeps them all, as it offers a measured cut of several seams, so the row that measured it can spell it."""
    from importlib import import_module

    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import Match, Rule
    from emmy.compiler.pipeline.search.pins import composed_routes

    ctx = Context.from_target((12, 0))
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph_from_code(_TWO_KEPT)[0], ctx=ctx, db=None)
    for tile in _tiles(lifted):
        tile.op = tile.op.with_io(lifted, tile)
    node = max(_tiles(lifted), key=lambda tile: len(kept_seams(tile.op)))
    keeps = kept_seams(node.op)
    assert len(keeps) >= 2, [seam.spelling for seam in keeps]
    arm = tuple(sorted((seam.spelling, "keep") for seam in keeps[:2]))
    with composed_routes([(None, arm)]):
        options = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut").rewrite(
            Match(graph=lifted, root_node_id=node.id, rule=Rule(name="test", pattern=[])), node, ctx
        )
    assert dict(arm) in [dict(option.knobs) for option in options]


def test_two_recurrences_of_one_content_over_other_buffers_run_in_one_kernel(run_graph) -> None:
    """Two states that step alike over other buffers are two recurrences of one content, so of one name. The kernel
    that runs both stores each in a state of its own, and the lift reads both back: before, the two states took one
    buffer, and the lift failed reading two stores of it."""
    graph, _, (module, example, _) = graph_from_code(_TWO_KEPT)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("q", "k", "v", "s", "t"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    _held(got, exact)
