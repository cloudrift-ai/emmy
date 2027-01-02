"""A kernel that runs the steps of one recurrence, or of two: the cells its steps are over, and how its seams are read."""

from __future__ import annotations

import numpy as np
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._row import one_step
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams

_ONE_STATE = """
import torch, torch.nn as nn
class OneState(nn.Module):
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
m = OneState()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8))
"""


_TWO_STATES = """
import torch, torch.nn as nn
class TwoStates(nn.Module):
    # two states, each as _ONE_STATE's, one output that reads both: one kernel that runs both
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
m = TwoStates()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8), torch.randn(2, 8, 8))
"""


def _tiles(graph) -> list:
    return [node for node in graph.nodes.values() if isinstance(node.op, TileOp) and node.op.op is not None]


def _walk(graph):
    """The lifted kernel that runs the state's steps."""
    (walk,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))
    return walk


def _held(got, want: torch.Tensor) -> None:
    want = want.double().numpy()
    error = np.asarray(got).reshape(want.shape) - want
    assert float(np.sqrt(np.mean(error**2))) < 1e-4 * float(np.sqrt(np.mean(want**2)))


def test_a_state_steps_over_the_cells_the_loops_around_its_step_loop_do_not_bind() -> None:
    """The batch and the column the step does not mix are loops around the loop the output reads the state back
    along, and every read of the state is at that batch and column. So a round of the two runs the step of its own
    cells alone: both are grid axes every store of the kernel rides, the state's too, and the state's step sweeps the
    cell it mixes. Launched once a step, the kernel shows it: the two are its free axes."""
    step = one_step(_walk(graph_from_code(_ONE_STATE)[0]).op)
    (state,) = step.states
    around = {axis.name for axis in step.place.free}
    assert sorted(axis.extent.as_static() for axis in step.place.free)[0] == 2
    assert len(around) == 2 and around <= {index.name for index in state.write.index if isinstance(index, Var)}
    assert len(state.sweep) == 1 and not around & {axis.name for axis in state.sweep}


def test_the_seams_of_a_kernel_write_its_steps_out_once(monkeypatch) -> None:
    """Every seam is read off the kernel with each value of a step computed where it is read. That reading is the whole
    kernel written again, so it is taken for the kernel and not for each seam: once by the memo of the outlined kernel
    and once for its recurrences."""
    from emmy.compiler.pipeline.passes.tile import _subroutine  # noqa: PLC0415

    walk = _walk(graph_from_code(_ONE_STATE)[0])
    _subroutine._outlined.cache_clear()
    written = []
    whole = _subroutine.steps_written_out
    monkeypatch.setattr(_subroutine, "steps_written_out", lambda body: written.append(body) or whole(body))
    assert len(kernel_seams(walk.op)) > 2
    assert len(written) == 2


def test_two_recurrences_of_one_content_over_other_buffers_run_in_one_kernel(run_graph) -> None:
    """Two states that step alike over other buffers are two recurrences of one content, so of one name. The kernel
    that runs both stores each in a state of its own, and the lift reads both back: before, the two states took one
    buffer, and the lift failed reading two stores of it."""
    graph, _, (module, example, _) = graph_from_code(_TWO_STATES)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("q", "k", "v", "s", "t"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    _held(got, exact)
