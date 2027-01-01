"""A kernel that runs the steps of a recurrence itself: how a stored one is read back, what it lowers to with no schedule,
which cells of its state the step says are rows, and how two states of one content run in one kernel."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._row import one_step
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams
from tests.compiler.helpers import requires_cuda
from tests.compiler.ir.test_carried_state import _batched_graph, _graph, _inputs, _reference

STEPS = 8


def test_a_stored_carried_kernel_relifts_with_one_state_port() -> None:
    """A golden stores the lifted node's state port beside its public output. Replaying that
    body must reuse the port, preserving the kernel's identity and output interface."""
    from emmy.compiler.pipeline.search.golden.restamp import definition  # noqa: PLC0415

    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph(steps=STEPS))
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    stored = definition(node.op.with_io(lifted, node))
    replayed = Pipeline.build(["tile/lift"], select=["lift"]).run(stored.program({}))
    (fresh,) = (n for n in replayed.nodes.values() if isinstance(n.op, TileOp))
    assert len(fresh.outputs) == len(node.outputs) == 2
    assert fresh.op.with_io(replayed, fresh).identity_key(with_io=True) == stored.exact_identity


def test_an_unscheduled_walk_runs_its_steps_in_one_launch() -> None:
    """With no schedule, the walk lowers as the lift holds it: one launch that runs every step itself, the state in
    a buffer of the kernel's own, the port a classic schedule keeps it in too."""
    from emmy.compiler.ir.cuda import CudaOp  # noqa: PLC0415

    graph = Pipeline.build(["tile/lift", "lowering/materialize", "lowering/kernel", "lowering/cuda"]).run(_graph(steps=STEPS))
    (node,) = (node for node in graph.nodes.values() if isinstance(node.op, CudaOp))
    op = node.op
    assert not op.serial and len(op.own_buffers) == 1 and op.own_buffers[0] in {tensor.name for tensor in node.outputs}
    # The kernel takes no local memory.
    assert ".local" not in op.kernel_source


def test_a_step_that_treats_two_cells_of_its_state_alike_names_no_row() -> None:
    """One map shared by every row of a batch reads neither the batch nor the column, so the step does not say which
    of the two is the row of its state's matrix. Nothing reads that off where a cell stands:
    register fragments do not hold the state."""
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_batched_graph(steps=STEPS))
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    step = one_step(node.op)
    roles = step.state_roles
    assert len(roles.mixed) == 1 and len(roles.rows) == 2 and not roles.batch
    assert step.resident_state is None


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_an_unmapped_carried_kernel_matches_the_sequential_walk_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    graph = Pipeline.build(["tile/lift", "lowering/materialize", "lowering/kernel", "lowering/cuda"]).run(_graph(steps=STEPS))
    arrays = _inputs(steps=STEPS)
    result, _ = run_program(graph, arrays)
    want = _reference(arrays)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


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
