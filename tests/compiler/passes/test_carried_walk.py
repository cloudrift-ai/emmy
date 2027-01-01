"""A kernel that runs the steps of a recurrence itself: how a stored one is read back, what it lowers to with no schedule,
and which cells of its state the step says are rows."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._row import one_step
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
