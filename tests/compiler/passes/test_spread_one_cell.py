"""A single-cell kernel's free loops are output sweeps: a sweep width (``WORK=t<n>``) shares them over a block."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from emmy import config
from tests.compiler.helpers import requires_cuda


class _CountThenSweep(nn.Module):
    """A sum over one axis broadcast into a store over another: one cell, whose sweep is a free loop."""

    def forward(self, x, y):
        count = torch.ones_like(y).sum(0, keepdim=True)
        return torch.where(x < count, x, count)


def _inputs():
    return torch.tensor([5, 40, 1, 30, 2, 9] * 10 + [0, 0, 0, 0, 7]), torch.zeros(33, dtype=torch.int64)


def _compiled(work: str = "t256"):
    """The module as a single cell at the sweep width ``work`` and a serial reduce, pinned. Which schedule a card's
    own pick takes is not the question here, and an A100's pick hands the sweep to the grid, where nothing is left to
    share."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.trace.torch import trace_module

    with config.strict_evidence_override(False), pinned_knobs({"WORK": work, "REDUCE": ""}):
        return CudaBackend().compile(trace_module(_CountThenSweep(), _inputs()))


def test_a_single_cell_kernel_is_offered_a_sweep_width() -> None:
    """The kernel's one store has a sweep, so the schedule offers it the widths, beside one thread."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.passes.tile._row import kernel_offers
    from emmy.compiler.trace.torch import trace_module

    ctx = Context.from_target((12, 0))
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(trace_module(_CountThenSweep(), _inputs()), ctx=ctx)
    (tile,) = (node.op.with_io(lifted, node) for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    ((_, _, offers),) = kernel_offers(tile, ctx)
    assert {"", "t256", "t32"} <= set(offers["WORK"])


def test_a_sweep_width_shares_the_free_loop_and_keeps_the_reduce_serial() -> None:
    """At ``t256`` the block's threads take the sweep's cells, one each, and every thread folds the reduce itself,
    serially, outside the sweep; no thread is turned away."""
    from emmy.compiler.ir.stmt import Accum, Cond
    from tests.compiler.helpers import recording_kernels, statements, text

    with recording_kernels() as kernels_of:
        compiled = _compiled()
    (kernel,) = kernels_of(compiled).values()
    assert "sweep_co in 0..256" in text(kernel) and "block_threads=256" in text(kernel)
    (cell,) = statements(kernel, Cond)
    assert str(cell.cond) == "sweep_co < 65"
    assert len(statements(kernel, Accum)) == 33 and not any(isinstance(stmt, Accum) for stmt in cell.body.iter())
    assert "thread_idx.x < 1" not in text(kernel)


@requires_cuda
def test_a_kernel_at_a_sweep_width_computes_what_the_module_does() -> None:
    from emmy.compiler.backend.cuda.backend import CudaBackend

    x, y = _inputs()
    for work in ("", "t256"):
        result, _ = CudaBackend().run(_compiled(work), input_data={"x": x.numpy(), "y": y.numpy()})
        (got,) = result.outputs.values()
        np.testing.assert_array_equal(got.reshape(-1), _CountThenSweep()(x, y).numpy())
