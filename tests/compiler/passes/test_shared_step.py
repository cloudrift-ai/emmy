"""Two recurrences whose steps are one step: they share it as one value of a step."""

from __future__ import annotations

import numpy as np
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions, recurrences
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline

_TWO = """
import torch, torch.nn as nn
class Two(nn.Module):
    # two walks of three steps from two starts, each step a row divided by its sum; the output folds the last state
    # of each against one weight
    def forward(self, x, y, w):
        for _ in range(3):
            x = x / x.sum(-1, keepdim=True)
            y = y / y.sum(-1, keepdim=True)
        return (x @ w) * (y @ w)
m = Two()
m(torch.rand(4, 8) + 0.5, torch.rand(4, 8) + 0.5, torch.randn(8, 6))
"""


def test_two_recurrences_of_one_step_share_it(run_graph) -> None:
    """Two walks whose steps are one step are two recurrences that call one value of a step, each from its own step,
    and the kernel computes what PyTorch does on the host runner and lifted: both read it with the steps written out,
    where the step is back in each recurrence."""
    graph, _, (module, example, _) = graph_from_code(_TWO)
    (kernel,) = [node for node in Pipeline.build(LOOP_PASSES).run(graph).nodes.values() if isinstance(node.op, LoopOp)]
    body = kernel.op.body
    walks = recurrences(body)
    assert len(walks) == 2, str(body)
    steps = [[target for target in definitions(walk.body) if target.open] for walk in walks]
    assert len(steps[0]) == 1 and steps[0] == steps[1], str(body)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("x", "y", "w"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    np.testing.assert_allclose(got, exact.numpy(), rtol=2e-4, atol=1e-5)
