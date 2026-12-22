"""A state bound at a call: two recurrences that share their step, and a fold bound to the state of each."""

from __future__ import annotations

import numpy as np
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions, recurrences
from emmy.compiler.ir.stmt import Call
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams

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


def _kernel(graph, *passes: str):
    """The one kernel of ``graph`` after loop fusion and ``passes``."""
    fused = Pipeline.build([*LOOP_PASSES, *passes]).run(graph)
    (kernel,) = [node for node in fused.nodes.values() if isinstance(node.op, (LoopOp, TileOp))]
    return kernel


def test_two_recurrences_of_one_step_share_it(run_graph) -> None:
    """Two walks whose steps are one step are two recurrences that call one value of a step, each bound to its own
    state, and the fold of the last state of each against one weight is one subroutine bound to each. The host runner
    and the lifted kernel, cut at every seam, compute what PyTorch does."""
    graph, _, (module, example, _) = graph_from_code(_TWO)
    body = _kernel(graph).op.body
    walks = recurrences(body)
    assert len(walks) == 2, str(body)
    steps = [[target for target in definitions(walk.body) if target.open] for walk in walks]
    assert steps[0] and steps[0] == steps[1], str(body)
    folds = [stmt.target for stmt in body.iter() if isinstance(stmt, Call) and stmt.target not in walks]
    assert len(set(folds)) == 2 and len({fold.name for fold in folds}) == 1, str(body)
    assert [recurrences(fold.body) for fold in folds] in ([(walks[0],), (walks[1],)], [(walks[1],), (walks[0],)]), str(body)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("x", "y", "w"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    np.testing.assert_allclose(got, exact.numpy(), rtol=2e-4, atol=1e-5)


def test_a_fold_bound_to_two_states_is_two_seams_of_one_name() -> None:
    """The two folds are one subroutine, so one name, and a cut takes either: each is a seam of its own, numbered by
    the recurrence whose state it reads."""
    graph, _, _ = graph_from_code(_TWO)
    tile = _kernel(graph, "tile/lift").op
    spelled = [seam.spelling for seam in cuttable_seams(tile) if seam.target is not None and not seam.target.seed]
    numbered = sorted(spelling for spelling in spelled if spelling[-2:] in (".1", ".2"))
    assert len(numbered) == 2 and numbered[0][:-2] == numbered[1][:-2], spelled
