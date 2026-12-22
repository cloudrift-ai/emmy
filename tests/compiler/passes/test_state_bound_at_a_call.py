"""A state bound at a call: two recurrences that share their step, and a value bound to the state of each."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions, recurrences
from emmy.compiler.ir.stmt import Call, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams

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
    and the lifted kernel compute what PyTorch does."""
    graph, _, (module, example, _) = graph_from_code(_TWO)
    body = _kernel(graph).op.body
    walks = recurrences(body)
    assert len(walks) == 2, str(body)
    steps = [[target for target in definitions(walk.body) if target.open] for walk in walks]
    assert steps[0] and steps[0] == steps[1], str(body)
    folds = [stmt.target for stmt in body.iter() if isinstance(stmt, Call) and stmt.target not in walks]
    assert len(set(folds)) == 2 and len({fold.name for fold in folds}) == 1, str(body)
    assert sorted(walks.index(walk) for fold in folds for walk in recurrences(fold.body)) == [0, 1], str(body)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("x", "y", "w"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    np.testing.assert_allclose(got, exact.numpy(), rtol=2e-4, atol=1e-5)


_WALK = """\
sub start{name}(j in 0..4) -> z:
  let f32 z = {seed}
sub {name}(c in 0..3, j in 0..4) -> s seed start{name}[]:
  x = recur(c - 1, j)
  s = x * x
"""
_FOLD = """\
  for k in 0..4:
    x{into} = {read}
    w{into} = load W[i, k]
    p{into} = x{into} * w{into}
    {into} <- add({into}, p{into}) over k
"""


def _folds(*reads: str) -> str:
    """The kernel that folds each value of ``reads`` against a row of ``W`` and stores the product of the two."""
    folds = "".join(_FOLD.format(into=into, read=read) for into, read in zip("st", reads, strict=True))
    return f"for i in 0..4:\n{folds}  o = s * t\n  out[i] = o\n"


#: Two recurrences over four cells, each squaring its state three times, and the kernel folds the last state of each
#: against one weight.
_STATES = _WALK.format(name="A", seed=0.5) + _WALK.format(name="B", seed=0.9) + _folds("call A[](2, k)", "call B[](2, k)")
#: It folds the last state of a recurrence, and a row of a buffer, against one weight.
_BESIDE = _WALK.format(name="A", seed=0.5) + _folds("call A[](2, k)", "load X[2, k]")


def _by_hand(text: str) -> Graph:
    """The graph of the one kernel ``text`` spells, over ``W`` and, where it reads one, ``X``."""
    graph = Graph()
    body = parse_body(text)
    inputs = [name for name in ("W", "X") if name in LoopOp(body=body).inputs]
    for name in inputs:
        graph.add_node(InputOp(), [], Tensor(name, (4, 4)), node_id=name)
    graph.add_node(LoopOp(body=body), inputs, Tensor("out", (4,)), node_id="out")
    graph.inputs, graph.outputs = inputs, ["out"]
    return graph


@pytest.mark.parametrize("text", [_STATES, _BESIDE], ids=["two states", "a state and a buffer"])
def test_one_fold_bound_to_a_state_computes_what_it_did(text: str) -> None:
    """One fold bound to the states of two recurrences, or to a state and a buffer, is one subroutine, and the host
    runner computes with it what the kernel written by hand says."""
    pytest.importorskip("cppyy")
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp

    kernel = _kernel(_by_hand(text)).op
    folds = [stmt.target for stmt in kernel.body.iter() if isinstance(stmt, Call)]
    assert len(set(folds)) == 2 and len({fold.name for fold in folds}) == 1, str(kernel.body)
    rng = np.random.default_rng(0)
    feed = {name: rng.uniform(0.1, 1.0, size=(4, 4)).astype(np.float32) for name in kernel.inputs}
    last = {"A": np.full(4, 0.5**8), "B": np.full(4, 0.9**8)}
    rows = [last["A"], last["B"] if text is _STATES else feed["X"][2]]
    want = (feed["W"] @ rows[0]) * (feed["W"] @ rows[1])
    got = execute_loop_op_cpp(kernel, feed, {"out": (4,)})
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_a_fold_bound_to_two_states_is_two_seams_of_one_name() -> None:
    """The two folds are one subroutine, so one name, and each is a seam of its own: numbered by the recurrence whose
    state it reads, since they read the same buffers."""
    tile = _kernel(_by_hand(_STATES), "tile/lift").op
    walks = recurrences(tile.loop.body)
    seams = [seam for seam in kernel_seams(tile) if seam.target is not None]
    folds = {seam.spelling: seam.target for seam in seams if seam.target.seed is None and recurrences(seam.target.body)}
    numbered = sorted(folds)
    assert len(numbered) == 2 and numbered[0][:-2] == numbered[1][:-2], [seam.spelling for seam in seams]
    assert [spelling[-2:] for spelling in numbered] == [".1", ".2"], numbered
    read = [walks.index(recurrences(folds[spelling].body)[0]) for spelling in numbered]
    assert read == sorted(read), f"{numbered} read the recurrences {read}"
