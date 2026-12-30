"""Each recurrence is one Tile kernel, a loop of its term over a buffer of its own, with two realizations the
schedule chooses between: the kernel launched once a step, and its steps run inside one launch. Both compute what the
program does, on the card, for the chunk rule at one and at four chunks, the triangular solve and the delta rule."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, requires_cuda, state_pins, uncut
from tests.compiler.passes.test_roll_recurrence import _GATED_DELTA_RULE, _INVERSE, _ONE_CHUNK, _delta, _inputs

_CASES = {
    "one chunk": (_ONE_CHUNK, ("q", "k", "v", "g", "beta")),
    "four chunks": (_GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", "32, 2"), ("q", "k", "v", "g", "beta")),
    "solve": (_INVERSE.format(n=16), ("a",)),
    "delta rule": (_delta(cat=True), ("q", "k", "v", "g")),
}

#: Each state in global memory, and no reduction split across the steps (a walk, which leaves no state): a kernel
#: whose steps are its outermost loop is launched once a step.
_LAUNCHED = ({"FAST_MATH": False, "REDUCE": "", "STAGE": ""}, {"STAGE": "serial"})
#: Each state in shared memory, the steps of the whole kernel run inside one launch.
_ONE_LAUNCH = ({"FAST_MATH": False, "WORK": "t32"}, {"STAGE": "d1/smem"})


def _compiled(code: str, pins: tuple[dict, dict], **kwargs):
    graph, _, (module, _, _) = graph_from_code(code)
    common, at_states = pins
    with pinned_knobs({**common, **state_pins(graph, at_states, pins=common)}):
        compiled, _ = compile_with_kernels(graph, **kwargs)
    return graph, module, compiled


def _matches_eager(graph, module, compiled, inputs: tuple[str, ...]) -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    arrays = _inputs(graph)
    result, _ = run_program(compiled, arrays)
    reference = module(*(torch.from_numpy(arrays[name]) for name in inputs))
    for got, want in zip(result.outputs.values(), reference if isinstance(reference, tuple) else (reference,), strict=True):
        np.testing.assert_allclose(np.asarray(got).reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-4)


def _launches(compiled) -> list[tuple]:
    return [node.op.serial for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]


@pytest.mark.known_gap(
    "delta rule",
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a launch a step is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("case", list(_CASES))
def test_a_recurrence_launched_once_a_step_matches_eager_on_the_gpu(case: str) -> None:
    code, inputs = _CASES[case]
    graph, module, compiled = _compiled(code, _LAUNCHED)
    assert any(_launches(compiled)), "a kernel is launched once a step"
    _matches_eager(graph, module, compiled, inputs)


@pytest.mark.known_gap(
    "four chunks",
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
@pytest.mark.parametrize("case", list(_CASES))
def test_a_recurrence_whose_steps_run_inside_one_launch_matches_eager_on_the_gpu(case: str) -> None:
    code, inputs = _CASES[case]
    graph, module, compiled = _compiled(code, _ONE_LAUNCH, decide=uncut())
    assert not any(_launches(compiled)), "every kernel runs its steps inside one launch"
    _matches_eager(graph, module, compiled, inputs)
