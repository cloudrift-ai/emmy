"""Kernel lowering's rewrites run in a pass no rule splices in, so each visits a kernel once, in order.

A splice restarts its pass's scan, and every rule after it would visit each kernel of the program again: a rewrite
that skipped a kernel early would then rewrite the body a later rule left (the load interleave, an unrolled loop).
The rules that can splice — materialization and the shared carry, through a fragment that drops the ports nothing
reads — run in ``lowering/materialize`` ahead of ``lowering/kernel``, which declares that it takes none: a splice
there raises."""

from dataclasses import replace

import pytest

from emmy.compiler.context import Context
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs
from emmy.compiler.pipeline.strategy import PipelineStrategy
from tests.compiler.passes.test_shared_carry import _PINS, _graph


class _Splices(PipelineStrategy):
    """The pass of every splice of a run."""

    def __init__(self) -> None:
        self.passes: list[str] = []

    def on_splice(self, e) -> None:
        self.passes.append(e.pass_name)


def test_a_kernel_splices_in_materialization_and_never_in_the_rewrites():
    splices = _Splices()
    # The scan keeps its last state alone, in shared memory: the per-step state is a port nothing reads, and the shared
    # carry drops it through a fragment.
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
        Pipeline.build(CUDA_PASSES).with_strategies(splices).run(_graph(last=True), ctx=Context.from_target((7, 0)))
    assert "lowering/materialize" in splices.passes
    assert "lowering/kernel" not in splices.passes


def test_the_rewrite_pass_takes_no_splice_and_a_splice_there_raises():
    pipeline = Pipeline.build(CUDA_PASSES)
    assert [p.splices for p in pipeline.passes if p.name.startswith("lowering/")] == [True, False, True]
    # The shared carry's splice, in a pass declared to take none.
    passes = [replace(p, splices=False) if p.name == "lowering/materialize" else p for p in pipeline.passes]
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}), pytest.raises(RuntimeError, match="lowering/materialize takes no splice"):
        replace(pipeline, passes=passes).run(_graph(last=True), ctx=Context.from_target((7, 0)))
