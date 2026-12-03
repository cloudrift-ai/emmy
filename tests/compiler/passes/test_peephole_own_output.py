"""A kernel-lowering peephole applied again to the kernel it just rewrote changes nothing.

The peepholes once stamped a knob on the kernel and skipped a kernel that carried it. Nothing is stamped now: a rule
skips a kernel it would not change, and this holds each one to that on its own output, on kernels realization corpus
cases lower. The interleave rule is left out: one walk is not its fixpoint, and its docstring says why."""

from unittest import mock

import pytest

from emmy.compiler.pipeline import Pipeline, RuleSkipped
from emmy.compiler.pipeline.strategy import PipelineStrategy
from tests.compiler.realization.helpers import CASES_DIR, load_case, lowered

#: Each rule, and the corpus cases it is held on: cases it rewrites, the quickest to lower.
CASES = {
    "050_vectorize_loads": ("reduce/combine-amax-ilp.json", "matmul/f32-computed-stat-coop-t-columns-sm70.json"),
    "080_vectorize_stores": ("matmul/f32-scalar-composite-fn4.json", "qwen3emb/matmul-add-downproj-s32.json"),
    # The one case the guard rewrites, at twenty seconds; ``test_guard_reductions`` holds its two shapes in small bodies.
    "090_guard_reductions": ("fused/gdn-conv-cut-inside-contraction.json",),
    "096_pair_ldmatrix_loads": ("matmul/f16-mma-parity-m256-tma.json", "matmul/f16-volta-warp-mma-sm70.json"),
    "119_vectorize_copies": ("scan/f32-cumsum-row.json", "reduce/cross-cta-sum-kernel.json"),
}


class _AppliedTwice(PipelineStrategy):
    """Applies ``rule`` again to each kernel it rewrites, and keeps the kernels the second application changes."""

    def __init__(self, rule: str) -> None:
        self.rule = rule
        self.fired = 0
        self.changed_again: list[str] = []

    def on_rebind(self, e) -> None:
        if e.match.rule.name != self.rule:
            return
        self.fired += 1
        try:
            e.match.rule.rewrite(root=e.node)
        except RuleSkipped:
            return
        self.changed_again.append(e.node.op.name)


@pytest.mark.parametrize(("rule", "case"), [(rule, case) for rule, cases in CASES.items() for case in cases])
def test_a_peephole_skips_its_own_output(rule: str, case: str) -> None:
    check = _AppliedTwice(rule)
    build = Pipeline.build.__func__
    with mock.patch.object(Pipeline, "build", classmethod(lambda cls, passes, **kw: build(cls, passes, **kw).with_strategies(check))):
        loaded = load_case(CASES_DIR / case)
        lowered(loaded, loaded.context())
    assert check.fired, f"{rule} rewrites no kernel of {case}: the case no longer holds the rule to anything"
    assert not check.changed_again, f"{rule} changes its own output on {check.changed_again}"
