"""The serving lane's evidence is its golden alone, whatever other tests import into the session's tune DB (CPU-only)."""

from __future__ import annotations

from emmy import config
from tests.serving import helpers

#: A stored program of the lane that is one step of a Gated DeltaNet layer's state.
GDN_PROGRAM = 36


def test_the_lane_picks_from_a_tune_db_no_other_worker_imports_into(monkeypatch):
    """Every xdist worker shares the session's tune DB, and a compile importing another golden scope (the set of
    golden files it reads evidence from) deletes the lane's golden rows there; the lane's compiles pick from a file of
    this process's own, and the session's DB is back once ``evidence_scope`` exits."""
    monkeypatch.setattr(helpers, "golden_path", lambda compute_capability=None: helpers.GOLDENS / "serving_sm120.golden.json")
    session = config.tune_db_path()
    with helpers.evidence_scope():
        lane = config.tune_db_path()
    assert lane != session and lane.parent != session.parent
    assert config.tune_db_path() == session
    with helpers.evidence_scope():
        assert config.tune_db_path() == lane


def test_the_regen_cuts_a_gated_deltanet_program_by_rule():
    """The cut the regen pins on a Gated DeltaNet program names places the program's kernels offer, and leaves each
    repeated sum and each output a kernel of its own. A pin the compiler does not take would stop the regen on a card."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.knob import pinned_kernel
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    program = GoldenFile.load(helpers.GOLDENS / "serving_sm120.golden.json").program(GDN_PROGRAM)
    pins = helpers.whole_cut(program)
    run = Run(pipeline=Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]), ctx=Context.from_target((12, 0)))
    with pinned_knobs(pins):
        cut, _ = run.resolve(program, lambda fork: next(fork.leaves()))  # a piece takes its first offer: it stays whole
    kernels = {node.op.with_io(cut, node).name for node in cut.nodes.values() if isinstance(node.op, TileOp)}
    assert len(kernels) > 1 and not kernels & {pinned_kernel(pin) for pin in pins}
