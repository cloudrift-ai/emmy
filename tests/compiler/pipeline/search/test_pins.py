"""``spelled_arm`` — the one reading of a measured row at a kernel-set fork, shared by the deploy's
evidence pick and the golden replay."""

from __future__ import annotations

import pytest

from emmy.compiler.pipeline.fork import DeferredFork
from emmy.compiler.pipeline.search.pins import spelled_arm, unreproducible_pin_flag


@pytest.mark.parametrize("override", ["FAST_EXP", "F16_MMA_F32_ACC", "FP8_MMA", "FAST_DIV", "FAST_SQRT", "FLUSH_TO_ZERO"])
def test_recorded_precision_pins_preserve_the_default_and_overrides(monkeypatch, override):
    from emmy.compiler.pipeline.search.golden import regime_live
    from emmy.compiler.pipeline.search.pins import measured_regime_pins
    from emmy.compiler.pipeline.search.space import PRECISION_KNOBS

    for knob in PRECISION_KNOBS:
        monkeypatch.delenv(knob.env, raising=False)
    assert measured_regime_pins() == {"FAST_MATH": True}
    assert regime_live({"FAST_MATH": True})
    assert not regime_live({"FAST_MATH": False})
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    monkeypatch.setenv(f"EMMY_{override}", "1")
    recorded = measured_regime_pins()
    assert recorded == {"FAST_MATH": False, override: True}
    assert regime_live(recorded)
    assert not regime_live({"FAST_MATH": False})


def test_cold_cache_golden_regime_filters_both_directions(monkeypatch):
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.golden import GoldenFile, regime_context, regime_live
    from emmy.compiler.pipeline.search.pins import measured_regime_pins, pinned_knobs

    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    monkeypatch.setenv("EMMY_COLD_CACHE", "0")
    hot = {"FAST_MATH": False}
    cold = {**hot, "COLD_CACHE": True}
    assert regime_live(hot) and not regime_live(cold)
    with pinned_knobs(cold):
        assert regime_live(cold) and not regime_live(hot)
        assert measured_regime_pins()["COLD_CACHE"] is True
        assert Context.probe().cold_cache
        assert Context.from_target((12, 0)).cold_cache
    document = GoldenFile(gpu_name="NVIDIA GeForce RTX 5090", compute_cap=(12, 0))
    assert regime_context(document, cold).cold_cache
    assert not regime_context(document, hot).cold_cache


def _arm(knobs: dict, *, structural: bool = False) -> DeferredFork:
    return DeferredFork(materialize=lambda: None, knobs=knobs, structural=structural)


def test_a_placement_fork_reads_cut_fuse_and_stale_rows() -> None:
    fuse, cut_a, cut_b = (
        _arm({"PLACE": "fuse"}),
        _arm({"PLACE@s_0123456789ab": "cut"}, structural=True),
        _arm({"PLACE@s_ba9876543210": "cut"}, structural=True),
    )
    options = [fuse, cut_a, cut_b]

    assert spelled_arm(options, {"PLACE@s_ba9876543210": "cut", "WORK": "t8"}) == (cut_b, {"PLACE@s_ba9876543210": "cut"})
    assert spelled_arm(options, {"PLACE": "cut"}) == (cut_a, {"PLACE@s_0123456789ab": "cut"}), "a bare cut is the root-most offered seam"
    assert spelled_arm(options, {"WORK": "t8", "TILE": "f2"}) == (fuse, {"PLACE": "fuse"}), "a schedule row says the kernel ran fused"
    assert spelled_arm(options, {"PLACE@s_0123456789ab": "fuse"}) == (fuse, {"PLACE": "fuse"})
    assert spelled_arm(options, {}) == (fuse, {"PLACE": "fuse"}), "an empty receipt row says the same"
    assert spelled_arm(options, {"PLACE@s_ffffffffffff": "cut"}) is None, "a cut this kernel does not offer decides nothing"


def test_a_placement_fork_reads_the_row_that_keeps_a_value_of_a_step() -> None:
    """A value of a step has one arm, spelled ``keep``. A row that marks it takes that arm, and a bare cut, which
    names the root-most cut, never does."""
    fuse, cut, keep = (
        _arm({"PLACE": "fuse"}),
        _arm({"PLACE@s_0123456789ab": "cut"}, structural=True),
        _arm({"PLACE@s_ba9876543210": "keep"}, structural=True),
    )
    assert spelled_arm([fuse, cut, keep], {"PLACE@s_ba9876543210": "keep", "WORK": "t8"}) == (keep, {"PLACE@s_ba9876543210": "keep"})
    assert spelled_arm([fuse, cut, keep], {"PLACE": "cut"}) == (cut, {"PLACE@s_0123456789ab": "cut"})
    assert spelled_arm([fuse, keep], {"PLACE": "cut"}) is None, "a kernel with nothing to cut takes no bare cut"
    assert spelled_arm([fuse, keep], {"WORK": "t8"}) == (fuse, {"PLACE": "fuse"})


def test_a_split_fork_reads_the_cross_cta_half_alone() -> None:
    unsplit, g2k, g2a = (
        _arm({"REDUCE@inner": ""}),
        _arm({"REDUCE@inner": "g2k"}, structural=True),
        _arm({"REDUCE@inner": "g2a"}, structural=True),
    )
    options = [unsplit, g2k, g2a]

    assert spelled_arm(options, {"REDUCE": "g2a/coop", "WORK": "t32"}) == (g2a, {"REDUCE@inner": "g2a"})
    assert spelled_arm(options, {"REDUCE@inner": "g2k"}) == (g2k, {"REDUCE@inner": "g2k"})
    assert spelled_arm(options, {"REDUCE": "coop"}) == (unsplit, {"REDUCE@inner": ""}), "no cross-CTA half: the kernel ran whole"
    assert spelled_arm(options, {"WORK": "t32", "TILE": "f2"}) == (unsplit, {"REDUCE@inner": ""}), (
        "a schedule row measured the kernel whole"
    )
    assert spelled_arm(options, {"REDUCE": "g8k"}) is None, "a split this kernel does not offer decides nothing"


def test_a_row_marking_several_offered_seams_spells_the_composed_arm() -> None:
    """A pinned compile consumes every scoped PLACE pin that resolves on a kernel as ONE composed
    decision, and ``run --record-greedy`` writes it as one row naming every seam: where the fork
    offers that composed arm beside its single seams, the row spells the composed arm — never the
    first single seam it happens to mark. A single-seam row still spells its single arm, a seam
    another kernel offers is free, and a fork offering no composed arm reads as before."""
    fuse, cut_a, cut_b, cut_ab = (
        _arm({"PLACE": "fuse"}),
        _arm({"PLACE@s_0123456789ab": "cut"}, structural=True),
        _arm({"PLACE@store.1": "cut"}, structural=True),
        _arm({"PLACE@s_0123456789ab": "cut", "PLACE@store.1": "cut"}, structural=True),
    )
    both = {"PLACE@s_0123456789ab": "cut", "PLACE@store.1": "cut"}
    options = [fuse, cut_a, cut_b, cut_ab]

    assert spelled_arm(options, both) == (cut_ab, both)
    assert spelled_arm(options, {**both, "WORK": "t8"}) == (cut_ab, both)
    assert spelled_arm(options, {**both, "PLACE@s_ffffffffffff": "cut"}) == (cut_ab, both), "a seam this kernel does not offer is free"
    assert spelled_arm(options, {"PLACE@s_0123456789ab": "cut"}) == (cut_a, {"PLACE@s_0123456789ab": "cut"}), "one seam: its single arm"
    assert spelled_arm([fuse, cut_a, cut_b], both) == (cut_a, {"PLACE@s_0123456789ab": "cut"}), "no composed arm offered: as before"


def test_unpinned_decisions_withdraws_live_decision_pins_and_restores_them(monkeypatch) -> None:
    """An evidence replay runs with every kernel-decision pin withdrawn — the family vars, their
    scoped forms and their ``EMMY_KNOBS`` entries — while precision and emission pins stay, and the
    environment comes back exactly as it was."""
    import os

    from emmy import config
    from emmy.compiler.pipeline.knob import family_pins
    from emmy.compiler.pipeline.search.pins import unpinned_decisions

    scoped = config.knob_var("TILE@map.1/twist")
    monkeypatch.setenv(scoped, "mma_m16n8k16_f16_f32/f1x8/k4")
    monkeypatch.setenv(config.knob_var("WORK"), "w4x1")
    monkeypatch.setenv(config.knob_var("PLACE"), "cut")
    monkeypatch.setenv(config.knob_var("FAST_MATH"), "1")
    monkeypatch.setenv(config.KNOBS, "STAGE@map.1/twist=d2/smem-tma,FAST_MATH=1,FAST_EXP=0")
    assert family_pins("TILE") and family_pins("WORK")
    with unpinned_decisions():
        assert scoped not in os.environ and config.knob_var("WORK") not in os.environ and config.knob_var("PLACE") not in os.environ
        assert not family_pins("TILE") and not family_pins("WORK") and not family_pins("STAGE")
        assert os.environ[config.knob_var("FAST_MATH")] == "1"
        assert os.environ[config.KNOBS] == "FAST_MATH=1,FAST_EXP=0"
    assert os.environ[scoped] == "mma_m16n8k16_f16_f32/f1x8/k4"
    assert os.environ[config.knob_var("WORK")] == "w4x1"
    assert os.environ[config.knob_var("PLACE")] == "cut"
    assert os.environ[config.KNOBS] == "STAGE@map.1/twist=d2/smem-tma,FAST_MATH=1,FAST_EXP=0"


def test_a_family_pinned_off_is_realized_by_a_kernel_that_never_stamps_it() -> None:
    """A recorded row spells a family it declined as ``''``, and a per-cell kernel stamps no ``TILE`` or ``STAGE``
    at all. That is the same schedule, not a miss: replaying such a row of the Gemma 4 inventory (an RMS norm, a
    QK norm) reported ``TILE= realized (unset)`` and left the row unbenched. A kernel that DECIDED the family
    still contradicts the OFF pin."""
    per_cell = [{"WORK": "", "REDUCE": "coop"}]
    assert unreproducible_pin_flag({"TILE": "", "STAGE": "", "REDUCE": "coop"}, per_cell) is None

    tiled = [{"WORK": "w2x2", "TILE": "mma_m16n8k16_f16_f32/f2x2/k2", "STAGE": "d2/smem-tma"}]
    flag = unreproducible_pin_flag({"TILE": ""}, tiled)
    assert flag is not None and "f2x2" in flag

    # A non-OFF pin the kernel never stamps is still a miss.
    assert unreproducible_pin_flag({"TILE": "f4"}, per_cell) is not None


@pytest.mark.parametrize("pin", [{"WORK": "t1024"}, {"TILE": "f4"}, {"REDUCE": "coop"}, {"STAGE": "d2/smem"}])
def test_a_schedule_pin_no_kernel_stamps_is_reported(pin: dict) -> None:
    """A kernel that took no schedule stamps none of its families: the pin did not realize."""
    assert "unreproducible pin" in unreproducible_pin_flag(pin, [{"FAST_EXP": True}])


@pytest.mark.parametrize("original", ("PLACE@k_0000000000a1/s_0123456789ab", "PLACE@k_0000000000a1", "PLACE@store.1"))
def test_piece_site_pin_requires_applied_local_receipt_and_resolved_source(original: str) -> None:
    local = [{"PLACE@s_0123456789ab": "cut"}]
    assert unreproducible_pin_flag({original: "cut"}, [{}], placement_knobs=local, applied_place_pins={original: "cut"}) is None
    assert unreproducible_pin_flag({original: "cut"}, [{}], placement_knobs=local, applied_place_pins={}) is not None
    assert unreproducible_pin_flag({original: "fuse"}, [{}], placement_knobs=local, applied_place_pins={original: "cut"}) is not None
    assert unreproducible_pin_flag({original: "cut"}, [{}], placement_knobs=[{"PLACE": "fuse"}], applied_place_pins={}) is not None
    other = "PLACE@k_0000000000a1/store.1"
    assert (
        unreproducible_pin_flag(
            {original: "fuse", other: "fuse"},
            [{}],
            placement_knobs=[{"PLACE": "fuse"}],
            applied_place_pins={original: "fuse", other: "fuse"},
        )
        is None
    )


def test_bare_fuse_pin_accepts_a_trace_with_no_cut() -> None:
    # A kernel with no seam (a plain linear) records only its layout receipts: a row that ran whole realized PLACE=fuse.
    layout_only = [{"LAYOUT@linear_wt": "source"}]
    assert unreproducible_pin_flag({"PLACE": "fuse"}, [{"WORK": "w1x1"}], placement_knobs=layout_only) is None
    assert unreproducible_pin_flag({"PLACE": "fuse"}, [{"WORK": "w1x1"}], placement_knobs=[{"PLACE@s_0123456789ab": "cut"}]) is not None


def test_scoped_kernel_pin_supersedes_bare_only_on_its_own_kernel() -> None:
    names = ["k_0000000000a1", "k_0000000000b2"]
    pins = {"WORK": "w1x4", "WORK@k_0000000000a1": "w1x1"}
    assert unreproducible_pin_flag(pins, [{"WORK": "w1x1"}, {"WORK": "w1x4"}], kernel_names=names) is None
    assert unreproducible_pin_flag(pins, [{"WORK": "w1x1"}, {"WORK": "w1x2"}], kernel_names=names) is not None
    assert unreproducible_pin_flag(pins, [{"WORK": "w1x2"}, {"WORK": "w1x4"}], kernel_names=names) is not None
    # An explicit scoped OFF overrides the bare value on exactly its target.
    off = {"TILE": "f1x2", "TILE@k_0000000000a1": ""}
    assert unreproducible_pin_flag(off, [{"TILE": ""}, {"TILE": "f1x2"}], kernel_names=names) is None
    assert unreproducible_pin_flag(off, [{"TILE": ""}, {"TILE": "f1x1"}], kernel_names=names) is not None
