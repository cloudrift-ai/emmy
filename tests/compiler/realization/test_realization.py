"""One parametrized walker over ``cases/`` — the realization corpus.

A case is a checked-in minimized reproducer of one failure class: a schedule that should be
realizable is not. Its expectation is its filename (see ``ARCHITECTURE.md``); there is no manifest.
A case holds one entry per kernel of the set its target compiles to.

Every case is asked three questions in order, one test node each, so an ``_xfail_<stage>`` suffix
lands on exactly the stage it names rather than on a walker that could have failed anywhere. Each
asks the compile with the case as its only evidence and no hand pin — the schedule reaches them the
way it reaches a deploy.

``realized`` is GPU-free and runs at the case's DECLARED capability, so an sm_70 lockout is exercised
on any box. ``built`` assembles that code with ptxas for the declared card, on any box whose ptxas
takes the target (CUDA 13's no longer takes ``sm_70``). ``correct`` needs the card itself and runs
only when the live capability equals the declared one — a pinned schedule is a claim about one
capability, never about a merely newer card.
"""

from __future__ import annotations

import pytest

from emmy.compiler.backend.cuda import ptxas
from tests.compiler.helpers import device_compute_capability, requires_cuda
from tests.compiler.realization import helpers
from tests.compiler.realization.helpers import STAGES, CaseError


def _parameters():
    """One parameter per (case, stage), carrying the case's expectation as a marker.

    A case file that cannot be loaded becomes a single failing parameter rather than no parameters
    at all: silently collecting nothing is how a corpus stops asserting.
    """
    parameters = []
    for path in helpers.case_files():
        case_id = path.relative_to(helpers.CASES_DIR).as_posix()
        try:
            case = helpers.load_case(path)
        except CaseError as exc:
            parameters.append(pytest.param(str(exc), "unusable", id=f"{case_id}-unusable"))
            continue
        for stage in STAGES:
            # `correct` issues in-process CUDA work, so it must carry the marker the root conftest
            # routes on: without it it scatters across xdist workers, each opening its own context,
            # which is the OOM-and-cascade the serial chain exists to prevent.
            marks = [requires_cuda] if stage == "correct" else []
            if case.xfail_stage == stage:
                marks.append(pytest.mark.xfail(strict=True, reason=f"known gap — {helpers.evidence_line(case.document)}"))
            elif case.xfail_stage is not None and STAGES.index(stage) > STAGES.index(case.xfail_stage):
                # The schedule never realizes, so the stages past the gap have nothing to run.
                marks.append(pytest.mark.skip(reason=f"open case: the gap at {case.xfail_stage} blocks {stage}"))
            parameters.append(pytest.param(case, stage, id=f"{case_id}-{stage}", marks=marks))
    return parameters


@pytest.mark.parametrize(("case", "stage"), _parameters())
def test_realization(case, stage):
    """Assert one stage of one case."""
    if stage == "unusable":
        raise AssertionError(case)
    if stage == "realized":
        assert (reason := helpers.realized(case)) is None, reason
        return
    if stage == "built":
        if ptxas.ptxas_path() is None:
            pytest.skip("ptxas is not installed")
        if not helpers.assembles(case.compute_cap):
            pytest.skip(f"this ptxas does not assemble sm_{_spell(case.compute_cap)}")
        helpers.built(case)
        return
    live = device_compute_capability()
    if live != case.compute_cap:
        pytest.skip(f"case declares sm_{_spell(case.compute_cap)}; this card is sm_{_spell(live)}")
    helpers.correct(case)


def _spell(cap: tuple[int, int]) -> str:
    return "".join(str(part) for part in cap)


# --- staleness --------------------------------------------------------------------------------
#
# Detection is a test, not a command: the check is GPU-free and roughly 0.1 s per case, so codec
# and lowering drift is caught on the pull request that causes it rather than weeks later
# on a GPU box. ``make test-corpus-regen`` only APPLIES the fix — the same split as
# ``ruff format --check`` / ``make format``.


@pytest.mark.known_gap(
    "fused/gdn-conv-cut-inside-contraction_xfail_realized.json",
    raises=AssertionError,
    reason=(
        "known gap (#1710, cut-gone): the case's decision is no cut the fresh kernel offers (the projection is "
        "read at three places and is no longer one subroutine called at all three): the restamp drops it with its "
        "rows, so strict evidence has no arm; main realizes it"
    ),
)
@pytest.mark.known_gap(
    "fused/gdn-conv-join-in-place-name_xfail_realized.json",
    raises=AssertionError,
    reason=(
        "known gap (#1710, cut-gone): the case's decision is no cut the fresh kernel offers (the piece is re-keyed "
        "and none of its composed cuts leaves the stored pieces): the restamp drops it with its rows, so strict "
        "evidence has no arm; main realizes it"
    ),
)
@pytest.mark.known_gap(
    "reduce/sinkhorn-two-chains-sm70_xfail_realized.json",
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the cut at its two recurrences is not offered; main offers it"
    ),
)
@pytest.mark.known_gap(
    "fused/softmax-pair-join-sm70_xfail_realized.json",
    raises=AssertionError,
    reason=(
        "known gap (#1710, cut-gone): the case's decision is no cut the fresh kernel offers (the joined cut of two "
        "softmaxes): the restamp drops it with its rows, so strict evidence has no arm; main realizes it"
    ),
)
@pytest.mark.known_gap(
    "fused/head-major-views-coop-reader_xfail_realized.json",
    "fused/head-major-views-place-cut_xfail_realized.json",
    reason=(
        "known gap (#1710, statistic-row-gone): the reader of a head-major product offers no row at its flat "
        "statistic (REDUCE@map.1/reduce names no site), so the case's row does not apply; main offers it"
    ),
)
@pytest.mark.known_gap(
    "scan/recurrence-mma-tile-over-the-sweep_xfail_realized.json",
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the kept value and the tiles over the sweep is not offered; main offers it"
    ),
)
@pytest.mark.known_gap(
    "fused/recurrence-step-convolution.json",
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and a storage for its state (the row still realizes; the restamp would drop "
        "its STAGE key) is not offered; main offers it"
    ),
)
@pytest.mark.known_gap(
    "fused/recurrence-solve-launched-once-a-step_xfail_realized.json",
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the cut into a launch a step is not offered and the restamp takes minutes; "
        "under 35 s on main. Not run: it takes up to 25 minutes"
    ),
)
@pytest.mark.parametrize("path", helpers.case_files(), ids=lambda path: path.relative_to(helpers.CASES_DIR).as_posix())
def test_case_derived_half_is_current(path):
    """The stored kernels' bodies and the canonical knobs still equal what this compiler derives from the case's
    own program: the restamp every golden gets is a no-op on the case."""
    case = helpers.load_case(path)
    assert helpers.regenerate(case.document) == case.document, (
        f"{path.name} is stale — the lowering or a schedule codec moved under it. "
        "Run `make test-corpus-regen` to restamp it; that command refuses to write when a case's "
        "verdict also changed, which is a review conversation rather than a mechanical step."
    )


@pytest.mark.parametrize("path", helpers.case_files(), ids=lambda path: path.relative_to(helpers.CASES_DIR).as_posix())
def test_no_corpus_row_is_of_a_kernel_the_compile_never_forms(path):
    """A case is written for its whole kernel set, so every kernel a row schedules is one the case's compile launches.
    A lowering that stops cutting a kernel leaves the rows of its pieces behind, and no stage reads them."""
    case = helpers.load_case(path)
    if case.xfail_stage == "realized":
        pytest.skip("open case: a compile that does not realize the case forms no kernel set to hold it to")
    assert not (rows := helpers.unformed(case)), f"the compile forms no kernel of: {', '.join(rows)}"


def test_volta_compute_fill_offers_no_prefetch_ring():
    """The Volta mma atom's compute fill stages at depth 1 only. Its depth-2 B prefetch ring copies
    with blocking copies (sm_70 has no cp.async) and returned silently wrong answers on a V100, so
    the enumeration must never offer it — asked on the one program known to offer the fill: as the
    case's only evidence, the depth-1 row realizes and the depth-2 row is a fork no row decides."""
    from dataclasses import replace

    case = helpers.load_case(helpers.CASES_DIR / "matmul" / "volta-gptq-cone-d1smem.json")
    assert helpers.realized(case) is None, "the depth-1 fill is realized"
    (row,) = case.rows
    ringed = replace(case.document, rows=[replace(row, knobs={**row.knobs, "STAGE": "d2/smem"})])
    assert helpers.realized(replace(case, document=ringed)) is not None, "the depth-2 ring is not"


@pytest.mark.parametrize("path", helpers.case_files(), ids=lambda path: path.relative_to(helpers.CASES_DIR).as_posix())
def test_no_corpus_row_spells_a_key_its_site_offers_one_value_at(path):
    """A site with one legal value spells no key: every schedule key a case's row spells is one whose site offers
    more than one value on the case's card (the kernel's walk, ``_row.kernel_offers``), and the codec spells the same
    keys."""
    from emmy.compiler.ir.schedule.classic import ClassicScheduleCodec, ClassicScheduleContext
    from emmy.compiler.ir.schedule.classic.schedule import CLASSIC_FAMILIES
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline.knob import family_of
    from emmy.compiler.pipeline.passes.tile._row import kernel_offers

    case = helpers.load_case(path)
    ctx = case.context()
    for row in case.rows:
        tile = case.document.kernel(row.kernel).op(row.bindings)
        if not isinstance(tile, TileOp) or tile.op is None:
            continue
        terms = kernel_offers(tile, ctx)
        offers = {key: values for _, each in terms for key, values in each.items()}
        spelled = {key for key in row.knobs if family_of(key) in ("WORK", "RASTER", *CLASSIC_FAMILIES)}
        assert not [key for key in spelled if len(offers.get(key, ())) == 1], row.name
        for term, each in terms:
            assert all(len(each[key]) > 1 for key in ClassicScheduleCodec(ClassicScheduleContext(term.tile, ctx), each).keys())
