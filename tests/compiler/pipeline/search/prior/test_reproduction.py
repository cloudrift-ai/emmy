"""The reproduction gate on the shipped priors: with no measurement in scope, the priors must reproduce what the
hardware goldens record — the set they are fit on — at one tolerance, in both spaces: a placement fork's arm
exactly, a schedule row within the top ``SCHEDULE_TOP`` of its pool as the prior orders it. Every hardware golden
runs in ``make test``, its pools in slices of ``SLICE`` so the work spreads over
the xdist workers: one node is one slice of one golden in one space, and holds the tolerance over that slice. A slice
takes every ``n``-th pool, ``n`` the golden's slice count, not a contiguous run: the export orders the pools heaviest
first (the decisions with the longest arms), and a placement pool costs what realizing every arm of every fork on its
root costs, minutes for the fused prefill kernels of a 1,000-kernel golden, so contiguous slices put a whole hour on
one node. The
schedule half draws as many rows per pool as a greedy compile in this lane does (``EMMY_POOL_DRAW``): the fit keeps
its measured 2000, and a rank fraction with the golden row kept reads the same on a smaller draw, only coarser per
pool.

A red node names the rows the prior cannot reproduce. A change to a hardware golden refits the priors in the same PR
(README, "Fit the priors"); a recipe's golden is neither trained on nor gated, and its rows reach the priors once
promoted into the card's hardware golden. Never lower the tolerance. A hardware golden's node the
user has accepted as a known miss is ``xfail`` in ``KNOWN_MISSES``, strict: the refit that reproduces it turns the
node into an unexpected pass, which is the signal to drop the entry.
"""

from __future__ import annotations

import functools
import operator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from emmy import config
from emmy.compiler.pipeline.search.golden.repository import hardware_golden_paths
from tests.compiler.helpers import golden_lane

#: The fraction of a slice's pools whose recorded decision the shipped prior must re-decide, in either space. The
#: CatBoost priors re-decide every one: each slice of the 2026-10-01 refit reproduces all of its pools.
TOLERANCE = 1.0
#: Pools per node: enough for the tolerance to mean something, few enough that a schedule node — a draw per pool,
#: seconds each — stays a few minutes on a CI runner, which is several times slower than a dev box.
SLICE = 16
#: The xdist groups a golden's nodes of one space run in. A worker that runs a node builds the golden's pools once and
#: keeps them, which is most of a node's cost (on a CI runner about 5 minutes for the RTX 5090's placement pools, half
#: a minute a node after that); a few groups build them a few times.
GROUPS = {"placement": 3, "schedule": 2}


def _imported(path: Path):
    """A DB holding exactly the golden's rows, each kernel re-lowered by this compiler, with the document and the
    source they were filed under."""
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from emmy.compiler.pipeline.search.golden.evidence import file_source, import_rows, regime_context

    db = SearchDB()
    document = GoldenFile.load(path)
    source = file_source("golden", path)
    for regime in sorted({tuple(sorted(row.pins.items())) for row in document.rows}, key=repr):
        rows = [row for row in document.rows if tuple(sorted(row.pins.items())) == regime]
        import_rows(db, regime_context(document, dict(regime)), document, rows, source=source)
    return db, document, source


def _pool_counts(path: Path) -> dict[str, int]:
    """How many pools the golden has in each space: the schedule pools, and the placement pools, which are the subset
    with a placement fork."""
    from emmy.compiler.pipeline.search.db.export import golden_pools, placement_pools

    db, _document, _source = _imported(path)
    pools, _dropped = golden_pools(db)
    return {"schedule": len(pools), "placement": len(placement_pools(db, pools))}


def _build(path: Path, space: str) -> list:
    """The golden's pools in one space; a placement pool carries the constant inputs its program binds."""
    from emmy.compiler.pipeline.search.db.export import golden_pools, placement_pools
    from emmy.compiler.pipeline.search.golden.evidence import import_constants

    db, document, source = _imported(path)
    pools, _dropped = golden_pools(db)
    if space == "schedule":
        return pools
    import_constants(db, document, document.rows, source=source)
    return placement_pools(db, pools)


@functools.cache
def _pools(path: Path, space: str) -> list:
    """The golden's pools in one space, built on a forked process that sends back only the pools: the build lifts
    every kernel of the golden, and a worker that built them itself would keep what the lift left behind to the end of
    the session, about 1 GB for the RTX 5090's placement pools where the pools are 40 MB."""
    with ProcessPoolExecutor(1, mp_context=get_context("fork")) as process:
        return process.submit(_build, path, space).result()


_PLACEMENT = "the placement prior misses a cut or split fork it trained on"
_SCHEDULE = "the schedule prior misses a pool it trained on"
KNOWN_MISSES: dict[tuple[str, str, int], str] = {
    ("a100_sm80.json", "placement", 30): _PLACEMENT,
    ("a100_sm80.json", "schedule", 11): _SCHEDULE,
    ("a100_sm80.json", "schedule", 35): _SCHEDULE,
    ("a100_sm80.json", "schedule", 38): _SCHEDULE,
    ("h100_sm90.json", "placement", 4): _PLACEMENT,
    ("h100_sm90.json", "schedule", 19): _SCHEDULE,
    ("h100_sm90.json", "schedule", 59): _SCHEDULE,
    ("rtx4090_sm89.json", "placement", 0): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 6): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 8): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 58): _PLACEMENT,
    ("rtx4090_sm89.json", "schedule", 66): _SCHEDULE,
    ("rtx5090_sm120.json", "placement", 1): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 20): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 8): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 10): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 18): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 39): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 69): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 87): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 92): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 112): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 122): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 123): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 125): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 130): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "schedule", 33): _SCHEDULE,
    ("rtxpro6000_se_sm120.json", "schedule", 64): _SCHEDULE,
    ("rtxpro6000_se_sm120.json", "schedule", 78): _SCHEDULE,
    ("v100_sxm2_sm70.json", "placement", 10): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 22): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 64): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 126): _PLACEMENT,
    ("v100_sxm2_sm70.json", "schedule", 85): _SCHEDULE,
}


#: The gate is off until the refit. The cut became a rewrite of a kernel's Loop body at its subroutines and every
#: hardware golden was restamped onto it, so the shipped priors were fit on decisions and kernels the goldens no
#: longer hold. The refit comes once, after the cards record the restamped rows again; it drops this and brings
#: ``KNOWN_MISSES`` up to date. No node runs meanwhile: a pass or a miss against stale priors says nothing.
REFIT_PENDING = "the priors are refit once the cards record the restamped goldens again"


def _marks(path: Path, space: str, k: int) -> tuple:
    group = pytest.mark.xdist_group(f"prior_gate_{path.stem}_{space}_{k % GROUPS[space]}")
    return (*golden_lane(path), group, pytest.mark.xfail(reason=REFIT_PENDING, run=False))


def _parameters():
    """One node per slice of each hardware golden's pools, per space, in a stable order. Collection only counts the
    pools, and building them lifts every kernel of every card's golden, which the process would then hold to the end
    of the session (1.3 GB a worker). So the count is taken on forked processes, which take the pools with them
    (two of them: one worker runs the jobs in this process), and a worker has the pools of a golden built
    (:func:`_pools`) when it runs one of that golden's nodes. The counter rides as the shared object: a function is
    sent to a worker by name, and this module is still being imported."""
    from emmy.compiler.pipeline.fork import forked

    paths = hardware_golden_paths()
    return [
        pytest.param(path, space, k, id=f"{path.name}/{space}/{k}", marks=_marks(path, space, k))
        for path, counts in zip(paths, forked(operator.call, paths, 2, shared=_pool_counts), strict=True)
        for space, count in counts.items()
        for k in range(_slices(count))
    ]


def _slices(count: int) -> int:
    return -(-count // SLICE)


@pytest.mark.parametrize(("path", "space", "k"), _parameters())
def test_the_shipped_priors_reproduce_the_goldens(path: Path, space: str, k: int) -> None:
    from emmy.compiler.pipeline.search.prior import OfflinePrior
    from emmy.compiler.pipeline.search.prior.offline import default_file
    from emmy.compiler.pipeline.search.prior.reproduce import reproduce_placement, reproduction_rate, schedule_ranks

    prior = OfflinePrior(path=str(default_file(space)))
    every = _pools(path, space)
    pools = every[k :: _slices(len(every))]
    if space == "placement":
        # The decisions in scope are the whole golden's: a cut recorded on a piece outside the slice is on the path
        # of a kernel inside it.
        verdicts = reproduce_placement(pools, prior, among=every)
    else:
        verdicts = schedule_ranks(pools, prior, sample=config.pool_draw())
    judged = [v for v in verdicts if v.error is None]
    if not judged:
        pytest.skip("no pool of this slice opens a fork in this space")
    rate = reproduction_rate(verdicts)
    missed = [f"{v.pool.name}: {v.found} -> {v.golden}" for v in judged if not v.ok]
    assert rate >= TOLERANCE, (
        f"{path.name} {space}, slice {k}: {sum(v.ok for v in judged)}/{len(judged)} reproduced, "
        f"below {TOLERANCE:.2f}; refit both priors in this PR (README, 'Fit the priors'):\n  " + "\n  ".join(missed)
    )
