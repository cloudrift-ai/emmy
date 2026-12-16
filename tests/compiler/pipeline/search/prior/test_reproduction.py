"""The reproduction gate on the shipped priors: with no measurement in scope, the priors must reproduce what the
hardware goldens record — the set they are fit on — at one tolerance, in both spaces: a placement fork's arm
exactly, a schedule row within the top ``SCHEDULE_TOP`` of its pool as the prior orders it.

The whole gate runs off the PR lane, under the ``goldens`` marker (the nightly refresh, or ``pytest -m goldens``):
every hardware golden's pools cost hours of CPU, most of it walking the placement forks of the few largest fused
kernels. ``make test`` holds a proxy of it instead (``test_the_shipped_placement_prior_reproduces_a_proxy``): the
RTX 5090's ``PROXY_POOLS`` smallest placement pools that carry a recorded decision, about 2% of the gate's work. Those
are where a change to the prior's inputs shows. Measured when the proxy was cut (2026-12-08): each of the six
placement weights before the shipped one misses 84 to 105 of them on today's compiler, and of the one-column changes to
the fork features that move any pool of the whole gate, the proxy sees every one that moves ten pools, 93% of those
that move five and 76% of all. A change that moves a pool or two of the larger kernels, or a schedule verdict,
reaches only the nightly run; the schedule half is not proxied, because those six weights move at most four of its
1,546 pools.

The gate runs its pools in slices of ``SLICE`` so the work spreads over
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
import json
import operator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from emmy import config
from emmy.compiler.pipeline.search.golden.repository import hardware_golden_paths
from tests import stale_goldens
from tests.compiler.helpers import golden_lane

#: The fraction of a slice's pools whose recorded decision the shipped prior must re-decide, in either space: every
#: one. The slices the priors miss a pool of are listed in ``KNOWN_MISSES``.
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
    ("a100_sm80.json", "placement", 3): _PLACEMENT,
    ("a100_sm80.json", "placement", 11): _PLACEMENT,
    ("a100_sm80.json", "placement", 16): _PLACEMENT,
    ("a100_sm80.json", "placement", 17): _PLACEMENT,
    ("a100_sm80.json", "placement", 18): _PLACEMENT,
    ("a100_sm80.json", "placement", 26): _PLACEMENT,
    ("a100_sm80.json", "placement", 32): _PLACEMENT,
    ("a100_sm80.json", "placement", 33): _PLACEMENT,
    ("a100_sm80.json", "placement", 34): _PLACEMENT,
    ("a100_sm80.json", "placement", 36): _PLACEMENT,
    ("a100_sm80.json", "placement", 45): _PLACEMENT,
    ("a100_sm80.json", "placement", 59): _PLACEMENT,
    ("a100_sm80.json", "placement", 60): _PLACEMENT,
    ("a100_sm80.json", "placement", 64): _PLACEMENT,
    ("a100_sm80.json", "placement", 69): _PLACEMENT,
    ("a100_sm80.json", "placement", 73): _PLACEMENT,
    ("a100_sm80.json", "placement", 74): _PLACEMENT,
    ("a100_sm80.json", "placement", 76): _PLACEMENT,
    ("a100_sm80.json", "placement", 77): _PLACEMENT,
    ("a100_sm80.json", "placement", 80): _PLACEMENT,
    ("a100_sm80.json", "schedule", 9): _SCHEDULE,
    ("a100_sm80.json", "schedule", 23): _SCHEDULE,
    ("a100_sm80.json", "schedule", 43): _SCHEDULE,
    ("h100_sm90.json", "placement", 7): _PLACEMENT,
    ("h100_sm90.json", "placement", 9): _PLACEMENT,
    ("h100_sm90.json", "placement", 12): _PLACEMENT,
    ("h100_sm90.json", "placement", 16): _PLACEMENT,
    ("h100_sm90.json", "placement", 23): _PLACEMENT,
    ("h100_sm90.json", "placement", 27): _PLACEMENT,
    ("h100_sm90.json", "placement", 30): _PLACEMENT,
    ("h100_sm90.json", "placement", 33): _PLACEMENT,
    ("h100_sm90.json", "placement", 34): _PLACEMENT,
    ("h100_sm90.json", "placement", 40): _PLACEMENT,
    ("h100_sm90.json", "placement", 49): _PLACEMENT,
    ("h100_sm90.json", "placement", 66): _PLACEMENT,
    ("h100_sm90.json", "placement", 69): _PLACEMENT,
    ("h100_sm90.json", "placement", 70): _PLACEMENT,
    ("h100_sm90.json", "placement", 82): _PLACEMENT,
    ("h100_sm90.json", "placement", 83): _PLACEMENT,
    ("h100_sm90.json", "placement", 89): _PLACEMENT,
    ("h100_sm90.json", "placement", 93): _PLACEMENT,
    ("h100_sm90.json", "placement", 100): _PLACEMENT,
    ("h100_sm90.json", "placement", 106): _PLACEMENT,
    ("h100_sm90.json", "placement", 109): _PLACEMENT,
    ("h100_sm90.json", "schedule", 9): _SCHEDULE,
    ("h100_sm90.json", "schedule", 11): _SCHEDULE,
    ("h100_sm90.json", "schedule", 25): _SCHEDULE,
    ("h100_sm90.json", "schedule", 47): _SCHEDULE,
    ("h100_sm90.json", "schedule", 77): _SCHEDULE,
    ("rtx4090_sm89.json", "placement", 1): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 2): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 15): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 20): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 22): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 23): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 24): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 25): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 26): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 34): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 41): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 42): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 43): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 47): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 49): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 53): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 54): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 57): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 59): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 60): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 66): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 67): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 69): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 76): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 77): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 89): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 90): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 94): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 95): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 101): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 102): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 103): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 104): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 108): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 116): _PLACEMENT,
    ("rtx4090_sm89.json", "placement", 117): _PLACEMENT,
    ("rtx4090_sm89.json", "schedule", 6): _SCHEDULE,
    ("rtx4090_sm89.json", "schedule", 55): _SCHEDULE,
    ("rtx4090_sm89.json", "schedule", 62): _SCHEDULE,
    ("rtx4090_sm89.json", "schedule", 64): _SCHEDULE,
    ("rtx4090_sm89.json", "schedule", 78): _SCHEDULE,
    ("rtx5090_sm120.json", "placement", 2): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 3): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 5): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 26): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 34): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 42): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 44): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 48): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 51): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 58): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 60): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 66): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 70): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 72): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 78): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 79): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 80): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 86): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 87): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 93): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 101): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 104): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 108): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 109): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 117): _PLACEMENT,
    ("rtx5090_sm120.json", "placement", 131): _PLACEMENT,
    ("rtx5090_sm120.json", "schedule", 19): _SCHEDULE,
    ("rtx5090_sm120.json", "schedule", 31): _SCHEDULE,
    ("rtx5090_sm120.json", "schedule", 65): _SCHEDULE,
    ("rtxpro6000_se_sm120.json", "placement", 1): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 4): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 17): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 18): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 19): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 28): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 31): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 32): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 35): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 37): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 39): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 44): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 54): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 57): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 58): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 63): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 67): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 69): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "placement", 75): _PLACEMENT,
    ("rtxpro6000_se_sm120.json", "schedule", 8): _SCHEDULE,
    ("rtxpro6000_se_sm120.json", "schedule", 22): _SCHEDULE,
    ("rtxpro6000_se_sm120.json", "schedule", 27): _SCHEDULE,
    ("rtxpro6000_sm120.json", "placement", 0): _PLACEMENT,
    ("v100_sm70.json", "placement", 1): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 0): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 2): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 8): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 12): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 29): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 30): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 34): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 40): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 46): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 47): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 49): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 51): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 53): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 56): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 57): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 60): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 62): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 66): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 72): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 97): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 98): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 100): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 101): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 108): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 116): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 118): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 128): _PLACEMENT,
    ("v100_sxm2_sm70.json", "placement", 129): _PLACEMENT,
    ("v100_sxm2_sm70.json", "schedule", 17): _SCHEDULE,
}


def _marks(path: Path, space: str, k: int) -> tuple:
    group = pytest.mark.xdist_group(f"prior_gate_{path.stem}_{space}_{k % GROUPS[space]}")
    reason = KNOWN_MISSES.get((path.name, space, k))
    return (pytest.mark.goldens, group) + ((pytest.mark.xfail(reason=reason, strict=True),) if reason else ())


def pool_counts() -> dict[str, dict[str, int]]:
    """Each hardware golden's pool count per space, by its path. Counting builds every pool, which lifts every kernel
    of every card's golden, and a process would hold them to the end of the session (1.3 GB). So the count is taken
    on forked processes, which take the pools with them (two of them: one worker runs the jobs in this process). The
    counter rides as the shared object: a function is sent to a worker by name, and this module may still be being
    imported. Under xdist the root ``conftest.py`` counts once, on the controller, and hands each worker the counts."""
    from emmy.compiler.pipeline.fork import forked

    paths = hardware_golden_paths()
    return {str(path): counts for path, counts in zip(paths, forked(operator.call, paths, 2, shared=_pool_counts), strict=True)}


def _parameters(config: pytest.Config):
    """One node per slice of each hardware golden's pools, per space, in a stable order: the counts the controller
    took (:func:`pool_counts`), else counted here. A worker has the pools of a golden built (:func:`_pools`) when it
    runs one of that golden's nodes."""
    given = getattr(config, "workerinput", {}).get("prior_gate_counts")
    counted = json.loads(given) if given is not None else pool_counts()
    return [
        pytest.param(path, space, k, id=f"{path.name}/{space}/{k}", marks=_marks(path, space, k))
        for path in hardware_golden_paths()
        for space, count in counted[str(path)].items()
        for k in range(_slices(count))
    ]


def _slices(count: int) -> int:
    return -(-count // SLICE)


def gate_runs(config: pytest.Config) -> bool:
    """Whether this session runs the gate: its marker is selected, and the gate does not wait for the stored goldens
    (``tests/stale_goldens.py``)."""
    waits = any(name.endswith("::test_the_shipped_priors_reproduce_the_goldens") for name in stale_goldens.FUNCTIONS)
    return "goldens" in (config.getoption("-m") or "") and not waits


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """The gate's slices, counted only where the gate runs (:func:`gate_runs`): the count builds every hardware
    golden's pools, a minute and a half of every worker's collection. Elsewhere it is one node, which the root
    ``conftest.py`` skips with the marker's own reason, or holds as an expected failure."""
    if metafunc.definition.name != "test_the_shipped_priors_reproduce_the_goldens":
        return
    if gate_runs(metafunc.config):
        parameters = _parameters(metafunc.config)
    else:
        parameters = [pytest.param(None, None, None, id="every-hardware-golden", marks=pytest.mark.goldens)]
    metafunc.parametrize(("path", "space", "k"), parameters)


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


#: The golden the PR lane holds its proxy of the gate on: the one golden ``make test`` holds.
PROXY_GOLDEN = next(path for path in hardware_golden_paths() if not golden_lane(path))
#: How many of its placement pools the proxy walks: the smallest by stored body among those that carry a recorded
#: kernel-set decision. The forks of a pool the golden kept whole hardly move when the prior's inputs do; the walk
#: cost grows with the kernel, and the largest tenth of the pools takes nine tenths of the gate's time.
PROXY_POOLS = 400
#: The nodes the proxy's pools are dealt over, so they walk on that many workers side by side.
PROXY_NODES = 4
#: The proxy's pools the shipped placement prior does not reproduce today: its known misses, and the pools whose walk
#: raises. The set of pools that do not reproduce must be exactly these: a pool that starts to reproduce is dropped
#: from here, a new one refits the priors (README, "Fit the priors"), never joins the list to make a node green.
PROXY_MISSES: frozenset[str] = frozenset(
    {
        "k_2d78739377d0",
        "k_4664f6a33376 [FAST_MATH]",
        "k_52c76c2f767b [FAST_MATH]",
        "k_54d90bc3e319 [FAST_MATH]",
        "k_58a3a0e82529 [FAST_MATH]",
        "k_74b20eab1f6d [FAST_MATH]",
        "k_78cce5547670 [FAST_MATH]",
        "k_86e6f7d1603a [FAST_MATH]",
        "k_ac4b7ab43224 num_tokens=512",
        "k_b82ca5932074 num_tokens=512 [FAST_MATH]",
        "k_c3c4b1c34d9a [FAST_MATH]",
        "k_c52c4c3c82a8",
        "k_d30c869784ce num_tokens=512 [FAST_MATH]",
        "k_faf06007c212",
    }
)


def _proxy_label(pool) -> str:
    """A pool's name in ``PROXY_MISSES``: its kernel and sizes, and the regime where it is not the stock one, since
    the golden's pools of one kernel at one set of sizes can differ in that alone."""
    return f"{pool.name} [{pool.regime}]" if pool.regime else pool.name


def _proxy_selection(placement: list) -> list:
    """The proxy's pools, in a stable order: the ``PROXY_POOLS`` smallest formed pools with a recorded decision, by
    the size of the kernel's stored Loop IR."""
    import json

    decided = [pool for pool in placement if pool.rows and pool.kernel.formed]
    decided.sort(key=lambda pool: (len(json.dumps(pool.kernel.loop_ir, sort_keys=True)), _proxy_label(pool)))
    return decided[:PROXY_POOLS]


def _proxy_build(node: int) -> tuple[list, list, list[str]]:
    """One node's share of the proxy's pools, each with the constant inputs its program binds, the golden's decided
    pools (the decisions in the walk's scope) and the label of every pool of the proxy. Only the shared pools' own
    programs bind their constants: binding them for the whole golden is most of the build."""
    from emmy.compiler.pipeline.search.db import knobs_json
    from emmy.compiler.pipeline.search.db.export import golden_pools, placement_pools
    from emmy.compiler.pipeline.search.golden.evidence import import_constants

    db, document, source = _imported(PROXY_GOLDEN)
    pools, _dropped = golden_pools(db)
    selection = _proxy_selection(placement_pools(db, pools))
    share = selection[node::PROXY_NODES]
    identity = document.identities()
    wanted = {pool.kernel.exact_identity for pool in share}

    def root(row):
        path = document.path_to(row.kernel)
        return path[0].parent if path else row.kernel

    import_constants(db, document, [row for row in document.rows if identity.get(root(row)) in wanted], source=source)
    placement = placement_pools(db, pools)
    keys = {(pool.kernel.exact_identity, pool.regime, knobs_json(pool.bindings)) for pool in share}
    share = [pool for pool in placement if (pool.kernel.exact_identity, pool.regime, knobs_json(pool.bindings)) in keys]
    return share, [pool for pool in placement if pool.rows], [_proxy_label(pool) for pool in selection]


@pytest.mark.parametrize("node", [pytest.param(node, id=f"{PROXY_GOLDEN.name}/proxy/{node}") for node in range(PROXY_NODES)])
def test_the_shipped_placement_prior_reproduces_a_proxy(node: int) -> None:
    """The PR lane's share of the gate: one node's pools of the proxy, walked as the gate walks them, with the whole
    golden's decisions in scope. A pool reproduces when the prior takes a recorded arm at every fork of its walk; a
    walk that raises does not reproduce."""
    from emmy.compiler.pipeline.search.prior import OfflinePrior
    from emmy.compiler.pipeline.search.prior.offline import default_file
    from emmy.compiler.pipeline.search.prior.reproduce import reproduce_placement

    # Built on a forked process, as the gate builds its pools: the build lifts every kernel of the golden.
    with ProcessPoolExecutor(1, mp_context=get_context("fork")) as process:
        share, decided, selection = process.submit(_proxy_build, node).result()
    stale = sorted(PROXY_MISSES - set(selection))
    assert not stale, f"PROXY_MISSES names pools the proxy no longer holds: {stale}"
    verdicts = reproduce_placement(share, OfflinePrior(path=str(default_file("placement"))), among=decided)
    missed = {_proxy_label(v.pool): f"{v.error}" if v.error else f"{v.found} -> {v.golden}" for v in verdicts if not v.ok}
    expected = PROXY_MISSES & {_proxy_label(pool) for pool in share}
    new = sorted(set(missed) - expected)
    fixed = sorted(expected - set(missed))
    assert not new and not fixed, (
        f"{PROXY_GOLDEN.name} proxy node {node}, {len(share)} pools: "
        + (
            f"{len(new)} no longer reproduced; refit both priors (README, 'Fit the priors'):\n  "
            + "\n  ".join(f"{label}: {missed[label]}" for label in new)
            if new
            else ""
        )
        + (f"\n{len(fixed)} reproduced now; drop them from PROXY_MISSES:\n  " + "\n  ".join(fixed) if fixed else "")
    )
