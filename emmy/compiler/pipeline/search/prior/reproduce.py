"""Golden reproduction — the deploy-faithful gate on a prior.

With no measurement in scope, does the greedy pick reproduce the decision each golden pool records? A rank over
an exported pool is a screen; this asks the question the way a deploy asks it. Two spaces, one verdict shape:

- **schedule** — the kernel's definition at the pool's sizes through the tile lowering under the regime's pins
  alone, the resolved knobs against the pool's *closest* golden row (most knobs reproduced). Exact when every
  golden knob is reproduced — what ``emmy eval prior`` prints. The gate asks the approximate form instead
  (:func:`schedule_ranks`): where the golden row sits in the pool as the prior orders it, reproduced when it is
  within the top ``SCHEDULE_TOP`` of the pool. A pool holds tens of thousands of rows within noise of each other,
  so the exact form is a bar no ranker clears, while the rank is a baseline a better prior tightens.
- **placement** — the kernel walked through the lift and the cut pass with the placement prior deciding every
  kernel-set fork (``ranking.walk_placement``), the arm it takes at each fork of the kernel itself — where the
  golden's decision on this kernel lives; a nested decision is a pool of its own — against the arms the golden
  took and those measured within noise of the best (``ranking.POSITIVE_WITHIN``). Exact when the pick is one of them.

Both run GPU-free, under the pool's own card. ``emmy eval prior`` prints the verdicts; the reproduction test holds
every repository golden to one tolerance and names what fell short. The PR that changes the goldens or the compiler
refits both priors when the gate falls short (README, "Fit the priors"); no nightly job refits them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from multiprocessing import get_context

from emmy import config
from emmy.compiler.pipeline.search.dataset import GoldenPool
from emmy.compiler.pipeline.search.progress import timed_map

logger = logging.getLogger(__name__)

#: The fraction of a schedule pool the golden row must sit within, as the schedule prior orders it, to count as
#: reproduced — the baseline the gate holds the shipped weights to, tightened as the prior improves. Measured on
#: the hardware goldens' 191 pools (2026-09-30): the golden is in the better half of 93% of them, in the top 10% of
#: 78%, and the median rank is 3.8% of the pool — so the half is where the gate's tolerance holds today.
SCHEDULE_TOP = 0.5


@dataclass(frozen=True)
class Verdict:
    """One pool's reproduction: what the greedy found against what the golden recorded, and how much of the
    golden it reproduced (``matched`` of ``total``) — or the error that stopped the pick."""

    pool: GoldenPool
    found: dict | str = field(default_factory=dict)
    golden: dict | str = field(default_factory=dict)
    matched: int = 0
    total: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.matched == self.total


def knob_eq(key: str, golden_value, found: dict) -> bool:
    """Whether the picked knob dict ``found`` reproduces the golden's ``key=golden_value`` — value equality
    through the registry-canonical :func:`~emmy.compiler.pipeline.knob.values_equal`, so a legacy spelling
    in the golden corpus keeps matching the site-form pick."""
    from emmy.compiler.pipeline.knob import values_equal  # noqa: PLC0415

    return key in found and values_equal(key, golden_value, found[key])


def bare_families(knobs: dict) -> dict:
    """Exact-site tuning knobs aggregated by family — one resolved choice per family rather than schedule
    identities; the first key wins on a family collision."""
    from emmy.compiler.pipeline.knob import family_of  # noqa: PLC0415

    out: dict = {}
    for key, value in knobs.items():
        out.setdefault(family_of(key), value)
    return out


def _schedule_pick(pool: GoldenPool) -> dict:
    from emmy.compiler.pipeline import TILE_LOWERING, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.repository import evidence_scope  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs, unpinned_decisions  # noqa: PLC0415
    from emmy.compiler.pipeline.search.ranking import pool_context  # noqa: PLC0415

    with pinned_knobs(pool.pins), unpinned_decisions(), evidence_scope([]):
        compiled = Pipeline.build(TILE_LOWERING).run(pool.kernel.program(pool.bindings), ctx=pool_context(pool))
    knobs: dict = {}
    for node in compiled.nodes.values():
        knobs.update(getattr(node.op, "knobs", None) or {})
    return bare_families(knobs)


def _schedule_verdict(pool: GoldenPool) -> Verdict | None:
    """One pool's schedule verdict — the work one worker process does — or ``None`` when the pool is no matmul."""
    from emmy.compiler.pipeline.search.dataset import is_matmul  # noqa: PLC0415
    from emmy.compiler.pipeline.search.features import stamps  # noqa: PLC0415

    try:
        if not is_matmul(stamps(pool.kernel.op(pool.bindings))):
            return None
        found = _schedule_pick(pool)
    except Exception as exc:  # noqa: BLE001 — one pool's error must not abort the gate
        return Verdict(pool, error=" ".join(f"{type(exc).__name__}: {exc}".split())[:100])
    # The closest golden: most knobs reproduced, tie-broken by match fraction.
    scored = [(sum(knob_eq(k, row[k], found) for k in row), row) for row in pool.schedule_rows()]
    matched, golden = max(scored, key=lambda t: (t[0], t[0] / len(t[1]) if t[1] else 1.0))
    return Verdict(pool, found, golden, matched, len(golden))


def reproduce_schedule(pools: Sequence[GoldenPool], *, kernel: str | None = None, jobs: int = 1) -> list[Verdict]:
    """The schedule verdicts of every matmul pool (the kernels whose schedule the greedy ranks), one per pool, in
    the pools' order. ``jobs`` compiles that many pools side by side, one pool per spawned worker process, each
    drawing its cold pools in-process so the workers do not multiply."""
    from emmy.compiler.pipeline.search.ranking import describe_pool  # noqa: PLC0415

    tasks = [pool for pool in pools if pool.kernel.formed and not (kernel and kernel not in pool.kernel.name)]
    verdicts = timed_map(
        _schedule_verdict,
        tasks,
        name="schedule reproduction",
        jobs=jobs,
        mp_context=get_context("spawn"),
        initializer=config.set_workers,
        initargs=(1,),
        describe=lambda pool, _verdict: describe_pool(pool),
        card=lambda pool: pool.gpu,
    )
    return [verdict for verdict in verdicts if verdict is not None]


def _placement_verdicts(task: tuple) -> list[Verdict]:
    """One pool's share of :func:`reproduce_placement` — the work one worker process does: walk the pool with the
    prior deciding every fork. ``task`` is the pool, the recorded decisions and the priced arms in scope and the
    prior."""
    from emmy.compiler.pipeline.search.ranking import pool_context, walk_placement  # noqa: PLC0415

    pool, decisions, priced, prior = task
    try:
        forks, _unmatched = walk_placement(pool, pool_context(pool), decisions, prior, own=True, priced=priced)
    except Exception as exc:  # noqa: BLE001
        return [Verdict(pool, error=" ".join(f"{type(exc).__name__}: {exc}".split())[:100])]
    out = []
    for fork in forks:
        golden = " | ".join(fork.labels[i] for i in fork.positives)
        out.append(Verdict(pool, f"{fork.tier}: {fork.labels[fork.pick]}", golden, int(fork.pick in fork.positives), 1))
    return out


def reproduce_placement(
    pools: Sequence[GoldenPool], prior, *, kernel: str | None = None, among: Sequence[GoldenPool] | None = None, jobs: int = 1
) -> list[Verdict]:
    """The placement verdicts of every pool with a kernel-set fork, one per fork of its own kernel — a placement
    cut, then a split or a layout where the kernel stays whole — and, where the golden cut it, of each kernel its
    cuts leave on the way to the recorded kernel set: at every fork of the golden's path, whether the placement ``prior``
    ranks a recorded arm first, or one measured within noise of the best, as a deploy would take it there. The
    recorded decisions in scope are those of
    ``among`` — every placement pool of the golden, where ``pools`` is a slice of them — or of ``pools`` itself.
    ``jobs`` walks that many pools side by side, one pool per spawned worker process, in the pools' order."""
    from emmy.compiler.pipeline.search.ranking import describe_pool, placement_decisions, priced_arms  # noqa: PLC0415

    among = pools if among is None else among
    tasks = [
        (pool, placement_decisions(among, pool), priced_arms(among, pool), prior)
        for pool in pools
        if pool.kernel.formed and not (kernel and kernel not in pool.kernel.name)
    ]
    verdicts = timed_map(
        _placement_verdicts,
        tasks,
        name="placement reproduction",
        jobs=jobs,
        mp_context=get_context("spawn"),
        describe=lambda task, found: {**describe_pool(task[0]), "forks": len(found)},
        card=lambda task: task[0].gpu,
    )
    return [verdict for found in verdicts for verdict in found]


def schedule_ranks(pools: Sequence[GoldenPool], prior, *, sample: int, kernel: str | None = None) -> list[Verdict]:
    """The schedule verdicts of every golden pool: the golden row's rank in the pool as ``prior`` orders it — the
    pool enumerated as the dataset builds it (``ranking.build_golden_groups``, ``sample`` rows drawn, the golden
    kept), tie-pessimistic like a greedy argmin — reproduced when within the top :data:`SCHEDULE_TOP` of the rows. Any row
    measured within noise of the fastest golden one (``ranking.POSITIVE_WITHIN``) stands for it."""
    from emmy.compiler.pipeline.search.metrics import best_dual_rank  # noqa: PLC0415
    from emmy.compiler.pipeline.search.ranking import build_golden_groups  # noqa: PLC0415

    groups, _skipped = build_golden_groups(pools, sample=sample, seed=0, kernel=kernel)
    out: list[Verdict] = []
    for group in groups:
        quality = prior.score_rows(group)
        rank, _optimistic = best_dual_rank(quality, tuple(sorted(set(group.measured_ids) - set(group.negative_ids))))
        rows = len(group.feats)
        out.append(Verdict(group.pools[0], f"rank {rank} of {rows}", f"top {SCHEDULE_TOP:.0%}", int(rank <= SCHEDULE_TOP * rows), 1))
    return out


def reproduction_rate(verdicts: Sequence[Verdict]) -> float:
    """The fraction of the verdicts that reached a pick that reproduced the golden exactly; 1.0 over none. A pool
    whose definition the walk could not take back (the error the export skips by name) is no verdict either way."""
    judged = [v for v in verdicts if v.error is None]
    return sum(v.ok for v in judged) / len(judged) if judged else 1.0
