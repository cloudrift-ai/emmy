"""``emmy db export`` — a DB instance's rows as a :class:`~..dataset.Dataset` of one space. The schedule space holds
its golden pools, each enumerated from the kernel's definition and packed into a training group
(``ranking.build_golden_groups``) with the rows the candidate files measured on its group, and its measured pools
labelled with their microseconds. The placement space holds each kernel's kernel-set forks, the decision a golden
took on it marked (:func:`placement_pools`). Both carry the provenance a reader needs to know what they hold.

This is the one place the DB's rows become the dataset's groups, and the one direction the two packages meet: the
export reads ``db`` and builds ``dataset`` values, and nothing under ``dataset/`` reads a DB.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

from emmy.compiler.pipeline.search import progress
from emmy.compiler.pipeline.search.dataset import (
    REGIME_PINS,
    Dataset,
    GoldenPool,
    GoldenRow,
    MeasuredGroup,
    measured_features,
    regime_of,
    repo_commit,
)
from emmy.compiler.pipeline.search.db import PerfRow, SearchDB, knobs_json, row_text
from emmy.compiler.pipeline.search.db.admission import admission_reason, kernel_ops, shape_of
from emmy.compiler.pipeline.search.features import FEATURIZER_VERSION, STRUCT_PREFIX, stamps
from emmy.compiler.pipeline.search.golden import GoldenFile
from emmy.compiler.pipeline.search.golden.evidence import file_source, import_measured
from emmy.compiler.pipeline.search.ranking import build_golden_groups, build_placement_groups, pool_context
from emmy.compiler.structural import digest
from emmy.compiler.wire import name_of

logger = logging.getLogger(__name__)


def golden_pools(db: SearchDB, kernel_op: Callable | None = None) -> tuple[list[GoldenPool], dict[str, int]]:
    """The golden rows of ``db`` as pools — one per card, regime, kernel and sizes that holds at least one row a
    golden file sourced (``golden:`` — a repository golden the import filed, or the golden scope a compile imported
    into a tune DB) and the admission rule keeps (:func:`~.admission.admission_reason`, the one rule every pool
    reader applies) — beside a count of the golden rows dropped, by reason, as :func:`measured_groups` returns its
    own. The kernel is the exact one the rows were measured on: a golden pool has to be enumerated from a
    definition, which is why it does not key on the stamp signature the measured pools share across bodies. In
    content order, so a report reads the same on every machine. ``kernel_op`` gives a row its kernel's op
    (:func:`~.admission.kernel_ops`, built here when not handed in), whose stamps the admission rule reads."""
    kernels = {k.exact_identity: k for k in db.iter_kernels()}
    kernel_op = kernel_op or kernel_ops(db)
    dropped: dict[str, int] = defaultdict(int)
    buckets: dict[tuple, list[PerfRow]] = defaultdict(list)
    for row in db.iter_perf_rows(backend="cuda"):
        if not row.source.startswith("golden:"):
            continue
        reason = admission_reason(row, shape_of(kernel_op(row)))
        if reason is not None:
            dropped[reason.split(":")[0]] += 1
        else:
            regime = regime_of(row.cold_cache, row.precision)
            buckets[(row.gpu, divmod(row.cc, 10), regime, row.kernel, knobs_json(row.bindings))].append(row)
    pools = []
    for (gpu, cap, regime, identity, _bindings), rows in sorted(buckets.items()):
        rows.sort(key=lambda r: knobs_json(r.knobs))
        golden = tuple(GoldenRow({str(k): str(v) for k, v in row.knobs.items()}, row.us, row.source) for row in rows)
        pools.append(GoldenPool(gpu, cap, regime, kernels[identity], dict(rows[0].bindings), golden))
    return pools, dict(dropped)


def with_candidates(pools: list[GoldenPool], candidates: Sequence[Path]) -> tuple[list[GoldenPool], list[tuple]]:
    """``pools``, each holding what the candidate files at ``candidates`` measured on its group — each file imported
    into an instance of its own (``golden.evidence.import_measured``), asked for the pool's kernel in its context at
    its sizes (``SearchDB.measured``) — and the stale goldens: each candidate faster than every golden row of its pool,
    as ``(gpu, pool name, candidate µs, golden µs)``. A faster candidate is no positive; its golden is re-recorded."""
    instances = [(SearchDB(), file_source("candidate", path), GoldenFile.load(path)) for path in candidates]
    for db, source, document in instances:
        import_measured(db, document, source)
    out, stale = [], []
    for pool in pools:
        ctx = pool_context(pool)
        rows = tuple(
            GoldenRow({str(k): str(v) for k, v in knobs.items()}, us, source)
            for db, source, _ in instances
            for knobs, us in db.measured(ctx, pool.kernel.exact_identity, bindings=pool.bindings)
        )
        stale.extend((pool.gpu, pool.name, row.us, pool.emmy_us) for row in rows if row.us < pool.emmy_us)
        out.append(replace(pool, candidates=rows) if rows else pool)
    return out, stale


def placement_pools(db: SearchDB, pools: list[GoldenPool]) -> list[GoldenPool]:
    """The kernels whose kernel-set forks the placement space ranks, each a pool whose one row is the kernel-set
    decision a golden took on it — ``PLACE`` seams cut or values kept, a ``REDUCE`` split or a ``LAYOUT`` — or no
    row where the golden took the fuse arm: every kernel a golden took a decision on, on the card and at the sizes it
    took it (``taken``; of several decisions on one kernel there, the fastest, and of those without a time the one over
    more seams), then every golden pool (a
    piece a cut minted included — it is a kernel with forks of its own, walked from its own definition). What the
    golden did is the label, and an arm the DB prices within measurement noise of the best one is right too
    (``GoldenPool.priced``, ``ranking.priced_arms``): of the decisions the card's own golden took, so what is right for
    a card does not depend on which other goldens the DB holds. Each pool carries the constant inputs its own file's
    program binds on the kernel at its sizes (the ``constant`` rows the import filed under the pool's source; a piece, or
    a target the file keeps no program for, has none and reads every input as an activation), so the
    placement walk offers the forks a deploy sees — the layout fork of a transposed weight among them."""
    kernels = {k.exact_identity: k for k in db.iter_kernels()}
    out: dict[tuple, tuple[GoldenPool, str]] = {}

    def add(pool: GoldenPool, source: str) -> None:
        out.setdefault((pool.kernel.exact_identity, pool.gpu, pool.regime, knobs_json(pool.bindings)), (pool, source))

    taken = sorted((decision for decision in db.iter_taken() if decision[-1].startswith("golden:")), key=lambda decision: -len(decision[4]))
    own: dict[str, set[tuple[str, str]]] = {}
    for gpu, _cc, kernel, _bindings, arm, *_ in taken:
        own.setdefault(gpu, set()).add((kernel, row_text(arm)))
    decided = []
    for gpu, cc, kernel, bindings, arm, cold_cache, precision, source in taken:
        row = GoldenRow({k: str(v) for k, v in arm.items()}, math.nan, source)  # a mark: a decision has no time
        pool = GoldenPool(gpu, divmod(cc, 10), regime_of(cold_cache, precision), kernels[kernel], bindings, (row,))
        times = db.priced_arms(pool_context(pool), kernel, bindings=bindings, held=own[gpu])
        decided.append((min((us for other, us in times if other == arm), default=math.inf), pool, source))
    for _us, pool, source in sorted(decided, key=lambda one: one[0]):
        add(pool, source)
    for pool in pools:
        add(replace(pool, rows=()), pool.rows[0].source)
    constants = db.constants()

    def priced(pool: GoldenPool, source: str) -> tuple[GoldenRow, ...]:
        ctx, kernel = pool_context(pool), pool.kernel.exact_identity
        whole = db.whole_time(ctx, kernel, bindings=pool.bindings)
        arms = [] if whole is None else [({}, whole)]
        arms += db.priced_arms(ctx, kernel, bindings=pool.bindings, held=own.get(pool.gpu, ()))
        return tuple(GoldenRow({k: str(v) for k, v in arm.items()}, us, source) for arm, us in arms)

    return [
        replace(
            pool,
            placement_constants=constants.get((source, pool.kernel.exact_identity, knobs_json(pool.bindings)), {}),
            priced=priced(pool, source),
        )
        for pool, source in out.values()
    ]


def kernel_sig(feats: Mapping) -> str:
    """The structural signature of a kernel: the digest of its ``S_*`` stamps (``features.stamps``; a whole
    feature row may be passed, the other columns are ignored)."""
    return digest(*sorted((k, float(v)) for k, v in feats.items() if k.startswith(STRUCT_PREFIX)))


def _group_features(task: tuple) -> list[dict]:
    """One measured group's feature rows — the work one worker process does for :func:`measured_groups`. ``task``
    is the group's regime and its rows, each beside its kernel's op."""
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    regime, rows = task
    with pinned_knobs(REGIME_PINS[regime]):  # a row's features are read in the regime it was measured under
        return [measured_features(row, kernel) for row, kernel in rows]


def measured_groups(rows, kernel_op: Callable, *, jobs: int = 1) -> tuple[list[MeasuredGroup], dict[str, int]]:
    """Measured ``perf`` rows (:class:`~..db.PerfRow`) as groups labelled with measured µs, keyed
    ``(gpu, kernel_sig, regime)`` — one group per set of configs that genuinely competed, plus a count
    of what was dropped and why. ``kernel_op`` gives a row its kernel's op, which the featurizer reads. ``jobs``
    featurizes that many groups side by side, one group per spawned worker process, in the groups' order.

    Each part of the key is load-bearing, and each has a plausible wrong answer:

    - **The kernel's own structural signature** (:func:`kernel_sig`). Two kernels of the same structure
      on the same card are ONE tuning problem whatever produced them, so their rows rank in one pool.
      Keying on where a decision was OFFERED instead gets it wrong in both directions: a site realized
      as several kernels files a piece beside the whole (the RTX 5090's rows once paired a 5.9 µs norm
      kernel with a 131 ms whole-op row), and one kernel reached from two sites is tuned twice.
    - **The precision regime and cache mode.** The regimes must not pool: fast math changes the code a kernel
      runs as, and a cold-cache launch times other memory traffic.
    - **``gpu``.** Cards never pool.

    Admission is :func:`~.admission.admission_reason`, failures excluded among the rest: the watchdog sentinel is
    a huge positive that any model gets right for free and that inflates every correlation over the pool.

    The counts are returned rather than logged because a report has to publish them: "Spearman 0.6 over
    340 groups" means something different when 143 rows were dropped than when none were. Reasons are
    keyed by their leading clause, as :func:`golden_pools` keys its own, so the two publish one vocabulary."""
    dropped: dict[str, int] = defaultdict(int)
    buckets: dict[tuple, list] = defaultdict(list)
    for r in rows:
        reason = admission_reason(r, shape_of(kernel_op(r)))
        if reason is not None:
            dropped[reason.split(":")[0]] += 1
        else:
            buckets[(r.gpu, kernel_sig(stamps(kernel_op(r))), regime_of(r.cold_cache, r.precision))].append(r)

    keys = sorted(buckets)
    for grp in buckets.values():
        grp.sort(key=lambda r: (r.kernel, knobs_json(r.knobs)))  # a pool's row order is its own, not the DB's
    tasks = [(regime, [(r, kernel_op(r)) for r in buckets[gpu, sig, regime]]) for gpu, sig, regime in keys]
    feats = progress.timed_map(
        _group_features,
        tasks,
        name="measured groups",
        jobs=jobs,
        unit="groups",
        mp_context=get_context("spawn"),
        describe=lambda task, _feats: {
            "kernel": name_of(task[1][0][0].kernel),
            "card": task[1][0][0].gpu,
            "regime": task[0] or "default",
            "rows": len(task[1]),
        },
        card=lambda task: task[1][0][0].gpu,
    )
    groups = []
    for (gpu, sig, regime), group_feats in zip(keys, feats, strict=True):
        key = f"{gpu}/{sig}" + (f" {regime}" if regime else "")
        groups.append(MeasuredGroup.from_measured(key, gpu, sig, [r.us for r in buckets[gpu, sig, regime]], group_feats))
    return groups, dict(dropped)


def export_dataset(
    db: SearchDB,
    *,
    source: str,
    pool_sample: int,
    seed: int,
    space: str = "schedule",
    jobs: int | None = None,
    candidates: Sequence[Path] = (),
) -> Dataset:
    """Every row of ``db`` as a dataset of one ``space``. The schedule space: the golden pools enumerated under
    their own card's context and packed (``sample`` candidates drawn per pool during enumeration, 0 for every
    row), each holding what the candidate files at ``candidates`` measured on its group (:func:`with_candidates`:
    the labeled negatives, and the stale goldens the dataset reports), and the measured pools. The placement
    space: each kernel's placement forks, the arms featurized and the golden's marked (:func:`placement_pools`),
    and no measured pools. Both carry the provenance — ``source``
    names the instance, the rest is what the rows and this checkout say. ``jobs`` worker processes enumerate the
    golden pools, walk the placement pools and featurize the measured pools side by side — the export's whole cost
    — ``EMMY_WORKERS`` by default."""
    from emmy import config  # noqa: PLC0415

    jobs = config.workers() if jobs is None else jobs
    with progress.phase("read golden pools"):
        kernel_op = kernel_ops(db)
        pools, dropped_golden = golden_pools(db, kernel_op)
    stale: list[tuple] = []
    if space == "placement":
        with progress.phase("read placement pools"):
            pools = placement_pools(db, pools)
        logger.info(
            "Walking the placement forks of %d kernels (%d decisions, %d at a time) ...", len(pools), sum(bool(p.rows) for p in pools), jobs
        )
        golden, skipped = build_placement_groups(pools, jobs=jobs)
        measured, dropped = [], {"golden": dropped_golden, "measured": {}}
    else:
        pools, stale = with_candidates(pools, candidates)
        logger.info("Building %d golden pools (each under its own card's context, %d at a time) ...", len(pools), jobs)
        golden, skipped = build_golden_groups(pools, sample=pool_sample, seed=seed, jobs=jobs)
        measured, dropped_measured = measured_groups(db.iter_perf_rows(backend="cuda"), kernel_op, jobs=jobs)
        dropped = {"golden": dropped_golden, "measured": dropped_measured}
    if (report := progress.current()) is not None:
        report.count(f"{space} pools", Counter(pool.gpu for pool in pools))
        report.count(f"{space} golden groups", Counter(group.gpu for group in golden))
        if measured:
            report.count(f"{space} measured groups", Counter(group.gpu for group in measured))
    provenance = {
        "source": source,
        "space": space,
        "sources": dict(sorted(db.perf_sources().items())),
        "candidates": dict(sorted(Counter(row.source for pool in pools for row in pool.candidates).items())),
        "pool_sample": pool_sample,
        "seed": seed,
        "feat_ver": FEATURIZER_VERSION,
        "compiler": repo_commit(),
    }
    return Dataset(golden, measured, skipped, dropped, provenance, stale)
