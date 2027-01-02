"""Enumerate and rank candidates for the goldens: the DB's golden pools (``db/export.golden_pools``)
as training groups (:func:`build_golden_groups`), its placement pools as groups of their kernel-set forks
(:func:`build_placement_groups`), and one program-backed record's own enumeration.


A golden pool is one kernel's schedule space on one card, in one precision regime, at one set of sizes,
together with the verified rows the golden files record in it. The dataset DB holds everything the pool needs
without lowering a golden's program: each kernel's re-lowerable definition (``kernel.loop_ir``, the loop body it
was formed from), the card and regime (``context``), the sizes (``perf.bindings``) and the golden's
schedule row. The pool is enumerated from the definition through the tile
lowering passes, the way the tuner enumerates a kernel's slice, and each golden row is found in it by its
schedule row's structural signature (``features.tile_signature``).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import get_context
from types import MappingProxyType

from emmy.compiler.context import Context
from emmy.compiler.pipeline.search import features
from emmy.compiler.pipeline.search.dataset.group import GoldenGroup, pack_features
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey, role_types
from emmy.compiler.pipeline.search.dataset.pool import GoldenPool, GoldenRow
from emmy.compiler.pipeline.search.dataset.shape import ShapeKey
from emmy.compiler.pipeline.search.pins import pinned_knobs
from emmy.compiler.pipeline.search.pool import Candidates, PoolSample
from emmy.compiler.pipeline.search.progress import timed_map

logger = logging.getLogger(__name__)


def pool_context(pool: GoldenPool) -> Context:
    """The context ``pool``'s rows were measured under: the recording card's own facts and the regime's pins,
    whatever card and pins this process runs with."""
    return Context.from_target(pool.cap, gpu_name=pool.gpu, precision=pool.pins)


def enumerate_graph(graph, ctx: Context, *, passes: Sequence[str] | None = None, prefer: Mapping | None = None) -> Candidates:
    """The planner's candidate enumeration for any ``graph`` — the SAME rows the scheduler's fork
    tree offers a live compile, captured by resolving the graph through ``passes`` (the whole pipeline
    to the kernel lowering by default; from the tile lowering for a kernel's definition, which the Loop passes
    would normalize into another kernel) with a decide that flattens the leaves of each schedule fork. Every leaf encodes one
    accepted classic ``Schedule`` with bare kernel keys and each scoped key at its site's route, which is exactly
    what ``tile_signature`` joins a golden against. A row names the knobs its kernel leaves open and no other, so
    the row of a kernel with one schedule names none. ``prefer`` is the schedule row the walk continues through where a fork
    offers it (a golden row's); the first leaf otherwise. The one live-fork capture the matmul offline fitter and record evaluator share.

    Returns :class:`~.pool.Candidates` — the rows beside what they were ranked among. Under
    ``ctx.pool_sample`` the rows are a DRAW (seeded descents through each schedule tree, the golden rows
    kept — ``PoolSample.draw``) and ``total`` is the draw's size; BOTH count the same population: distinct
    schedule-space stamps. Equal problems produce the same stamp, so their identical draw and total are
    collected once. With no sample the rows are every kernel's fork rows and ``total`` is ``len(rows)``."""
    from emmy.compiler.pipeline import KERNEL_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.fork import leaf_for, leaf_knobs  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import Run  # noqa: PLC0415
    from emmy.compiler.pipeline.search.policy.greedy import _schedule_fork  # noqa: PLC0415

    rows_of: dict[str, list[dict]] = {}  # a scheduled kernel's node -> its schedule rows
    # The sample's size sink is PER CALL: the enumerator writes each pool's exact size there as it
    # goes (a fork tree has no channel to return it through), so it is cleared before the walk and
    # read straight after.
    sample = ctx.pool_sample if ctx is not None else None
    if sample is not None:
        sample.totals.clear()
    seen_pools: set[str] = set()

    def decide(fp):
        node = fp.node_id if fp.match is not None else ""
        if rows_of.get(node):
            return _first(fp)  # a fork past the schedule of a kernel whose rows this walk already holds
        if sample is not None:
            # One contribution per schedule-space stamp, matching the totals sink's keyed dedupe:
            # an equal problem overwrites the same total, and appending its identical draw again
            # would make ``rows`` and ``total`` count different populations.
            opened = set(sample.totals) - seen_pools
            seen_pools.update(opened)
            if not opened:
                return _first(fp)
        if _schedule_fork(fp):
            rows_of[node] = [leaf_knobs(leaf) for leaf in fp.leaves()]
        preferred = leaf_for(fp.options, dict(prefer)) if prefer is not None else None
        return preferred[0] if preferred is not None else _first(fp)

    def _first(fp):
        # A pin may empty an early lazy branch while leaving a later sibling live. Walk to the
        # first complete leaf across the whole sibling set, matching the resolver's own traversal;
        # only an entirely empty fork means the schedule is not offered.
        option = next(fp.leaves(), None)
        if option is None:
            from emmy.compiler.pipeline.pipeline import NO_OPTION  # noqa: PLC0415

            return NO_OPTION
        return option

    terminal, _ = Run(pipeline=Pipeline.build(list(passes) if passes is not None else KERNEL_PASSES), ctx=ctx).resolve(graph, decide)
    rows = [row for node_rows in rows_of.values() for row in node_rows]
    if sample is None:
        # A fully pinned classic problem, or one with a single schedule, can collapse without opening a
        # policy-visible fork. Its row still belongs to the enumeration: read it from the realized kernel set
        # so multi-kernel structural targets expose every independently scheduled problem.
        from emmy.compiler.pipeline.knob import SCHEDULE_FAMILIES, family_of  # noqa: PLC0415
        from emmy.compiler.wire import kernel_tile  # noqa: PLC0415

        for node in terminal.nodes.values():
            if kernel_tile(node.op) is None:
                continue
            row = {key: value for key, value in node.op.knobs.items() if family_of(key) in SCHEDULE_FAMILIES}
            if row not in rows:
                rows.append(row)
        return Candidates(rows, len(rows))
    return Candidates(rows, sum(sample.totals.values()))


def enumerate_pool(pool: GoldenPool, ctx: Context) -> Candidates:
    """``pool``'s candidates: its kernel's definition at the pool's sizes through the tile and kernel lowering under
    the regime's pins alone — the wire is the kernel itself, so a live kernel-decision pin means nothing on it."""
    from emmy.compiler.pipeline import LOWERING_PASSES  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import unpinned_decisions  # noqa: PLC0415

    prefer = pool.rows[0].knobs if pool.rows else None
    with pinned_knobs(pool.pins), unpinned_decisions():
        return enumerate_graph(pool.kernel.program(pool.bindings), ctx, passes=LOWERING_PASSES[:-1], prefer=prefer)


def _shape_group(shape: ShapeKey) -> str:
    """A pool's cross-validation fold group: its ``ShapeKey`` with the two fields normalized away that
    separate pools sharing candidates.

    ``is_dyn`` because a symbolic kernel enumerates its static counterpart's candidates at the hint size — split
    them across folds and the fold model is scored on rows it trained on. ``is_warp`` because the fp16/fp32
    twins of one geometry are the same physical shape; their pools are disjoint, so this one is conservatism
    rather than necessity.

    ``kind`` and the extents stay: ``flash`` / ``softmax`` / ``rms_norm`` / ``fused`` are different kernels, not
    variants of one shape. The result is a string so it lands in the metrics file as-is."""
    return str(replace(shape, is_dyn=False, is_warp=False))


@dataclass
class _Packed:
    """One packed candidate pool and every golden found in it, before it becomes a :class:`GoldenGroup`."""

    pool: GoldenPool
    tier: str
    shape: str
    packed: tuple
    rows: int
    total: int
    goldens: list[int]
    negatives: list[int]
    measured: list[int]
    pools: list[GoldenPool]


def _pool_identity(gpu: str, tier: str, shape: str, packed) -> tuple:
    """A candidate pool's identity: everything about it except which golden pinned which row.

    Two enumerations belong in one group when this matches — the featurized pool is then byte-identical, so
    one enumeration's row index addresses the same row the other's does, and the goldens behind them are
    several verified answers to one question. The identity fields ride along with the matrix digest because
    they decide things the matrix does not: the regime (``dynamic``), the fold group (``shape``) and the
    report axes. Requiring them to agree can only hold two pools apart, never fuse two that differ."""
    names, matrix, dynamic = packed
    return (gpu, tier, shape, dynamic, names, hashlib.blake2b(matrix, digest_size=16).digest())


#: How much slower than the fastest verified row of its pool a verified row may measure and still train as a positive:
#: the spread two records of one row show across days on one card. A row measured beyond it — a verified row or a
#: candidate — is a labeled negative (:class:`~.prior.fit.catboost.CatBoostTrainer`).
POSITIVE_WITHIN = 1.1


#: glibc's ``malloc_trim``, which gives the heap a process freed back to the system; ``None`` off glibc.
_MALLOC_TRIM = getattr(ctypes.CDLL(None), "malloc_trim", None) if sys.platform == "linux" else None


def forget_kernels() -> None:
    """Empty the compiler's process-wide memos and give the freed heap back to the system: the body memos, with the
    Python wrappers of the statements they hold; the pieces a cut lifted; the walk of each kernel's decisions; the
    featurizer's schedule geometry. They serve a process that meets its kernels again. One that goes from kernel to
    kernel fills them to their bounds for nothing."""
    from emmy.compiler.pipeline.passes.tile._row import _WALKS, _lift_formed  # noqa: PLC0415
    from emmy.emmy_ir import clear_memos  # noqa: PLC0415

    clear_memos()
    _lift_formed.cache_clear()
    _WALKS.clear()
    features._GEOMETRY_MEMO.clear()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def _and_forget(fn: Callable, task):
    """``fn(task)``, with nothing of its kernel kept: a worker that kept each pool's grew by 12 MB a pool."""
    try:
        return fn(task)
    finally:
        forget_kernels()


def _enumerate_packed(task: tuple) -> tuple[_Packed | None, list[tuple[str, str, str]], str | None]:
    """One pool's share of :func:`build_golden_groups` — the work one worker process does: enumerate the pool
    under its own card's context, locate its golden rows among the candidates, featurize and pack them. ``task``
    is the pool, the rows its draw may not drop, and the draw's size and seed. Returns the packed pool (``None``
    when it opened no group), the golden rows that landed in no group as ``(gpu, name, reason)``, and the line to
    log for a pool that was skipped — logged by the caller, so the lines keep the pools' order whichever process
    did the work."""
    pool, keep_rows, sample, seed = task
    ctx = pool_context(pool)
    featurizer = features.Featurizer.of(ctx)
    # The sample rides a REPLACED Context; the pool stamp keys on the sample too, so a sampled
    # enumeration can never be mistaken for a live one.
    enum_ctx = ctx if sample <= 0 else replace(ctx, pool_sample=PoolSample(sample, seed, keep_rows))
    try:
        candidates = enumerate_pool(pool, enum_ctx)
    except ValueError as exc:
        # A definition the lowering does not take back — the reduce piece of a cross-CTA split re-offers the
        # split and mints the buffer it already holds — or sizes it cannot bind. The rows are counted, loudly.
        return None, [(pool.gpu, pool.name, "did not lower") for _ in pool.rows], f"did not lower — {exc}"
    rows = candidates.rows
    if len(rows) < 2:
        return None, [(pool.gpu, pool.name, "one schedule") for _ in pool.rows], "one schedule, nothing to choose"
    # Each golden row locates itself in the pool by schema-agnostic structural signature (free-axis slots +
    # reduce decomp + atom): the candidate rows use the native ``MOVE@element`` keys while a golden may
    # record legacy GEMM-letter keys, so comparing key-value tuples directly never matches.
    # A pool's positives are its fastest verified rows. A row measured slower than them by more than measurement
    # noise — a verified row another one beats, or a candidate — is a labeled negative; a candidate within the noise,
    # or faster (a stale golden), is neither. Every measured row stays out of the uniform draw.
    index = {}
    for i, r in enumerate(rows):
        index.setdefault(features.tile_signature(r), i)
    goldens, negatives, measured, skipped = [], [], [], []
    for verified, row in [*((True, row) for row in pool.rows), *((False, row) for row in pool.candidates)]:
        gidx = index.get(features.tile_signature(row.knobs))
        if gidx is None:
            if verified:
                skipped.append((pool.gpu, pool.name, f"golden not in {len(rows)} candidates"))
            continue
        measured.append(gidx)
        if row.us > POSITIVE_WITHIN * pool.emmy_us:
            negatives.append(gidx)
        elif verified:
            goldens.append(gidx)
    if not goldens:
        return None, skipped, f"golden not in {len(rows)} candidates"
    kernel = pool.kernel.op(pool.bindings)
    shape = ShapeKey.from_s_features(features.stamps(kernel))
    tier = "dyn" if shape.is_dyn else (shape.kind or ("warp" if shape.is_warp else "thread"))
    # Every feature the featurizer computes is packed: the featurizer is the one definition both priors train on.
    # Featurized under the pool's regime, as it was enumerated: what a schedule space offers depends on it.
    with pinned_knobs(pool.pins):
        feats = [featurizer.features(kernel, r) for r in rows]
    packed = _Packed(
        pool, tier, _shape_group(shape), pack_features(feats), len(rows), candidates.total, goldens, negatives, measured, [pool]
    )
    return packed, skipped, None


def describe_pool(pool: GoldenPool) -> dict:
    """A pool as one of a phase's slowest tasks names it (``progress.timed_map``): its kernel, card, regime and
    sizes."""
    return {"kernel": pool.kernel.name, "card": pool.gpu, "regime": pool.regime or "default", "sizes": dict(pool.bindings)}


def _describe_packed(task: tuple, result: tuple) -> dict:
    """One golden pool as the slowest tasks list it: the pool, and how many schedule rows it enumerated — ``rows``,
    the rows drawn and featurized, and ``total``, what the group records it was ranked among."""
    entry, _missed, note = result
    out = describe_pool(task[0])
    if entry is not None:
        out.update(rows=entry.rows, total=entry.total)
    elif note is not None:
        out["skipped"] = note
    return out


def build_golden_groups(
    pools: Sequence[GoldenPool],
    *,
    sample: int = 0,
    seed: int = 0,
    kernel: str | None = None,
    jobs: int = 1,
) -> tuple[list[GoldenGroup], list[tuple[str, str, str]]]:
    """Enumerate each golden pool (``db/export.golden_pools``), pin its golden rows, and featurize every
    candidate, as :class:`GoldenGroup` records (name, tier, card, pinned rows, every feature the featurizer
    computes per row; ``key`` is ``"<gpu>/<pool name>"``, suffixed ``#2``, ``#3``, … when one name
    opens several distinct pools). The second return is the golden rows that did NOT land in a group, as
    ``(gpu, name, reason)``, so metrics can count every golden row the pools hold.

    **A group is a candidate pool, not a golden.** Several golden rows can land on one pool — a shape
    recorded under two names, or recorded twice — and they then share ONE group, each contributing a row to
    its golden set. Each pool is enumerated, featurized and packed once, then folded by :func:`_pool_identity`
    with any other pool that packed identically; every group is built knowing all of its goldens.

    A pool is enumerated under its OWN card's context and regime (:func:`pool_context`): the golden set spans
    cards that differ in compute capability AND in SM count at the same cap, so both the candidate enumeration
    (cp.async / TMA tiers gate on cap) and the ``H_*`` / ``D_*`` occupancy features must use the recording
    card's regime for the rank objective to match the deployed per-card featurization. The base features are
    the context's and the kernel's stamps, computed from its definition.

    ``sample`` draws that many complete rows per pool DURING enumeration (0 enumerates every row) by seeded
    descents through the pool's schedule tree — a pure function of the tree and ``(sample, seed)`` — and every
    golden row recorded on the pool's card and regime is reached by its own descent whatever the draw picks,
    so a golden that misses its pool still means what it always meant: a pin or dtype mismatch.

    ``kernel`` keeps only pools whose kernel's name contains it — a narrowing VIEW, for iterating on one kernel
    without paying for the rest. Each retained pool's rank is unchanged by it: the keep-set is computed over every
    pool given, so a pool retains the same rows under the same draw; what changes is the group and positive counts,
    so only an unfiltered run compares against a fit.

    ``jobs`` enumerates that many pools side by side, one pool per worker process: a pool's draw is a pure function
    of its tree and the seed, so any process draws the same rows, and the results are folded in the pools' order,
    so the groups and their ``#N`` suffixes are the same at any count. One process by default — the suite runs
    its own workers — and the CLI asks for every core."""
    groups: list[GoldenGroup] = []
    skipped: list[tuple[str, str, str]] = []
    key_counts: dict[str, int] = {}
    matched = 0
    # The keep-set spans every pool of a card and regime: the rows a sample may not drop are every golden
    # row recorded there, so two pools that turn out to be one retain identical rows and merge.
    keeps: dict[tuple, set] = defaultdict(set)
    if sample > 0:
        for pool in pools:
            rows = (*pool.schedule_rows(), *(row.knobs for row in pool.candidates))
            keeps[(pool.gpu, pool.regime)].update(tuple(sorted(row.items())) for row in rows)
    tasks = []
    for pool in pools:
        if kernel is not None and kernel not in pool.kernel.name:
            continue
        if not pool.kernel.formed:
            skipped.extend((pool.gpu, pool.name, "kernel formed from no loop op") for _ in pool.rows)
            continue
        tasks.append((pool, tuple(sorted(keeps.get((pool.gpu, pool.regime), ()))), sample, seed))
    # Spawned: the one start method every platform has, and a fresh interpreter per worker, so what a worker
    # imports is the whole contract (the kernel definition imports the IR it decodes with).
    results = timed_map(
        partial(_and_forget, _enumerate_packed),
        tasks,
        name="golden pools",
        jobs=jobs,
        mp_context=get_context("spawn"),
        describe=_describe_packed,
        card=lambda task: task[0].gpu,
    )
    packed_pools: dict[tuple, _Packed] = {}
    for (pool, *_), (entry, missed, note) in zip(tasks, results, strict=True):
        skipped.extend(missed)
        if note is not None:
            logger.warning("  !! %s: %s", pool.name, note)
        if entry is None:
            continue
        matched += len(entry.goldens)
        # Two pools can still pack identically — the same kernel recorded at two sizes it does not depend on.
        # Fold those together, so a pool is one group however many times it was recorded.
        identity = (pool.regime, _pool_identity(pool.gpu, entry.tier, entry.shape, entry.packed))
        found = packed_pools.get(identity)
        if found is None:
            packed_pools[identity] = entry
        else:
            found.goldens.extend(entry.goldens)
            found.negatives.extend(entry.negatives)
            found.measured.extend(entry.measured)
            found.pools.append(pool)

    # Every pool now knows every golden in it, so each becomes ONE group whose labels are final at
    # construction. The ``#N`` suffix keeps ``Group.key`` unique (``cv.run_folds`` keys its train accumulator
    # on it) and is spent per POOL in first-appearance order, so goldens that merged never claim one.
    for entry in packed_pools.values():
        key_str = f"{entry.pool.gpu}/{entry.pool.name}"
        key_counts[key_str] = n = key_counts.get(key_str, 0) + 1
        groups.append(
            GoldenGroup.over(
                key_str if n == 1 else f"{key_str}#{n}",
                entry.pool.name,
                entry.tier,
                entry.pool.gpu,
                entry.shape,
                entry.packed,
                entry.goldens,
                entry.total,
                pools=entry.pools,
                negatives=entry.negatives,
                measured=entry.measured,
            )
        )
    logger.info(
        "  %d matched goldens over %d candidate pools (%d beyond one golden per pool)",
        matched,
        len(groups),
        matched - len(groups),
    )
    return groups, skipped


PLACEMENT_PASSES = ("tile/lift", "tile/cut")


@dataclass(frozen=True)
class PlacementFork:
    """One kernel-set fork as the walk saw it: its domain's tier, whether the kernel it decides has a symbolic axis
    (``dynamic``: a piece a cut leaves may be static under a symbolic root, and is its own regime), each arm's feature
    row and its label (``fuse`` or the seams an arm cuts or keeps, ``unsplit`` or a split's width, a layout), the
    arms on the golden's path (``positives``) and the arm the walk itself took (``pick``)."""

    tier: str
    dynamic: bool
    feats: list[dict]
    labels: list[str]
    positives: list[int]
    pick: int


def _place_ballot(
    leaves: list, rows: list[dict], identity: str, pending: Counter | None, continued: frozenset[str]
) -> tuple[list[int], list[str], list]:
    """A placement fork's ballot as ``(positives, labels, carved)``: the arms on the golden's path, every arm's
    label, and per arm the pieces it carves — the kernels it leaves that are pending or that the golden cut in its
    turn (``continued``) — by exact identity with multiplicity. ``pending`` is what the golden's kernel set still
    holds below this kernel: ``None`` where the golden cut nothing here, which keeps the kernel whole, as does a
    kernel that is itself a pending piece. Otherwise an arm is positive when it carves something, and no pending
    kernel more often than the set holds it; the other kernels it leaves carry the walk on, owing what is left. An arm
    leaving exactly the pending kernels is positive instead of those (a complete natural cut over its single seams).
    No positive: the golden's kernel set is not reached one seam at a time from here. Equivalent cuts may spell
    different seams, which is why a piece counts by identity and never by spelling."""
    fused = next(i for i, row in enumerate(rows) if "fuse" in row.values())
    seams = [set(row) for row in rows]
    labels = ["fuse" if i == fused else " ".join(sorted(k.removeprefix("PLACE@") for k in seams[i])) for i in range(len(rows))]
    carved: list = [None] * len(rows)
    if pending is None or identity in pending:
        return [fused], labels, carved
    whole: dict[int, Counter] = {}
    for i in range(len(rows)):
        if i == fused:
            continue
        pieces = features.kernel_pieces(leaves[i].expand()[0])
        whole[i] = Counter(key for op, _ in pieces if (key := op.identity_key(with_io=True)))
        carved[i] = Counter({key: n for key, n in whole[i].items() if key in pending or key in continued})
    complete = [i for i in whole if whole[i] == pending]
    positives = complete or [
        i for i in whole if carved[i] and Counter({key: n for key, n in carved[i].items() if key not in continued}) <= pending
    ]
    return positives, labels, carved


def _resolve_placement(pool: GoldenPool, ctx: Context, decide):
    """The pool's program (its constant inputs restored) resolved through the lift and the cut pass under ``decide``,
    with the pool's regime pinned and every kernel-decision pin withdrawn."""
    from emmy.compiler.ir.base import ConstantOp  # noqa: PLC0415
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import Run  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import unpinned_decisions  # noqa: PLC0415

    with pinned_knobs(pool.pins), unpinned_decisions():
        program = pool.kernel.program(pool.bindings)
        for name, wire in pool.placement_constants.items():
            program.nodes[name].op = ConstantOp.from_wire(wire)
            program.inputs.remove(name)
        terminal, _trace = Run(pipeline=Pipeline.build(list(PLACEMENT_PASSES)), ctx=ctx).resolve(program, decide)
    return terminal


def _recorded_kernel_set(
    pool: GoldenPool, ctx: Context, decisions: Mapping[object, dict], unmatched: list[str]
) -> tuple[Counter, frozenset[str]]:
    """The kernel set the golden left below the pool's kernel, by exact identity with multiplicity, and the kernels
    it cut on the way there. The walk that follows the golden ends in it: at a placement fork it takes the decision
    recorded on the kernel (:func:`_decision_on`), whatever seams it names (``pins.spelled_arm``); a kernel with no decision
    stays fused, and every kernel stays unsplit and
    folded, since a cut is decided before either. A kernel whose recorded cut is not on offer (a stale spelling)
    is named in ``unmatched`` and kept whole."""
    from emmy.compiler.pipeline.pipeline import NO_OPTION, _structural_domain  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import KERNEL_SET_DOMAINS, decided, spelled_arm  # noqa: PLC0415

    cut: set[str] = set()

    def decide(fp):
        leaves = list(fp.leaves())
        if not leaves:
            return NO_OPTION
        if KERNEL_SET_DOMAINS.get(_structural_domain(fp.options)) != "place" or len(leaves) < 2:
            return leaves[0]
        root = fp.root_op.with_io(fp.match.graph, fp.match.root)
        identity = root.identity_key(with_io=True)
        arm = spelled_arm(fp, _decision_on(root, pool, decisions))
        if arm is None:
            unmatched.append(identity[:12])
            return leaves[0]
        if decided(arm[1]):
            cut.add(identity)
        return arm[0]

    terminal = _resolve_placement(pool, ctx, decide)
    left = Counter(key for op, _ in features.kernel_pieces(terminal) if (key := op.identity_key(with_io=True)))
    return left, frozenset(cut)


def walk_placement(
    pool: GoldenPool,
    ctx: Context,
    decisions: Mapping[object, dict],
    prior=None,
    *,
    own: bool = False,
    priced: Mapping = MappingProxyType({}),
) -> tuple[list[PlacementFork], list[str]]:
    """One pool's kernel-set forks (``pins.KERNEL_SET_DOMAINS``: placement cuts, cross-CTA and carry splits,
    layouts), in walk order, and the kernels whose recorded decision the walk could not take (a stale spelling, or
    a kernel set no single-seam walk reaches). The walk cuts one seam at a time, as a deploy with no recorded route
    does: where the golden cut the pool's kernel, an arm is positive when it carves a piece of the kernel set the
    golden left (:func:`_recorded_kernel_set`), and each kernel it leaves that the set does not hold yet re-enters the
    walk owing what is still to carve, until it is itself a piece of that set and stays whole; a split or layout
    fork's positive is the arm the golden recorded on that kernel (``decisions``: a kernel's exact identity to the kernel-set arm
    recorded on it; unsplit and folded where none is). An arm carving a kernel the golden cut on the way to its
    set is positive too: that kernel's own fork carries the walk on. The walk takes the first positive at every
    fork, or the seam the golden cut that kernel at where that one is positive (a seam of a piece is offered at the
    kernel it was carved from too), so its forks are the dataset's groups; a placement ``prior`` records at each of
    them the arm it ranks first, which a deploy would take there. The measurements in ``priced`` (:func:`priced_arms`)
    judge the golden's arms (:func:`_judged`): an arm within noise of the best one is positive too, since which of the
    two a golden recorded was the draw of one run, and a recorded arm beyond it is not. They do not steer the walk.
    ``own`` keeps only the forks of the pool's own
    kernel and the placement forks of the kernels its cut leaves to cut further, which is all a reproduction verdict
    reads."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline.fork import leaf_knobs  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import NO_OPTION, _structural_domain  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import KERNEL_SET_DOMAINS, decided, spelled_arm  # noqa: PLC0415

    featurizer = features.Featurizer.of(ctx)
    forks: list[PlacementFork] = []
    unmatched: list[str] = []
    # The seams each recorded decision cuts or keeps, with their values, by its kernel's identity.
    cuts = {identity: decided(arm) for identity, arm in decisions.items()}
    cuts = {identity: keys for identity, keys in cuts.items() if keys}
    recorded, continued = (
        _recorded_kernel_set(pool, ctx, decisions, unmatched) if pool.kernel.exact_identity in cuts else (None, frozenset())
    )
    # What the golden's kernel set still holds below a kernel the walk cuts further, by its graph node id.
    pending: dict[str, Counter] = {}

    def decide(fp):
        leaves = list(fp.leaves())
        if not leaves:
            return NO_OPTION
        tier = KERNEL_SET_DOMAINS.get(_structural_domain(fp.options))
        if tier is None or len(leaves) < 2:
            return leaves[0]
        root = fp.root_op.with_io(fp.match.graph, fp.match.root)
        identity = root.identity_key(with_io=True)
        owed = recorded if identity == pool.kernel.exact_identity else pending.get(fp.match.root_node_id)
        if own and identity != pool.kernel.exact_identity and (tier != "place" or owed is None):
            return leaves[0]
        rows = [leaf_knobs(leaf) for leaf in leaves]
        carved: list = []
        if tier == "place":
            positives, labels, carved = _place_ballot(leaves, rows, identity, owed, continued)
            if not positives:
                unmatched.append(identity[:12])
                return leaves[0]
        else:
            # A split or layout fork offers one kernel-set decision per arm; the first arm keeps the kernel as it is.
            arm = spelled_arm(fp, _decision_on(root, pool, decisions))
            chosen = next((i for i, leaf in enumerate(leaves) if arm is not None and leaf is arm[0]), None)
            if chosen is None:
                unmatched.append(identity[:12])
                chosen = 0
            positives = [chosen]
            labels = [" ".join(str(v) for v in row.values() if v) or "unsplit" for row in rows]
        # Featurized as a deploy featurizes them (``policy/greedy.kernel_set_ranking``): an arm that keeps the kernel
        # leaves the kernel itself.
        feats = [
            featurizer.features(root, row, pieces=leaf.expand()[0] if leaf.structural else root)
            for leaf, row in zip(leaves, rows, strict=True)
        ]
        followed = positives[0]
        if tier == "place" and len(positives) > 1:
            # A seam is named by its content, so the seam a piece of this kernel was cut at is offered here too, and
            # cutting it first leaves other kernels than the golden's. Where the golden cut this kernel at one of the
            # positive seams, the walk follows that one.
            arm = spelled_arm(fp, _decision_on(root, pool, decisions))
            followed = next((i for i in positives if arm is not None and leaves[i] is arm[0]), followed)
        recorded_here, known = _decision_on(root, pool, decisions), _on_kernel(root, pool, priced) or ()
        positives = _judged(fp, leaves, positives, followed, recorded_here, known if len(known) > 1 else ())
        if not recorded_here and not known and not leaves[followed].structural:
            # The golden cut its way to this kernel and holds neither a time nor a decision of it: nothing says that
            # keeping it whole is right, or that it finishes.
            return leaves[followed]
        pick = followed if prior is None else min(range(len(leaves)), key=prior.mean_scores_features(feats).__getitem__)
        forks.append(PlacementFork(tier, ShapeKey.from_s_features(features.stamps(root)).is_dyn, feats, labels, positives, pick))
        if tier == "place" and carved[followed] is not None:
            left = owed - carved[followed]
            fragment = leaves[followed].expand()[0]
            for node_id, node in fragment.nodes.items():
                if isinstance(node.op, TileOp) and (
                    (key := node.op.with_io(fragment, node).identity_key(with_io=True)) in continued or key not in owed
                ):
                    # A piece the golden cut in its turn, or one the set does not hold yet, is cut further; the
                    # splice promotes a piece onto the buffer it replaces.
                    pending[node_id] = pending[node_id.removesuffix("__placed")] = left
        return leaves[followed]

    _resolve_placement(pool, ctx, decide)
    return forks, unmatched


def placement_decisions(pools: Sequence[GoldenPool], like: GoldenPool) -> dict[object, dict]:
    """Recorded kernel-set arms (``PLACE`` seams cut or values kept, a ``REDUCE`` split, a ``LAYOUT``) in ``like``'s
    card, precision regime and sizes, by what tells the kernel: its exact identity, and :func:`_told_by_key`."""
    return _by_kernel(pools, like, lambda pool: pool.rows[0].knobs if pool.rows else None)


def priced_arms(pools: Sequence[GoldenPool], like: GoldenPool) -> dict[object, tuple[GoldenRow, ...]]:
    """The priced arms (``GoldenPool.priced``) of every kernel one is known of, in ``like``'s card, precision
    regime and sizes, by what tells the kernel, as :func:`placement_decisions`."""
    return _by_kernel(pools, like, lambda pool: pool.priced or None)


def _by_kernel(pools: Sequence[GoldenPool], like: GoldenPool, of: Callable) -> dict:
    """What ``of`` gives for each of ``pools`` in ``like``'s card, precision regime and sizes, by the kernel's exact
    identity and by :func:`_told_by_key`; a pool it gives ``None`` for is left out."""
    held = [
        (pool, value)
        for pool in pools
        if (value := of(pool)) is not None
        and (pool.gpu, pool.regime) == (like.gpu, like.regime)
        and all(like.bindings.get(name) == size for name, size in pool.bindings.items())
    ]
    by_key = {_told_by_key(pool.kernel.exact_identity, pool.kernel.op): value for pool, value in held}
    return {told: value for told, value in by_key.items() if told} | {pool.kernel.exact_identity: value for pool, value in held}


def _judged(fp, leaves: Sequence, positives: list[int], followed: int, decision: dict, priced: Sequence[GoldenRow]) -> list[int]:
    """The arms of a fork that are right, of the ``positives`` a golden recorded and what ``priced`` knows of its kernel,
    by the rule of a schedule pool (:data:`POSITIVE_WITHIN`): an arm priced within noise of the best price is right,
    and the golden's is not where its own price is beyond it. An arm with a piece nobody timed has no price: it is never
    right by this rule, and never wrong. A price is of the arm it spells at this fork (``pins.spelled_arm``), while the
    fork it was taken at still lies ahead (``pins.fork_ahead``), as the greedy pick reads it; the golden's is that of
    its whole ``decision`` or of the arm the walk ``followed`` for it."""
    from emmy.compiler.pipeline.search.pins import fork_ahead, spelled_arm  # noqa: PLC0415

    prices: dict[int, float] = {}
    ahead = [row for row in priced if fork_ahead(fp.root_op, row.knobs)]
    for row in ahead:
        arm = spelled_arm(fp, row.knobs)
        for i, leaf in enumerate(leaves):
            if arm is not None and leaf is arm[0]:
                prices[i] = min(prices.get(i, row.us), row.us)
    bound = POSITIVE_WITHIN * min((row.us for row in ahead), default=0.0)
    near = [i for i, us in prices.items() if us <= bound]
    own = min(
        [row.us for row in ahead if decision and row.knobs == decision] + [prices[i] for i in (followed,) if i in prices], default=bound
    )
    return sorted({*(positives if own <= bound or not near else ()), *near})


#: What tells a kernel apart from its text, by its exact identity (:func:`_told_by_key`).
_TOLD: dict[str, tuple | None] = {}


def _told_by_key(identity: str, op: Callable) -> tuple | None:
    """What two kernels that are one kernel written two ways share where their buffers fill the same roles, as
    ``SearchDB.same_as`` tells them: the key, each buffer's label and its type. ``None`` for a kernel with no key.
    ``op`` gives the kernel, and is called once for an exact ``identity``."""
    if identity not in _TOLD:
        kernel = op()
        key = KernelKey.of(kernel)
        told = key.key is not None and None not in key.labels
        _TOLD[identity] = (key.key, key.labels, tuple(role_types(kernel))) if told else None
    return _TOLD[identity]


def _decision_on(root, pool: GoldenPool, decisions: Mapping[object, dict]) -> dict:
    """The kernel-set arm recorded on the kernel ``root`` the walk of ``pool`` stands at, or none. A piece is found by
    its key where no decision has its exact identity: a buffer between two pieces is named by the cuts that led to it,
    and the body's order follows that name where two loads are alike but for their buffer."""
    return _on_kernel(root, pool, decisions) or {}


def _on_kernel(root, pool: GoldenPool, held: Mapping):
    """What ``held`` (:func:`_by_kernel`) has for the kernel ``root`` the walk of ``pool`` stands at, or ``None``."""
    identity = root.identity_key(with_io=True)
    if identity in held or identity == pool.kernel.exact_identity:
        return held.get(identity)
    told = _told_by_key(identity, lambda: root)
    return held.get(told) if told else None


def _walk_packed(task: tuple) -> tuple[list[GoldenGroup], list[tuple[str, str, str]], str | None]:
    """One pool's share of :func:`build_placement_groups` — the work one worker process does: walk the pool under
    its own card's context and pack each fork as a group. ``task`` is the pool, the recorded kernel-set
    decisions and the priced arms in its card, regime and sizes. Returns the groups, the pool's skips as ``(gpu, name, reason)``, and
    the line to log for a pool that did not lower — logged by the caller, so the lines keep the pools' order
    whichever process did the work."""
    pool, decisions, priced = task
    try:
        forks, unmatched = walk_placement(pool, pool_context(pool), decisions, priced=priced)
    except ValueError as exc:
        # The same definition the schedule enumeration does not take back (``build_golden_groups``): the
        # reduce piece of a cross-CTA split re-offers the split and mints the buffer it already holds.
        return [], [(pool.gpu, pool.name, "did not lower")], f"did not lower — {exc}"
    skipped = [(pool.gpu, pool.name, f"recorded cut not reached on {', '.join(unmatched)}")] if unmatched else []
    if not forks:
        return [], [*skipped, (pool.gpu, pool.name, "no kernel-set fork")], None
    shape = _shape_group(ShapeKey.from_s_features(features.stamps(pool.kernel.op(pool.bindings))))
    groups = []
    for n, fork in enumerate(forks, 1):
        key = f"{pool.gpu}/{pool.name}" + (f"@{n}" if n > 1 else "")
        tier = "dyn" if fork.dynamic else fork.tier
        groups.append(
            GoldenGroup.over(
                key, pool.name, tier, pool.gpu, shape, pack_features(fork.feats), fork.positives, len(fork.feats), pools=(pool,)
            )
        )
    return groups, skipped, None


def build_placement_groups(pools: Sequence[GoldenPool], *, jobs: int = 1) -> tuple[list[GoldenGroup], list[tuple[str, str, str]]]:
    """Enumerate each placement pool's kernel-set forks and pack them as :class:`GoldenGroup` records, one per
    fork, in its domain's tier (``pins.KERNEL_SET_DOMAINS``; ``dyn`` for a symbolic kernel): the arms the cut pass
    offers unpinned (keep fused, one seam each, the full-projection cut; unsplit and each split width; each
    layout), each featurized from the kernels it leaves (:meth:`~.features.Featurizer.features`), with the
    golden's arms marked. The second return is the pools that produced no group, as ``(gpu, name, reason)``.

    A placement pool's one row is the kernel-set decision recorded on its kernel — ``PLACE`` seams cut or values
    kept, a ``REDUCE`` split or a ``LAYOUT``; none: the golden took the fuse arm. The walk runs the tile lift and
    the cut pass only (``PLACEMENT_PASSES``) and cuts one seam at a time, as a deploy with no recorded route does
    (:func:`walk_placement`): a several-seam decision is the kernel set it left, and every fork on the way to that
    set is a group — the kernel's, then that of each kernel a cut leaves on the way, until it is itself a piece of the
    set — with
    the arms carving pieces of it marked. A piece's own fork, where it stays whole, is a group too, as is a split
    or layout fork with the arm the decision names marked, and the first arm marked where nothing was recorded. A
    kernel set no single-seam walk reaches is counted out by name: a deploy cannot take it either. ``jobs`` walks that
    many pools side by side, one pool per worker process, as :func:`build_golden_groups` enumerates."""
    groups: list[GoldenGroup] = []
    skipped: list[tuple[str, str, str]] = []
    tasks = []
    for pool in pools:
        if not pool.kernel.formed:
            skipped.append((pool.gpu, pool.name, "kernel formed from no loop op"))
            continue
        tasks.append((pool, placement_decisions(pools, pool), priced_arms(pools, pool)))
    results = timed_map(
        partial(_and_forget, _walk_packed),
        tasks,
        name="placement pools",
        jobs=jobs,
        mp_context=get_context("spawn"),
        describe=lambda task, result: {**describe_pool(task[0]), "forks": len(result[0]), "arms": sum(g.total for g in result[0])},
        card=lambda task: task[0].gpu,
    )
    for (pool, *_), (found, missed, note) in zip(tasks, results, strict=True):
        if note is not None:
            logger.warning("  !! %s: %s", pool.name, note)
        groups.extend(found)
        skipped.extend(missed)
    logger.info("  %d kernel-set forks over %d pools (%d skipped)", len(groups), len(pools), len(skipped))
    return groups, skipped
