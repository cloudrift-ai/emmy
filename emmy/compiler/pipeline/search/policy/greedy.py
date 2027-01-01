"""The greedy compile pick — :func:`greedy_decide`, a ``Run.resolve`` decide
factory choosing one **complete** leaf via direct evidence or the prior, else option-0.

This is the deterministic pick for ``compile`` / ``run`` and the assembled-graph
lowering. It is NOT a search and not
a ``Search`` policy: there is no frontier to rank, no tree, no benching — a
deterministic resolution is a fold over the pipeline (at each fork, a pure
function of ``(options, op, prior)``, argmin, continue), so its process state
is :meth:`Run.resolve`'s returned trace, never accumulated policy attributes.

**Evaluate complete rows.** A branch carries only a partial schedule, so a prior cannot score it as
though it were a complete row. Measured rows descend to their exact spelling;
otherwise greedy scores the complete offered rows and chooses the argmin — streamed off the
lazy walk in bounded chunks (:func:`_stream_tiers`), so the scan is O(chunk) memory however large
the pool, and bounded in descent work by the cold-pool budget except when one complete path itself
has a larger declared bound: that pool gets exactly one descent attempt. A pool whose minted size
bound exceeds :data:`_POOL_BUDGET` is ranked over a deterministic drawn subset of its complete rows
instead of walked at full length. Sampling complete rows is not branch substitution — no branch is
ever scored as a stand-in for the schedules it contains — and the argmin is global again the moment
evidence exists, because measured rows descend directly whatever the pool size.

**Greedy is ranked by evidence and by nothing else.** Measured rows first — the tune DB's rows,
the golden rows in scope imported among them (``golden.evidence``), compared on µs alone — then
the fitted prior; every measured row is a
recording of something that ran. There is no hand-written step: no leaf is
promoted, demoted, withheld or given a head start here, and no fallback
default is chosen for being safe. Where nothing measured and no prior speaks
the pick degenerates to the enumeration's first leaf, which carries no meaning
and can be arbitrarily slow. That is the accepted cost of the rule, not a
defect to patch: a bad unmeasured pick is fixed by measuring (a tune, a benched
golden row) or by fitting the prior better, never by teaching this module a
preference — or refused outright under strict evidence
(:func:`_require_evidence`), which raises :class:`EvidenceError` for a fork
no measurement decides.

**Kernel-set forks follow the same rule, and are decided before any schedule.** Every measured
row of the kernel spells one offered arm (:func:`~emmy.compiler.pipeline.search.pins.spelled_arm`):
a schedule row the fused / unsplit arm — the kernel it decorates ran that way — and every
kernel-set decision the tune DB stores on the exact kernel (a routing row) its cut or split,
priced from the pieces' own rows (``SearchDB.priced_arms``) while the fork it was taken at still
lies ahead of the kernel (:func:`~emmy.compiler.pipeline.search.pins.fork_ahead`) — a decision the
kernel has taken left another kernel, and prices that one. :func:`_route_candidates` turns them
into candidates priced at those µs, nothing installed on the kernel, and the fastest wins. With no
measured arm the placement prior ranks the arms by the kernels each leaves
(:func:`kernel_set_ranking`). No arm is scheduled to decide the fork: the pieces an arm mints are
brand-new kernels, decided at their own forks from their own rows.

**A measurement can also DISQUALIFY.** The measured sources above all RANK, and a
ranking needs a latency — which a ``bench_fail`` row does not have, only the
watchdog's timeout sentinel. Those rows are still a recording of something that
ran (or failed to), so they are read, but as an elimination rather than a score:
where every measured variant of one kernel failed, an arm that leaves that kernel
is off the kernel-set ballot while another arm remains. Still evidence, still no
preference — the alternative is that an all-failed kernel has no ``ok`` row,
therefore no evidence at all, and falls through to the prior as though nothing
were known about it. That is how DeepSeek-V4's post block kept a fused arm whose
every benched variant hung. A failure of a kernel, or of a piece one of its cuts
leaves, also takes the keep-whole arm off that kernel's fork (:func:`kernel_set_ranking`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from typing import TYPE_CHECKING

from emmy import config
from emmy.compiler.graph import Graph
from emmy.compiler.pipeline.fork import iter_leaves, leaf_for, leaf_knobs, leaves_for, parallel_descent_rows, parallel_expand
from emmy.compiler.pipeline.knob import schedule_pin_fingerprint
from emmy.compiler.pipeline.search.features import Featurizer, kernel_pieces
from emmy.compiler.wire import kernel_bindings, kernel_identity, kernel_tile

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.pipeline import ForkPoint


def tile_identity(knobs: dict) -> frozenset:
    """The blocklist key for a pick — its canonical tuning-knob view
    (:func:`~emmy.compiler.pipeline.knob.tuning_knob_items`: marker booleans dropped,
    values stringified) as a hashable set.
    Computed identically for a greedy leaf's fork knobs (or a splice's decision knobs) and
    for the trace entry of the pick a retry blocklists — the same dict, read at the fork and
    recorded by the resolve — so :func:`greedy_decide` can skip a leaf that already failed
    ``validate(ctx)`` downstream (the smem / thread-budget gate). The terminal node's own knob
    row is NOT that key: a later pass may stamp it with a knob no leaf spells."""
    from emmy.compiler.pipeline.knob import tuning_knob_items  # noqa: PLC0415

    return frozenset(tuning_knob_items(knobs))


#: The open :func:`evidence_reads` blocks, innermost last.
_READS: list[set[str]] = []


@contextmanager
def evidence_reads() -> Iterator[set[str]]:
    """Collect into the yielded set the exact identity of every kernel whose measured evidence a greedy compile inside
    the block looks up: its schedule rows, its failures and the kernel-set decisions stored on it. Beside the routing
    rows those decisions reach, nothing else of the evidence can move what such a compile picks, so a cache of its
    result stays valid while their rows are unchanged (``backend.pack``)."""
    seen: set[str] = set()
    _READS.append(seen)
    try:
        yield seen
    finally:
        del _READS[next(i for i, open_ in enumerate(_READS) if open_ is seen)]


def note_reads(kernels: Iterable[str | None]) -> None:
    """Record ``kernels`` in every open :func:`evidence_reads` block: what a compile reads, or what a cached compile
    read when it ran."""
    for kernel in kernels:
        if kernel is not None:
            for seen in _READS:
                seen.add(kernel)


def _read(kernel: str | None) -> str | None:
    """``kernel``, recorded as read (:func:`note_reads`)."""
    note_reads((kernel,))
    return kernel


def _tile_blocked(fork_knobs: dict, blocked: set[frozenset]) -> bool:
    """True if a leaf's complete knob row matches a blocklisted tile. Only a leaf
    fork carries every identity knob, so a partial (branch) fork — whose identity
    is a strict subset — never equals a full-row entry and is never skipped."""
    return tile_identity(fork_knobs) in blocked


# ---------------------------------------------------------------------------
# ``greedy_decide`` — the greedy pick as a ``Run.resolve`` decide callback.
# ``Pipeline.run`` routes through this.
# ---------------------------------------------------------------------------

# Sentinel distinguishing "load the global prior lazily on the first fork"
# (the ``Pipeline.run`` default) from an explicitly injected prior — which may
# legitimately be ``None`` (= no prior, option-0 emission order).
_LOAD_PRIOR = object()


@lru_cache(maxsize=1)
def _load_prior_cached(path_str: str):  # noqa: ARG001 — the arg is the cache key
    """The prior for one weights artifact path — the process-wide memo behind
    :func:`_load_prior_safe`. ``maxsize=1`` evicts on any key change. The deploy path only
    *reads* this prior (``mean_scores_features``), so one shared instance is safe across the
    ~96 program compiles of a serve boot."""
    from emmy.compiler.pipeline.search.prior import load_prior  # noqa: PLC0415

    return load_prior()


def _load_prior_safe():
    """Load the one prior, memoized per process on the offline weights path. Best-effort: any
    load failure → ``None`` → emission order (option-0) — a bad/missing prior must never break
    compile."""
    try:
        from emmy import config  # noqa: PLC0415

        return _load_prior_cached(str(config.offline_path() or ""))
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=1)
def _load_placement_prior():
    """The placement prior the shipped ``weights/placement.json`` names, memoized per process; ``None``
    when the file is absent or does not load, and then every kernel-set fork no measured arm decides takes its first
    arm."""
    from emmy.compiler.pipeline.search.prior import OfflinePrior  # noqa: PLC0415
    from emmy.compiler.pipeline.search.prior.offline import default_file  # noqa: PLC0415

    try:
        prior = OfflinePrior(path=str(default_file("placement")))
    except Exception:  # noqa: BLE001
        return None
    return prior if prior.space == "placement" else None


def kernel_set_ranking(fp: ForkPoint, prior, failed: set[str]) -> list:
    """A kernel-set fork's arms by the placement prior, best first — keep the kernel whole and every cut, split or
    layout the pass offers — each featurized from the kernels it leaves (``Featurizer.features``), exactly as the
    arms of the placement dataset the prior was fit on (``ranking.walk_placement``). An arm that leaves a kernel
    whose every measured variant failed (``failed``, ``SearchDB.failed``) is off the ballot while another arm
    remains. With no ``prior`` the arms left stay in the order offered, and equally scored arms keep that order. The
    first is the greedy compile's pick where no arm is measured; a tune measures the rest in this order.

    A failure also rules out keeping the kernel whole wherever it or a piece one of its cuts leaves failed: each
    piece computes part of its parent, and a kernel that never finished does not finish inside a bigger one. That
    outranks the arms rule: a cut that leaves a failed piece stays on the ballot when no other cut does, because that
    piece meets its own fork and is cut there."""
    from emmy.compiler.pipeline.pipeline import _is_structural_option  # noqa: PLC0415

    leaves = fp.flat()
    if len(leaves) == 1:
        return leaves  # a pin, or legality, left one arm: nothing to rank
    root = fp.root_op.with_io(fp.match.graph, fp.match.root)
    # The exact identity of every piece of every arm is computed only to be looked up among the failed.
    parallel_expand([o for o in leaves if _is_structural_option(o)], workers=config.workers(), identities=bool(failed))
    pieces = [_leaf_graph(o) if _is_structural_option(o) else root for o in leaves]
    live = list(range(len(leaves)))
    if failed:
        left = [[_read(kernel_identity(op)) for op, _ in kernel_pieces(piece)] for piece in pieces]
        if any(key in failed for kept in left for key in kept):
            live = [i for i in live if _is_structural_option(leaves[i])] or live
        live = [i for i in live if not any(key in failed for key in left[i])] or live
    if prior is None:
        return [leaves[i] for i in live]
    featurizer = Featurizer.of(fp.ctx)
    scores = prior.mean_scores_features([featurizer.features(root, leaf_knobs(leaves[i]), pieces=pieces[i]) for i in live])
    return [leaves[live[j]] for j in sorted(range(len(live)), key=scores.__getitem__)]


def _find_decided_leaf(fp, want: dict) -> object | None:
    """The leaf carrying exactly the memoized row ``want`` — the row-directed descent
    (``ForkPoint.find``: the schedule root re-sourced to the row, so the walk is one path), held
    to an exact match at the leaf. ``None`` when no leaf matches — emission drift between two
    offers of one key — and the caller re-decides."""
    hit = fp.find(want)
    return hit[0] if hit is not None and hit[1] == want else None


def _leaf_graph(leaf: object) -> Graph:
    """The ``Graph`` behind a raw, concrete, or deferred structural leaf."""
    if isinstance(leaf, Graph):
        return leaf
    option = getattr(leaf, "option", None)
    return option if option is not None else leaf.expand()[0]


def _decision_key(fp: ForkPoint, blocked: dict | None) -> tuple | None:
    """The decision memo's key for one schedule fork, or ``None`` where the memo does not apply.

    GREEDY-ONLY and scoped to one greedy compile (``GreedyStrategy.run``, every attempt of it), because a
    decision is a CONCLUSION over evidence — MCTS must explore, and evidence moves between compiles. Within one
    compile the DB is the same object and the pick is deterministic, so N same-shape kernels — 28 identical
    per-layer matmuls — decide once and the rest replay by tree descent instead of a flatten-and-score, and a
    retry decides again only where its blocklist changed.

    ``TileOp``-rooted forks only, keyed on the enumeration's MINTED pool identity
    (:attr:`~emmy.compiler.pipeline.fork.Fork.pool_id` — the enumeration's minted stamp: the
    variant key + hints + pins + the sample identity). One minting site, one spelling; the memo
    fails safe on anything the stamp cannot see, because a replayed row that no longer decodes
    (``_find_decided_leaf`` → ``None``) simply re-decides. A fork carrying no stamp
    (offered outside the schedule enumeration) falls back to the kernel's variant key
    (``identity_key`` with io + knobs) + pins. The rule identity separates two
    forks offered on one op, and the node's blocklist CONTENT keys the validate-retry path — a
    retry with a blocked tile is a different decision."""
    from emmy.compiler.ir.tile.ir import TileOp  # noqa: PLC0415

    if not isinstance(fp.root_op, TileOp):
        return None
    pid = next((p for o in fp.variants if (p := getattr(o, "pool_id", None)) is not None), None)
    rule = fp.match.rule
    node_blocked = blocked.get(fp.node_id) if blocked else None
    return (
        getattr(getattr(rule, "pass_", None), "name", None),
        getattr(rule, "name", None),
        pid if pid is not None else (fp.root_op.identity_key(with_io=True, with_knobs=True), schedule_pin_fingerprint()),
        frozenset(node_blocked) if node_blocked else frozenset(),
    )


def _kernel_set_key(fp: ForkPoint, blocked: dict | None) -> tuple | None:
    """The decision memo's key for a kernel-set fork, or ``None`` for any other fork and a root with no identity. Scoped as
    :func:`_decision_key` is, to one greedy compile: the root's exact variant (identity with io and knobs) at its
    sizes under the live pins offers one ballot of each domain, which the same DB decides the same way, so a retry
    decides again only where it retired one of the fork's cuts."""
    from emmy.compiler.pipeline.knob import family_pins  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import _choice_knobs, _structural_domain  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import KERNEL_SET_DOMAINS  # noqa: PLC0415

    domain = _structural_domain(fp.options)
    if _schedule_fork(fp) or domain not in KERNEL_SET_DOMAINS:
        return None
    identity = fp.root_op.identity_key(with_io=True, with_knobs=True)
    if identity is None:
        return None
    rule = fp.match.rule
    node_blocked = blocked.get(fp.node_id) if blocked else None
    if node_blocked:
        # Only the blocked entries that are this fork's own cuts count, read off the whole offer (the caller keys it
        # before a retired cut leaves it): a piece that writes the root's output keeps the root's node, so the node's
        # blocklist also holds that piece's refused schedule rows, which this fork never offers.
        cuts = {tile_identity(_choice_knobs(option, option, fp.root_op)) for option in fp.splices}
        node_blocked = node_blocked & cuts
    return (
        "kernel-set",
        getattr(getattr(rule, "pass_", None), "name", None),
        getattr(rule, "name", None),
        domain,  # one kernel meets its placement, layout and split forks in turn, each a decision of its own
        identity,
        tuple(sorted(kernel_bindings(fp.root_op).items())),
        family_pins("PLACE", kernels=True),
        family_pins("LAYOUT", kernels=True),
        schedule_pin_fingerprint(),
        frozenset(node_blocked) if node_blocked else frozenset(),
    )


def _replayed_arm(fp: ForkPoint, receipt: dict) -> object | None:
    """The one offered leaf whose decided knobs are ``receipt``, else the arm that takes that decision (a recurrence's
    cut of its steps is offered as no leaf), or ``None`` and the fork decides again."""
    from emmy.compiler.pipeline.pipeline import _option_receipt  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import spelled_arm  # noqa: PLC0415

    matches = [option for option in fp.flat() if _option_receipt(option, fp.root_op.knobs) == receipt]
    if matches:
        return matches[0] if len(matches) == 1 else None
    spelled = spelled_arm(fp, receipt)
    return spelled[0] if spelled is not None and _option_receipt(spelled[0], fp.root_op.knobs) == receipt else None


def _evidence_key(db, op) -> tuple[str | None, dict, bool]:
    """The kernel the DB's rows of ``op`` are under, recorded as read, ``op``'s sizes as that kernel names them, and
    whether its buffers stand in the same order: ``op``'s own exact identity and bindings, or those of the stored
    kernel it is (:meth:`SearchDB.same_as`). In another order only the cuts named by key apply to ``op``."""
    kernel, bindings, in_order = op.identity_key(with_io=True), kernel_bindings(op), True
    found = db.same_as(op) if db is not None and kernel is not None else None
    if found is not None:
        kernel, sizes, in_order = found
        bindings = {sizes.get(name, name): value for name, value in bindings.items()}
    return _read(kernel), bindings, in_order


def _measured(db, ctx, kernel: str | None, bindings: dict, in_order: bool = True) -> list[tuple[dict, float]]:
    """The clean measurements of ``kernel`` at ``bindings`` a compile under ``ctx`` may deploy
    (``SearchDB.measured``): the tune DB's own rows and the golden rows in scope, imported among them before the
    compile picks (``evidence.evidence_db``). None with no DB, for an op no kernel stands behind, or for a stored
    kernel in another order (:func:`_evidence_key`)."""
    return db.measured(ctx, kernel, bindings=bindings, in_order=in_order) if db is not None and kernel is not None else []


def _kernel_rows(db, ctx, op) -> list[tuple[dict, float]]:
    """The measured rows of the kernel ``op`` realizes (:func:`~emmy.compiler.wire.kernel_tile`), at its sizes."""
    tile = kernel_tile(op)
    return _measured(db, ctx, *(_evidence_key(db, tile) if tile is not None else (_read(kernel_identity(op)), {})))


def _db_measured_pick(measured: list[tuple[dict, float]], rows: list[dict]) -> tuple[int, float] | None:
    """Measured-evidence argmin over candidate knob rows against ``measured``, the rows the DB holds
    for the kernel the candidates schedule, each row counted for the candidates it vouches for
    (:func:`~emmy.compiler.pipeline.knob.evidence_row_vouches`: the candidate realizes every schedule knob the row
    names, a site the candidate lacks among them). Every indexed row was measured in this compile's
    regime, so the argmin over matching rows is the answer. This keeps a config tune measured fastest
    from losing deploy to an unmeasured model extrapolation.
    """
    from emmy.compiler.pipeline.knob import canonical_row_key, evidence_row_vouches  # noqa: PLC0415

    row_key: dict[int, tuple] = {}  # i → canonical_row_key(rows[i]), computed at most once

    def key_of(i: int) -> tuple:
        if i not in row_key:
            row_key[i] = canonical_row_key(rows[i])
        return row_key[i]

    def better(us: float, i: int, cur: tuple[int, float] | None) -> bool:
        # Tie on µs (one measured row matching several candidates) breaks by the
        # candidates' canonical content, never their enumeration order.
        return cur is None or us < cur[1] or (us == cur[1] and key_of(i) < key_of(cur[0]))

    best: tuple[int, float] | None = None
    for i, cand in enumerate(rows):
        cand_tun = {k: str(v) for k, v in cand.items()}
        for row_tun, us in measured:
            # A row counts as evidence when the candidate realizes every schedule knob it names; knobs the
            # candidate decides and the row leaves out are free (``evidence_row_vouches``).
            if not evidence_row_vouches(cand_tun, row_tun):
                continue
            if better(us, i, best):
                best = (i, us)
    return best


def _warn_disjoint_evidence(measured: list[tuple[dict, float]], node_id: str, n_rows: int) -> None:
    """Warn when a fork's candidate set is DISJOINT from its measured evidence:
    the DB holds rows for this kernel, yet :func:`_db_measured_pick` matched none of them
    against any offered candidate. That condition is exactly "the tune measured a schedule tier
    the deploy did not offer" — the model then extrapolates over an
    evidence-free candidate set, which shipped gemma o_proj on a scalar tile
    16x its own measured mma rows (the stale-placeholder offer gap). A cold
    compile (no rows for the kernel at all) stays silent — extrapolation
    is expected there."""
    if measured:
        logger.warning(
            "deploy: node %r has %d measured DB row(s) for its kernel, but none matches any of the "
            "%d offered candidates — the tune measured a schedule tier this compile did not offer; falling back to "
            "the model prediction. Investigate the enumeration (offer gates) for this kernel.",
            node_id,
            len(measured),
            n_rows,
        )


def _schedule_fork(fp: ForkPoint) -> bool:
    """Whether ``fp`` decides one kernel's schedule (its options carry the enumeration's ``pool_id``
    stamp) rather than which kernels exist (the cut pass's placement / split fork)."""
    return any(getattr(o, "pool_id", None) is not None for o in fp.options)


class EvidenceError(RuntimeError):
    """Raised under strict evidence (``config.strict_evidence``) when a fork must be decided and
    no measured row — tune DB or golden — vouches for any of its candidates."""


def recurrence_unmeasured(fp: ForkPoint) -> object | None:
    """THE POLICY for a kernel that runs a recurrence itself: where none of its placement arms is measured, the pick
    is the cut of its steps (``steps_apart``), each recurrence the kernel of its own steps. An arm that keeps a
    recurrence inside a kernel is taken on evidence or a pin, never by the placement prior alone: the prior was fit
    on no such arm, and its pick kept a Gated DeltaNet chunk whole while recomputing the solve's value for every
    cell of the chunk's state, past the watchdog. No size or speed bounds it. ``None`` for any other fork, a fork the
    pins decided (it offers one arm, not the ballot whose first arm is the fuse), and for a kernel the schedule can
    launch once a step (``_row.launched``), whose steps no cut takes apart unmeasured."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import one_step  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._subroutine import arm, steps_apart  # noqa: PLC0415

    tile = fp.root_op
    ballot = len(fp.options) > 1 and dict(getattr(fp.options[0], "knobs", {})) == {"PLACE": "fuse"}
    if not ballot or not isinstance(tile, TileOp) or not tile.own_buffers or one_step(tile) is not None:
        return None
    want = {seam.spelling: "cut" for seam in steps_apart(tile)}
    return arm(fp.match.root, want) if want else None


def _require_evidence(fp: ForkPoint, why: str) -> None:
    """Under strict evidence, refuse to decide ``fp`` by anything but a measurement."""
    from emmy import config  # noqa: PLC0415

    if not config.strict_evidence():
        return
    name = getattr(fp.root_op, "name", None) or fp.node_id
    raise EvidenceError(
        f"strict evidence: kernel {name!r} (node {fp.node_id!r}) has no measured evidence for its {fp.match.rule.name} fork "
        f"({why}) — record it with `emmy run --golden PATH --bench`, tune it, or load a golden that covers it"
    )


def _route_candidates(fp: ForkPoint, db) -> list[tuple[object, float]]:
    """The measured arms at this kernel-set fork: one ``(option, µs)`` per measured row of
    the kernel that spells an arm on the ballot
    (:func:`~emmy.compiler.pipeline.search.pins.spelled_arm`) — a schedule row the fused /
    unsplit arm, since the kernel it decorates ran that way — and one per kernel-set decision the
    DB stores on this kernel that its pieces' rows price at the fork's bindings
    (:meth:`SearchDB.priced_arms`), while the fork it was taken at still lies ahead of the kernel
    (:func:`~emmy.compiler.pipeline.search.pins.fork_ahead`). The option is the cut pass's own
    offer; the pieces it mints are brand-new kernels whose own forks consult their own rows. Where
    the DB's kernel is this one in another order, the time it ran whole in joins any arm priced so, as the price of
    keeping it whole. A schedule fork has none."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import _structural_domain  # noqa: PLC0415
    from emmy.compiler.pipeline.search.db import cell_text  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import fork_ahead, spelled_arm  # noqa: PLC0415

    root = fp.root_op
    if not isinstance(root, TileOp) or root.op is None or _schedule_fork(fp):
        return []
    if _structural_domain(fp.options) not in (("PLACE",), ("REDUCE",)):
        return []
    kernel, bindings, in_order = _evidence_key(db, root)
    measured = _measured(db, fp.ctx, kernel, bindings, in_order)
    if db is not None and kernel is not None:
        arms = db.priced_arms(fp.ctx, kernel, bindings=bindings, in_order=in_order)
        measured.extend((arm, us) for arm, us in arms if fork_ahead(root, arm))
    out: list[tuple[object, float]] = []
    for row, us in measured:
        arm = spelled_arm(fp, row)
        if arm is not None:
            out.append((arm[0], us))
    if db is not None and db.has_perf(fp.ctx):
        # Pricing a splice builds its pieces; a regime with no measurement prices none, and a cut offering
        # dozens of seams would otherwise realize every one of them to learn that.
        # A cut that adds a buffer of a shape no measured kernel has is priced by none, so it is not built to learn it.
        cells, splices = db.cells(fp.ctx), []
        for splice in fp.splices:
            cell = cell_text(splice.cell()) if getattr(splice, "cell", None) is not None else None
            if cell is None or cell in cells:
                splices.append(splice)
            else:
                note_reads((cell,))
        parallel_expand(splices, workers=config.workers())
        out.extend((splice, us) for splice in splices if (us := _pieces_price(splice, fp.ctx, db)) is not None)
    if out and not in_order and (us := db.whole_time(fp.ctx, kernel, bindings=bindings)) is not None:
        # No row of a kernel in another order is read, but a cut must not win for that: a row that names nothing spells
        # the arm that keeps the kernel whole.
        out.append((spelled_arm(fp, {})[0], us))
    return out


def _layout_candidates(fp: ForkPoint, db) -> list[tuple[object, float]]:
    """Price each storage-layout arm from every kernel the decision leaves: the kernel it leaves this root as (its
    measured rows, and the kernel-set decisions stored on it whose fork still lies ahead of it,
    :func:`~emmy.compiler.pipeline.search.pins.fork_ahead`) plus every other reader of the arm's constants the decision
    settles with it (``_layout.layout_readers``), each as the kernel the arm's layout leaves it, all-or-nothing — the
    layout is the program's, so a price that covered one reader would price a decision nobody measured."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline.knob import family_of  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._layout import layout_readers, reader_kernel  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import _is_structural_option, _structural_domain  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import fork_ahead  # noqa: PLC0415
    from emmy.compiler.pipeline.search.slice import single_node_graph  # noqa: PLC0415

    if _structural_domain(fp.options) != ("LAYOUT",):
        return []
    names = tuple(dict.fromkeys(key.partition("@")[2] for option in fp.options for key in option.knobs if family_of(key) == "LAYOUT"))
    readers = layout_readers(fp.match.graph, fp.match.root, names)
    out = []
    for option in fp.options:
        structural = _is_structural_option(option)
        graph = _leaf_graph(option) if structural else single_node_graph(fp.match.graph, fp.node_id)
        nodes = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
        if len(nodes) != 1:
            continue
        tile = nodes[0].op.with_io(graph, nodes[0])
        kernel, bindings, in_order = _evidence_key(db, tile)
        if kernel is None:
            continue
        # The kernel the arm leaves: a structural arm's fresh kernel, or the root carrying this fork's folded receipt.
        left = tile if structural else option.expand()[0]
        times = [us for _, us in _measured(db, fp.ctx, kernel, bindings, in_order)]
        if db is not None:
            arms = db.priced_arms(fp.ctx, kernel, bindings=bindings, in_order=in_order)
            times.extend(us for arm, us in arms if fork_ahead(left, arm))
        if not times:
            continue
        total = min(times)
        source = tuple(key.partition("@")[2] for key, value in option.knobs.items() if value == "source")
        for node in readers:
            reader = reader_kernel(fp.match.graph, node, source)
            own, sizes, in_order = _evidence_key(db, reader)
            prices = [us for _, us in _measured(db, fp.ctx, own, sizes, in_order)]
            if db is not None and (us := db.best_per_op_time(fp.ctx, own, bindings=sizes, in_order=in_order)) is not None:
                prices.append(us)
            if db is not None and source and not node.op.placement_decided:
                # A reader whose placement is still open meets its cut fork before its layout fork, as it stands: a
                # cut recorded on it there prices its cut path, whose pieces take the settled layout at their own forks.
                current = node.op.with_io(fp.match.graph, node)
                key, sizes, in_order = _evidence_key(db, current)
                arms = db.priced_arms(fp.ctx, key, bindings=sizes, in_order=in_order)
                prices.extend(us for arm, us in arms if any(family_of(str(name)) == "PLACE" for name in arm))
            if not prices:
                break
            total += min(prices)
        else:
            out.append((option, total))
    return out


def _pieces_price(splice: object, ctx: Context, db) -> float | None:
    """A splice's price as the sum of its pieces' best rows (:meth:`SearchDB.best_per_op_time`), each piece
    named by the exact identity it carries once spliced, all-or-nothing — the price a routing row gets, for
    an arm whose pieces were benched with no routing row recorded (a sweep's split)."""

    fragment = _leaf_graph(splice)
    total = 0.0
    for node in fragment.nodes.values():
        if node.op.identity_key(with_io=True) is None:  # no body: no kernel (an arm's worker computed this one)
            continue
        piece = node.op.with_io(fragment, node)
        kernel, bindings, in_order = _evidence_key(db, piece)
        us = db.best_per_op_time(ctx, kernel, bindings=bindings, in_order=in_order) if kernel is not None else None
        if us is None:
            return None
        total += us
    return total


def _direct_measured_pick(fp: ForkPoint, blocked, db) -> tuple[object, dict, float] | None:
    """Descend directly to the fastest offered tune-DB row.

    Evidence rows already spell complete schedules, so scoring branch representatives would be
    both slower and less exact. Expansions are memoized across records; each tree branch is opened
    at most once during the lookup.
    """
    from emmy.compiler.pipeline.knob import canonical_row_key  # noqa: PLC0415

    node_blocked = blocked.get(fp.node_id) if blocked else None

    def offered(records):
        # ``leaf_for`` descends only the branches that admit the row (``Fork.admits``): a family
        # the row leaves undecided is free here as everywhere, so a partial row still reaches its
        # leaf whatever the pool size — the one path that does not depend on the cold-pool budget.
        ordered = sorted(records, key=lambda item: (item[1], canonical_row_key(item[0])))
        skip = (lambda knobs: _tile_blocked(knobs, node_blocked)) if node_blocked is not None else None
        for record, price in ordered:
            if (hit := fp.find(record, skip=skip)) is not None:
                return hit[0], hit[1], float(price)
        return None

    records = _kernel_rows(db, fp.ctx, fp.root_op) if db is not None else None
    return offered(records) if records else None


#: Leaves scored per batch in the streamed scan: large enough to amortize CatBoost's per-``predict``
#: overhead (its batched surface exists because per-row calls pay it N times), small enough that the
#: transient row dicts stay bounded — the flat 486k-row pools this replaces held ~GBs of them at once.
_CHUNK = 4096

#: The cold-pool budget: a pool whose minted size bound (``Fork.pool_bound`` — Π of the per-node
#: option tuples, legality only shrinks it) exceeds this is not walked at full length on a cold
#: deploy. The research-class fused terms enumerate millions of legal schedules, and a model
#: argmin over all of them buys nothing a bounded sample doesn't: the cold pick only needs a
#: REASONABLE kernel — the optimal one comes from evidence (a tune, a benched golden row), which
#: the measured descent deploys directly regardless of pool size.
_POOL_BUDGET = 65_536


def _descent_sample(options, pool_id: str, node_blocked) -> list[dict]:
    """The knob rows of up to ``EMMY_POOL_DRAW`` complete leaves of a cold pool, drawn by
    :func:`~emmy.compiler.pipeline.fork.parallel_descent_rows` seeded on the pool identity on
    ``EMMY_WORKERS`` processes, blocklisted rows retried. Duplicates are kept (a repeat costs a scoring
    slot, never a wrong pick). Structural options never appear here — the caller samples only the variant side."""
    from emmy import config  # noqa: PLC0415

    skip = None if node_blocked is None else (lambda leaf: _tile_blocked(leaf_knobs(leaf), node_blocked))
    return parallel_descent_rows(options, draw=config.pool_draw(), seed=pool_id, skip=skip, workers=config.workers())


def _near(options, row: dict, names: Sequence[str], searched: set[tuple]) -> Iterator[dict]:
    """The rows of the tree that differ from ``row`` in the knobs ``names`` of at most two families. The worker inventory
    and every tile of a kernel move together, so one knob at a time stops short of the best. ``searched`` holds what stood
    fixed in the searches so far: the rows near two of the best are mostly the same."""
    from emmy.compiler.pipeline.knob import family_of  # noqa: PLC0415

    families = list(dict.fromkeys(family_of(name) for name in names))
    for pair in combinations(families, 2) if len(families) > 1 else [families]:
        fixed = tuple((name, str(row.get(name))) for name in names if family_of(name) not in pair)
        if (pair, fixed) in searched:
            continue
        searched.add((pair, fixed))
        open_knobs = {name for name in names if family_of(name) in pair}
        yield from (knobs for _, knobs in leaves_for(options, {name: value for name, value in row.items() if name not in open_knobs}))


def _argmin(scores: list[float], rows: list[dict]) -> tuple[int, float]:
    """The lowest score's index and score, ties broken by :func:`~emmy.compiler.pipeline.knob.canonical_row_key`
    (candidate content, never enumeration order — an order-broken tie flips the deployed kernel per boot). Two
    stages: the key is a canonicalizing sort over the whole row, so it is spelled only for the tied rows."""
    from emmy.compiler.pipeline.knob import canonical_row_key  # noqa: PLC0415

    lo = min(scores)
    ties = [j for j, score in enumerate(scores) if score == lo]
    return (ties[0] if len(ties) == 1 else min(ties, key=lambda j: canonical_row_key(rows[j]))), lo


def _stream_tiers(fp: ForkPoint, the_prior, node_blocked, db) -> tuple[object, dict | None, float | None, str | None]:
    """The deploy evidence hierarchy over a schedule pool, in ONE streamed walk.

    The lazy walk is not free — each branch expansion re-spells its schedule step, and on the
    research-class pools (a 486k-row explicit-mask softmax term) the walk itself costs minutes —
    so this scan walks exactly once, like the flatten it replaces, and evaluates every source
    chunk-wise as the leaves go by: the evidence index's measured best (tune DB rows and golden
    rows) and the model score, each folded into its own running best. The PRIORITY is applied
    after the stream ends (index > model); the one behavioral trade is that the model's scoring runs even
    when a later chunk turns up evidence — acceptable because measured forks are normally decided
    upstream by the direct measured descent, never here. The pick is EXACTLY the flattened argmin: every source
    breaks ties by candidate content (``canonical_row_key``), never enumeration order, so
    per-chunk winners folded through a running ``(price, key)`` min are chunk-invariant.

    A pool whose minted size bound exceeds :data:`_POOL_BUDGET` is not walked: the scan ranks a
    deterministic drawn subset (:func:`_descent_sample` — seeded uniform descents, legal complete rows
    only), then the rows near the best of each kind (:func:`_near`), until no better one of a kind is found.
    The pick is the argmin over what was reached, not over the pool: nearly always the model's best row, and
    in any case the same for almost every seed. The bound multiplies the choices of
    every knob, so it stands hundreds of times above the pool of a product, which is therefore searched
    and not walked too: that is the cheaper way.

    ``(leaf, None, None, None)`` is the degenerate plain return (≤1 leaf, or every leaf
    blocklisted — no score, no decision memo); ``(leaf, knobs, price, tier)`` is the ranked pick,
    ``tier`` being ``"evidence"`` (a measured row decided) or ``"model"``."""
    from emmy.compiler.pipeline.knob import canonical_row_key, family_of  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import NO_OPTION  # noqa: PLC0415

    featurizer = Featurizer.of(fp.ctx)
    measured = _kernel_rows(db, fp.ctx, fp.root_op) if db is not None else []
    # Per-source running bests: (price, canonical_row_key, leaf, knobs).
    best_db: tuple | None = None
    best_model: tuple | None = None

    def fold(best: tuple | None, chunk: list, got: tuple[int, float] | None) -> tuple | None:
        if got is None:
            return best
        i, price = got
        key = (price, canonical_row_key(chunk[i][1]))
        if best is None or key < (best[0], best[1]):
            return (price, key[1], chunk[i][0], chunk[i][1])
        return best

    def scan(chunk: list) -> list[float]:
        nonlocal best_db, best_model
        rows = [knobs for _, knobs in chunk]
        if measured:
            best_db = fold(best_db, chunk, _db_measured_pick(measured, rows))
        scores = the_prior.mean_scores_features([featurizer.features(fp.root_op, knobs) for knobs in rows])
        best_model = fold(best_model, chunk, _argmin(scores, rows))
        return scores

    opts = fp.options
    # The cold-pool budget: a pool whose minted bound exceeds _POOL_BUDGET is sampled by seeded
    # descents instead of walked — the sources below then rank the drawn complete rows exactly as
    # they would the full pool. An empty draw fails explicitly: walking the full oversized pool
    # would silently discard the bound. Report the empty subtree to the resolver so it can keep
    # walking the current rule batch; returning a partial branch would violate the prior's
    # complete-row contract.
    bound = next((b for o in opts if (b := getattr(o, "pool_bound", None)) is not None), None)
    drawn = None
    if bound is not None and bound > _POOL_BUDGET:
        pid = next((p for o in opts if (p := getattr(o, "pool_id", None)) is not None), "")
        drawn = _descent_sample(opts, pid, node_blocked)
        if not drawn:
            return NO_OPTION, None, None, None
        # A row spells only the sites its own choices leave open, so two rows may name different knobs.
        names = [name for name in dict.fromkeys(name for row in drawn for name in row) if len({str(row.get(name)) for row in drawn}) > 1]
    n_leaves = n_live = 0
    first: tuple | None = None
    chunk: list = []
    if drawn is not None:
        # A drawn row comes back without its leaf (``parallel_descent_rows``): only the one picked is built.
        first, n_leaves = (None, drawn[0]), len(drawn)
        # The best row of each kind so far, as ``(score, its values of ``names``, row)``. A kind is which tiles and
        # reductions a row sets: a tiled row is more than two families away from an untiled one, so neither leads to the
        # other. The best one not searched around yet is searched next.
        tiled = [name for name in names if family_of(name) in ("TILE", "REDUCE")]
        best_of: dict[tuple, tuple] = {}
        seen: set[tuple] = set()
        searched: set[tuple] = set()
        around: set[tuple] = set()
        rows: Iterable[dict] | None = drawn
        while rows is not None:
            fresh = {tuple(str(row.get(name)) for name in names): row for row in rows}
            live = [(key, row) for key, row in fresh.items() if key not in seen]
            seen |= fresh.keys()
            if node_blocked is not None:
                live = [each for each in live if not _tile_blocked(each[1], node_blocked)]
            n_live += len(live)
            for start in range(0, len(live), _CHUNK):
                part = live[start : start + _CHUNK]
                scores = scan([(None, row) for _, row in part])
                for score, (key, row) in zip(scores, part, strict=True):
                    kind = tuple(bool(row.get(name)) for name in tiled)
                    if kind not in best_of or (score, key) < best_of[kind][:2]:
                        best_of[kind] = (score, key, row)
            best = min((each for each in best_of.values() if each[1] not in around), key=lambda each: each[:2], default=None)
            rows = None if best is None else _near(opts, best[2], names, searched)
            around |= {best[1]} if best is not None else set()
    for leaf, knobs in () if drawn is not None else ((leaf, leaf_knobs(leaf)) for leaf in iter_leaves(opts)):
        n_leaves += 1
        if first is None:
            first = (leaf, knobs)
        if node_blocked is not None and _tile_blocked(knobs, node_blocked):
            continue
        n_live += 1
        chunk.append((leaf, knobs))
        if len(chunk) >= _CHUNK:
            scan(chunk)
            chunk = []
    if n_leaves == 0:
        return NO_OPTION, None, None, None

    def built(leaf, knobs):
        if leaf is not None:
            return leaf
        hit = leaf_for(opts, knobs)
        if hit is None or hit[1] != knobs:
            raise RuntimeError(f"drawn row {knobs} does not build back to its own leaf at {fp.node_id}")
        return hit[0]

    if n_leaves == 1 or n_live == 0:
        return built(*first), None, None, None
    if chunk:
        scan(chunk)
    if best_db is not None:
        return built(best_db[2], best_db[3]), best_db[3], best_db[0], "evidence"
    _warn_disjoint_evidence(measured, fp.node_id, n_live)
    return built(best_model[2], best_model[3]), best_model[3], best_model[0], "model"


def greedy_decide(
    blocked: dict[str, set[frozenset]] | None = None,
    *,
    prior: object = _LOAD_PRIOR,
    placement_prior: object = _LOAD_PRIOR,
    db: object | None = None,
    unranked: frozenset[str] = frozenset(),
    memo: dict | None = None,
) -> Callable[[ForkPoint], object]:
    """The greedy compile pick as a :meth:`Run.resolve` ``decide`` callback, in two kinds of decision that never
    price one through the other.

    A **kernel-set fork** — a placement cut, a split, a storage layout (``pins.KERNEL_SET_DOMAINS``) — is decided
    from what its arms are: the fastest measured arm (:func:`_route_candidates`, :func:`_layout_candidates`),
    else the ``placement_prior`` — the shipped placement weights, loaded lazily — over every arm
    (:func:`kernel_set_ranking`), else the first arm. No arm is scheduled to decide it: the pieces an arm mints are
    brand-new kernels, decided at their own forks.

    A **schedule fork** descends directly to exact evidence when available, otherwise streams the complete rows
    in bounded chunks (:func:`_stream_tiers`), skips ``blocked`` tile identities, and takes the prior's global
    argmin. The prior is the ``OfflinePrior`` ``load_prior`` builds. Without a prior (a failed load, or
    ``prior=None``), measured schedules still win; unmeasured forks fall to emission order — the first leaf the
    enumeration produces that ``blocked`` does not list. ``unranked`` names the nodes where the per-node fallback
    of ``GreedyStrategy`` (when the retries run out or have nothing left to block) takes that emission-order
    pick while the prior ranks every other node.
    Stamps the pick's measured or predicted µs on ``fp.score``, so the resolve trace carries the per-fork price.

    ``blocked`` (``{node_id: {tile_identity, ...}}``) lists the picks a previous compile
    attempt made at a node that then failed to lower — a leaf's knob row, or a splice's
    decision knobs — and ``Pipeline.run`` retries the deterministic resolution with them
    blocklisted so the next best non-blocked leaf is picked, or the fork decides again without
    the withdrawn splice (the analogue of how ``tune`` benches-and-skips an unviable tile;
    greedy benches nothing, so the validity signal must come from the retry). ``memo`` holds the decisions, so the
    attempts of one compile share them (``GreedyStrategy``); a fresh one when omitted."""
    from emmy.compiler.pipeline.pipeline import _is_structural_option  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import KERNEL_SET_DOMAINS  # noqa: PLC0415

    #: The DECISION memo, one compile: a schedule fork's (:func:`_decision_key` → the winning row + its price),
    #: replayed by :func:`~emmy.compiler.pipeline.fork.find_leaf` descent, and a kernel-set fork's
    #: (:func:`_kernel_set_key` → the chosen arm's receipt + its price), replayed onto the offer's one leaf with that
    #: receipt. Only genuinely new (key, blocklist) states pay the stream-and-score or the arms' build.
    decisions: dict = memo if memo is not None else {}
    loaded = prior is not _LOAD_PRIOR
    the_prior = prior if loaded else None
    placement = placement_prior if placement_prior is not _LOAD_PRIOR else _load_placement_prior()
    # What one compile attempt asks the DB once (it needs a fork point's ctx for the context): whether the context
    # holds a clean measurement at all, and the kernels whose every measured variant failed.
    asked: dict = {}
    from emmy.compiler.pipeline.pipeline import NO_OPTION  # noqa: PLC0415

    def evidence(fp: ForkPoint) -> object | None:
        """The DB a schedule fork reads its kernel's rows from: none where the context holds no clean measurement,
        so a compile with no evidence computes no kernel identity to look one up."""
        if "evidence" not in asked:
            asked["evidence"] = db if db is not None and db.has_perf(fp.ctx) else None
        return asked["evidence"]

    def failed(fp: ForkPoint) -> set[str]:
        if "failed" not in asked:
            asked["failed"] = db.failed(fp.ctx) if db is not None else set()
        return asked["failed"]

    def decide(fp: ForkPoint) -> object:
        from emmy.compiler.pipeline.pipeline import _option_receipt  # noqa: PLC0415

        # A kernel-set fork offered again with the same ballot and the same retired cuts takes the memo's arm. The key
        # is read off the whole offer, before a retired cut leaves it.
        fkey = _kernel_set_key(fp, blocked)
        if fkey is not None and fkey in decisions and (arm := _replayed_arm(fp, decisions[fkey][0])) is not None:
            fp.score = decisions[fkey][1]
            return arm
        chosen = _decide(fp)
        if fkey is not None and chosen is not NO_OPTION:
            decisions[fkey] = (_option_receipt(chosen, fp.root_op.knobs), fp.score)
        return chosen

    def _decide(fp: ForkPoint) -> object:
        # A retired cut: a splice whose decision identity the strategy blocklisted at this node
        # (the same identity its trace entry carries) is withdrawn, and the fork decides again over
        # what remains — the one structural pick retired, every other arm still on the ballot.
        node_blocked = blocked.get(fp.node_id) if blocked else None
        if not node_blocked or not fp.splices:
            return pick(fp)
        from emmy.compiler.pipeline.pipeline import _choice_knobs  # noqa: PLC0415

        def retired(option) -> bool:
            return _is_structural_option(option) and tile_identity(_choice_knobs(option, option, fp.root_op)) in node_blocked

        narrowed = replace(fp, options=[o for o in fp.options if not retired(o)])
        chosen = pick(narrowed)
        if retired(chosen):  # a decision off the ballot (a measured row's, the policy's) built again: the retired one
            chosen = kernel_set_ranking(narrowed, placement if fp.ctx.backend_name == "cuda" else None, failed(fp))[0]
        fp.score = narrowed.score
        return chosen

    def kernel_set(fp: ForkPoint, domain: tuple) -> object:
        """A kernel-set fork: every measured row of this kernel spells one offered arm, and the fastest measured
        arm wins (a tie breaks by the arm's content, never by emission order); otherwise the arms are ranked by
        what they are, which strict evidence refuses."""
        from emmy.compiler.pipeline.knob import canonical_row_key  # noqa: PLC0415

        measured = _layout_candidates(fp, db) if domain == ("LAYOUT",) else _route_candidates(fp, db)
        if measured:
            chosen, us = min(measured, key=lambda candidate: (candidate[1], canonical_row_key(leaf_knobs(candidate[0]))))
            fp.score = us
            return chosen
        if len(fp.options) > 1:
            _require_evidence(fp, "no measured row spells a kernel-set arm")
        if (steps := recurrence_unmeasured(fp)) is not None:
            return steps
        return kernel_set_ranking(fp, placement if fp.ctx.backend_name == "cuda" else None, failed(fp))[0]

    def pick(fp: ForkPoint) -> object:
        nonlocal loaded, the_prior
        from emmy.compiler.pipeline.pipeline import _structural_domain  # noqa: PLC0415

        if not loaded:
            loaded = True
            # The priors are fit on CUDA rows and featurize a CUDA card: on another backend nothing measured falls to
            # emission order instead.
            the_prior = _load_prior_safe() if fp.ctx.backend_name == "cuda" else None
        if not _schedule_fork(fp) and (domain := _structural_domain(fp.options)) in KERNEL_SET_DOMAINS:
            return kernel_set(fp, domain)
        dkey = _decision_key(fp, blocked)
        # An ``unranked`` node takes no remembered pick: what an earlier attempt kept there is the prior's.
        if dkey is not None and dkey in decisions and fp.node_id not in unranked:
            want, price = decisions[dkey]
            found = _find_decided_leaf(fp, want)
            if found is not None:
                fp.score = price
                return found
        if dkey is not None and _schedule_fork(fp):
            picked = _direct_measured_pick(fp, blocked, evidence(fp))
            if picked is not None:
                leaf, row, price = picked
                fp.score = price
                decisions[dkey] = (dict(row), price)
                return leaf
        if the_prior is None or fp.node_id in unranked:
            # No prior on this resolve — a failed ``load_prior`` (corrupt/unreadable
            # checkpoint) — or none at this node, which ``GreedyStrategy``'s per-node
            # fallback left ``unranked``: emission order (the first leaf the enumeration
            # produces), past the leaves a retry blocked. When every leaf is blocked the
            # first one stands, and the node stays un-lowered for the loud failure.
            node_blocked = blocked.get(fp.node_id) if blocked else None
            leaves = (leaf for leaf in fp.leaves() if node_blocked is None or not _tile_blocked(leaf_knobs(leaf), node_blocked))
            first = next(leaves, None)
            if first is None:
                return next(fp.leaves(), NO_OPTION)
            if next(leaves, None) is not None:
                _require_evidence(
                    fp,
                    "no prior loaded; emission order would decide"
                    if the_prior is None
                    else "emission order would decide at a node the retries could not settle",
                )
            return first
        # Greedy benches nothing, so it must pick the globally best COMPLETE
        # tile, not a partial branch (the prior is blind at a partial ``BM/BN``
        # branch: ``knob_features`` can't compute the tile's area / occupancy
        # until ``FM/FN`` exist). ``_stream_tiers`` scores those complete rows
        # off the lazy walk in bounded chunks — the pick equals the flattened
        # scoring's argmin exactly (content-keyed tie rules make the running
        # min chunk-invariant), without ever retaining the O(pool) leaf and
        # row lists that made a 486k-row cold pool an OOM.
        node_blocked = blocked.get(fp.node_id) if blocked else None
        leaf, row, price, tier = _stream_tiers(fp, the_prior, node_blocked, evidence(fp))
        if row is None:
            return leaf  # degenerate pool (≤1 leaf / all blocklisted): plain, unscored return
        if tier == "model":
            _require_evidence(fp, "no measured row vouches for any offered candidate")
            fp.score = price
        if dkey is not None:
            decisions[dkey] = (dict(row), price)
        return leaf

    return decide
