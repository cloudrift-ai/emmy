"""Focused tests for greedy schedule-space traversal."""

from dataclasses import dataclass, field
from importlib import import_module
from itertools import product
from types import SimpleNamespace

import pytest

from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.fork import DeferredFork, Fork, iter_leaves, leaf_knobs
from emmy.compiler.pipeline.knob import canonical_row_key
from emmy.compiler.pipeline.pipeline import NO_OPTION, ForkPoint
from emmy.compiler.pipeline.search.features import Featurizer
from emmy.compiler.pipeline.search.policy import greedy
from emmy.compiler.pipeline.search.policy.greedy import (
    EvidenceError,
    _direct_measured_pick,
    _require_evidence,
    _route_candidates,
    _stream_tiers,
    tile_identity,
)
from tests.compiler.pipeline.search.helpers import StubKernel
from tests.compiler.terms import projection


def _kernel(identity: str | None = "k") -> StubKernel:
    """A stand-in for the kernel a synthetic fork decides: no knobs, one stamp, and the exact identity its
    measured rows are filed under (:func:`_identities` reads it back)."""
    kernel = StubKernel({"S_shape": 128.0})
    kernel.knobs, kernel.identity = {}, identity
    kernel.identity_key = lambda **_kw: identity
    return kernel


@pytest.fixture(autouse=True)
def _identities(monkeypatch) -> None:
    """The pick reads a kernel's identity off its tile (``wire.kernel_identity``); a stub names its own."""
    from emmy.compiler.wire import kernel_identity

    monkeypatch.setattr(greedy, "kernel_identity", lambda op: op.identity if isinstance(op, StubKernel) else kernel_identity(op))


def _measured_db(rows: dict[str, list[tuple[dict, float]]]):
    """A DB instance holding each kernel's measured schedule rows, and the context they were measured under."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.db import SearchDB
    from tests.compiler.pipeline.search.helpers import GPU_5090, kernel_row

    db, ctx = SearchDB(), Context.from_target((12, 0), gpu_name=GPU_5090)
    for kernel, measured in rows.items():
        db.record_kernel(kernel_row(kernel))
        for knobs, us in measured:
            db.record_perf(ctx, kernel, bindings={}, knobs=knobs, status="ok", us=us)
    return db, ctx


class _Failures:
    """A DB instance that holds nothing but the kernels whose every measured variant failed."""

    def __init__(self, failed: set[str]) -> None:
        self._failed = failed

    def failed(self, _ctx) -> set[str]:
        return self._failed

    def has_perf(self, _ctx) -> bool:
        return False

    def same_as(self, _op) -> None:
        return None

    def measured(self, _ctx, _kernel, **_at) -> list:
        return []

    def priced_arms(self, _ctx, _kernel, **_at) -> list:
        return []


@dataclass(frozen=True)
class _Branch(Fork):
    """A synthetic branch: the knobs it pins and the options below it."""

    knobs: dict
    children: tuple

    def expand(self):
        return list(self.children)


def _tree(rows, materialize) -> _Branch:
    """A two-level tree over ``rows``: one branch per ``TILE`` value, one deferred leaf per row below it."""
    by_tile: dict[str, list[dict]] = {}
    for row in rows:
        by_tile.setdefault(row["TILE"], []).append(row)
    return _Branch(
        {},
        tuple(
            _Branch({"TILE": tile}, tuple(DeferredFork(lambda row=row: materialize(row), dict(row)) for row in group))
            for tile, group in by_tile.items()
        ),
    )


def test_schedule_pick_descends_directly_to_complete_measured_row() -> None:
    materialized = []
    rows = [{"TILE": str(tile), "STAGE": str(stage)} for tile in range(100) for stage in range(100)]
    tree = _tree(rows, lambda row: materialized.append(row))

    db, ctx = _measured_db({"k": [({"TILE": "42", "STAGE": "73"}, 1.25)], "another": [({"TILE": "1", "STAGE": "1"}, 0.5)]})
    point = ForkPoint(match=SimpleNamespace(root_node_id="node", graph=None), options=[tree], root_op=_kernel(), ctx=ctx)
    leaf, knobs, price = _direct_measured_pick(point, None, db)

    assert knobs == {"TILE": "42", "STAGE": "73"}
    assert leaf.knobs == knobs
    assert price == 1.25
    assert materialized == []


def test_measured_schedule_survives_missing_prior(monkeypatch) -> None:
    db, ctx = _measured_db({"k": [({"TILE": "1", "STAGE": "0"}, 1.0)]})
    point = _point([{"TILE": "0", "STAGE": "0"}, {"TILE": "1", "STAGE": "0"}], ctx)
    monkeypatch.setattr(greedy, "_schedule_fork", lambda _fp: True)
    monkeypatch.setattr(greedy, "_decision_key", lambda _fp, _blocked: ("schedule",))
    chosen = greedy.greedy_decide(prior=None, placement_prior=_BarePrior(), db=db)(point)
    assert leaf_knobs(chosen) == {"TILE": "1", "STAGE": "0"}
    assert point.score == 1.0


def test_strict_evidence_refuses_lazy_schedule_without_prior(monkeypatch) -> None:
    point = _point([{"TILE": "0", "STAGE": "0"}, {"TILE": "1", "STAGE": "0"}])
    point.match.rule = SimpleNamespace(name="040_schedule")
    monkeypatch.setenv("EMMY_STRICT_EVIDENCE", "1")
    monkeypatch.setattr(greedy, "_schedule_fork", lambda _fp: True)
    monkeypatch.setattr(greedy, "_decision_key", lambda _fp, _blocked: ("schedule",))
    with pytest.raises(EvidenceError, match="no prior loaded"):
        greedy.greedy_decide(prior=None, placement_prior=_BarePrior(), db=None)(point)


def test_measured_rows_do_not_cross_exact_kernel_identities() -> None:
    """Two kernels of one structure are two kernels: each one's rows price its own candidates, and a kernel
    nothing measured has none."""
    db, ctx = _measured_db({"flat": [({"WORK": "t32"}, 17.0), ({"WORK": "t64"}, 1.0)], "strided": [({"WORK": "t512"}, 27.0)]})
    candidates = [{"WORK": work} for work in ("t32", "t64", "t512")]

    assert greedy._db_measured_pick(db.measured(ctx, "strided", bindings={}), candidates) == (2, 27.0)
    assert greedy._db_measured_pick(db.measured(ctx, "flat", bindings={}), candidates) == (1, 1.0)
    assert db.measured(ctx, "unmeasured", bindings={}) == []


def test_standard_golden_schedule_cannot_win_under_fast_exp() -> None:
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.db import SearchDB
    from tests.compiler.pipeline.search.helpers import GPU_5090, kernel_row, perf_row

    db = SearchDB()
    db.record_kernel(kernel_row("k"))
    # Golden schedules omit precision knobs: those belong to their input regime.
    db.record_perf_row(perf_row("k", us=1.0, knobs={"WORK": "t32"}, source="golden:standard"))
    db.record_perf_row(perf_row("k", us=2.0, knobs={"WORK": "t64", "FAST_EXP": True}, precision={"FAST_EXP": True}))
    ctx = Context.from_target((12, 0), gpu_name=GPU_5090, precision={"FAST_EXP": True})
    candidates = [{"WORK": "t32", "FAST_EXP": True}, {"WORK": "t64", "FAST_EXP": True}]
    assert greedy._db_measured_pick(db.measured(ctx, "k", bindings={}), candidates) == (1, 2.0)


def test_a_measured_row_naming_a_site_the_kernel_lacks_is_no_evidence() -> None:
    """A row filed under a kernel's exact identity but measured at a site its tile no longer carries (the lift moved
    the site and kept the identity) prices no schedule this compile builds. The pick takes it for no leaf, so strict
    evidence refuses the fork as it does with no row at all; a row the kernel carries still decides it."""
    from emmy import config
    from emmy.compiler.context import Context
    from emmy.compiler.ir.cuda import CudaOp
    from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
    from emmy.compiler.pipeline.knob import SCHEDULE_FAMILIES, family_of
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.wire import kernel_identity
    from tests.compiler.helpers import matmul_graph
    from tests.compiler.pipeline.search.helpers import kernel_row

    ctx = Context.from_target((12, 0))

    def compiled(db: SearchDB, *, strict: bool) -> CudaOp:
        with pinned_knobs({"FAST_MATH": False}), config.strict_evidence_override(strict or None):
            graph = Pipeline.build(CUDA_PASSES).run(matmul_graph(64, 64, 64), ctx=ctx, db=db)
        (kernel,) = (node.op for node in graph.nodes.values() if isinstance(node.op, CudaOp))
        return kernel

    kernel = compiled(SearchDB(), strict=False)
    carried = {key: value for key, value in kernel.knobs.items() if family_of(key) in SCHEDULE_FAMILIES}
    for row, vouches in ((carried, True), ({**carried, "TILE@map.9/inner": "f2x2"}, False), ({"TILE@map.9/inner": "f2x2"}, False)):
        db = SearchDB()
        db.record_kernel(kernel_row(kernel_identity(kernel)))
        db.record_perf(ctx, kernel_identity(kernel), bindings={}, knobs=row, status="ok", us=1.0)
        if vouches:
            assert {key: value for key, value in compiled(db, strict=True).knobs.items() if key in carried} == carried
        else:
            with pytest.raises(EvidenceError):
                compiled(db, strict=True)


def test_strict_evidence_refuses_a_fork_no_measurement_decides(monkeypatch) -> None:
    point = SimpleNamespace(
        node_id="node", root_op=SimpleNamespace(name="k_linear"), match=SimpleNamespace(rule=SimpleNamespace(name="040_schedule"))
    )
    monkeypatch.delenv("EMMY_STRICT_EVIDENCE", raising=False)
    _require_evidence(point, "nothing measured")  # permissive by default
    monkeypatch.setenv("EMMY_STRICT_EVIDENCE", "1")
    with pytest.raises(EvidenceError, match="k_linear"):
        _require_evidence(point, "nothing measured")


def test_strict_evidence_lets_a_hand_pin_decide_a_kernel_set_fork(monkeypatch) -> None:
    """A pinned route leaves the placement fork one arm. Nothing is predicted or compared there, so
    strict evidence must not refuse it: recording a kernel set under a hand pin with
    ``--strict-evidence`` is how its pieces are proven measured before the routing row exists."""
    from emmy.compiler.pipeline.pipeline import ForkPoint
    from emmy.compiler.pipeline.search.policy.greedy import greedy_decide

    monkeypatch.setenv("EMMY_STRICT_EVIDENCE", "1")
    cut = DeferredFork(materialize=lambda: None, knobs={"PLACE@s_0123456789ab": "cut"}, structural=True)
    fuse = DeferredFork(materialize=lambda: None, knobs={"PLACE": "fuse"})
    ctx = SimpleNamespace(
        structural_key=lambda: "ctx", gpu_name="", backend_name="cuda", compute_capability=(8, 9), features=lambda: {"H_cc": 89.0}
    )
    match = SimpleNamespace(root_node_id="node", rule=SimpleNamespace(name="030_cut"), graph=None)

    def point(options):
        return ForkPoint(match=match, options=options, root_op=TileOp(op=projection()), ctx=ctx)

    assert greedy_decide(prior=_BarePrior())(point([cut])) is cut
    with pytest.raises(EvidenceError, match="kernel-set arm"):
        greedy_decide(prior=_BarePrior())(point([fuse, cut]))


# ---------------------------------------------------------------------------
# _stream_tiers — the streamed scan must equal the flattened scoring exactly.
# ---------------------------------------------------------------------------


def _score(row: dict) -> float:
    # Deliberately tie-heavy so the content tiebreak (canonical_row_key) decides across chunks.
    return float(int(sum(abs(v) for k, v in row.items() if k.startswith("D_"))) % 4)


class _BarePrior:
    """A prior over feature rows, tie-heavy on the ``D_*`` features the codec rows encode to."""

    def mean_scores_features(self, rows):
        return [_score(r) for r in rows]


def _point(rows, ctx=None):
    tree = _tree(rows, lambda row: (_ for _ in ()).throw(AssertionError("no leaf may materialize during ranking")))
    return ForkPoint(
        match=SimpleNamespace(root_node_id="node", graph=None),
        options=[tree],
        root_op=_kernel(),
        ctx=ctx or SimpleNamespace(features=lambda: {"H_cc": 89.0}),
    )


def _rows(n_tile=18, n_stage=7):
    return [{"TILE": str(t), "STAGE": str(s)} for t in range(n_tile) for s in range(n_stage)]


def test_streamed_model_pick_equals_flattened_argmin(monkeypatch) -> None:
    monkeypatch.setattr(greedy, "_CHUNK", 10)  # force many uneven chunks over the 126-leaf pool
    point = _point(_rows())
    got = _stream_tiers(point, _BarePrior(), None, None)
    assert got is not None
    leaf, knobs, price, _tier = got

    flat = [(o, leaf_knobs(o)) for o in list(iter_leaves(point.options))]
    rows = [k for _, k in flat]
    scores = _BarePrior().mean_scores_features([Featurizer({"H_cc": 89.0}).features(point.root_op, k) for _, k in flat])
    best_i = min(range(len(rows)), key=lambda i: (scores[i], canonical_row_key(rows[i])))
    assert knobs == flat[best_i][1]
    # The lazy walk mints fresh (content-equal) leaf objects per expansion, so identity is by row.
    assert leaf_knobs(leaf) == flat[best_i][1]
    assert price == scores[best_i]


def test_streamed_db_tier_outranks_the_model(monkeypatch) -> None:
    monkeypatch.setattr(greedy, "_CHUNK", 10)
    # The measured DB row must win the deploy even though the model scores other rows better
    # (every row with _score == 0.0 beats the measured row's model score).
    db, ctx = _measured_db({"k": [({"TILE": "7", "STAGE": "3"}, 2.0)]})
    got = _stream_tiers(_point(_rows(), ctx), _BarePrior(), None, db)
    assert got is not None
    leaf, knobs, price, _tier = got
    assert knobs == {"TILE": "7", "STAGE": "3"}
    assert price == 2.0


def test_streamed_degenerate_pools() -> None:
    # Single-leaf pool: plain (unscored) return of that leaf.
    point = _point([{"TILE": "0", "STAGE": "0"}])
    leaf, knobs, price, _tier = _stream_tiers(point, _BarePrior(), None, None)
    assert knobs is None and price is None
    assert leaf_knobs(leaf) == {"TILE": "0", "STAGE": "0"}
    # Every leaf blocklisted: plain return of the first leaf.
    rows = _rows(3, 2)
    point = _point(rows)
    blocked = {tile_identity(dict(r)) for r in rows}
    leaf, knobs, price, _tier = _stream_tiers(point, _BarePrior(), blocked, None)
    assert knobs is None and price is None
    assert leaf_knobs(leaf) == rows[0]


@dataclass(frozen=True)
class _BoundedFork(Fork):
    """A tree that says its pool is too large to walk."""

    inner: Fork = None
    knobs: dict = field(default_factory=dict)
    expansions: list = field(default_factory=list, compare=False)
    pool_id: str = "test-pool"
    pool_bound = 10**9
    is_leaf = False

    def expand(self):
        self.expansions.append(None)
        return self.inner.expand()


class _CountingPrior(_BarePrior):
    def __init__(self, score=_score):
        self.scored, self.score = 0, score

    def mean_scores_features(self, rows):
        self.scored += len(rows)
        return [self.score(row) for row in rows]


def test_a_large_pool_is_searched_near_the_best_drawn_rows(monkeypatch) -> None:
    """Whatever the draw, the search ends on the model's best row, though it scores a part of the pool: here the threads
    and both tiles agree at the best, so no better row is two knobs away from most rows, and the last one is free of
    them."""
    monkeypatch.setenv("EMMY_POOL_DRAW", "16")
    monkeypatch.setattr(greedy, "Featurizer", SimpleNamespace(of=lambda _: SimpleNamespace(features=lambda _, knobs: knobs)))
    names = ("WORK", "TILE", "TILE@map.2", "RASTER")
    rows = [dict(zip(names, map(str, values), strict=True)) for values in product(range(12), range(12), range(12), range(8))]

    def score(row):
        work, first, second, raster = (int(row[name]) for name in names)
        return 10 * (abs(work - first) + abs(work - second)) + abs(work - 7) + 3 * abs(raster - 5)

    for pool in range(8):
        point, prior = _point(rows), _CountingPrior(score)
        point.options = [_BoundedFork(inner=point.options[0], pool_id=f"pool-{pool}")]
        _, knobs, price, _ = _stream_tiers(point, prior, None, None)
        assert (knobs, price) == (dict(zip(names, "7775", strict=True)), 0)
        assert prior.scored < len(rows) / 2


def test_a_large_pool_is_searched_from_the_best_row_of_each_kind(monkeypatch) -> None:
    """The best row is a tiled one, and nearly every drawn tiled row scores below the untiled ones. No two knobs lead
    from one to the other, so the search starts from the best of both."""
    monkeypatch.setenv("EMMY_POOL_DRAW", "32")
    monkeypatch.setattr(greedy, "Featurizer", SimpleNamespace(of=lambda _: SimpleNamespace(features=lambda _, knobs: knobs)))
    tiled = [{"TILE": f"{t}", "STAGE": f"{s}", "WORK": f"w{w}", "REDUCE": ""} for t in range(1, 25) for s in range(24) for w in range(8)]
    untiled = [{"TILE": "", "STAGE": "", "WORK": f"t{w}", "REDUCE": f"{r}"} for r in range(1, 65) for w in range(8)]

    def score(row):
        if not row["TILE"]:
            return 1 + int(row["REDUCE"])
        return 50 * (abs(int(row["TILE"]) - int(row["STAGE"])) + abs(int(row["TILE"]) - 17) + abs(int(row["WORK"][1:]) - 5))

    for pool in range(8):
        point = _point([*tiled, *untiled])
        point.options = [_BoundedFork(inner=point.options[0], pool_id=f"pool-{pool}")]
        _, knobs, price, _ = _stream_tiers(point, _CountingPrior(score), None, None)
        assert (knobs, price) == ({"TILE": "17", "STAGE": "17", "WORK": "w5", "REDUCE": ""}, 0)


def test_budgeted_pool_ranks_a_deterministic_drawn_subset(monkeypatch) -> None:
    """Above the cold-pool budget the scan ranks seeded descents and the rows near the best of them instead of walking:
    the pick is a legal complete row, identical across calls (the RNG seeds from the pool identity)."""
    monkeypatch.setenv("EMMY_POOL_DRAW", "64")
    rows = _rows(30, 20)  # 600 leaves ≫ the draw
    all_rows = {(r["TILE"], r["STAGE"]) for r in rows}
    point = _point(rows)
    point.options = [_BoundedFork(inner=point.options[0])]
    prior = _CountingPrior()
    got = _stream_tiers(point, prior, None, None)
    assert got is not None
    leaf, knobs, price, _tier = got
    assert (knobs["TILE"], knobs["STAGE"]) in all_rows  # a legal complete row off the real tree
    assert leaf_knobs(leaf) == knobs  # the drawn row built back to its own leaf
    prior2 = _CountingPrior()
    again = _stream_tiers(point, prior2, None, None)
    assert again[1] == knobs and again[2] == price  # seeded off the pool identity → reproducible

    blocked_point = _point(rows)
    wrapper = _BoundedFork(inner=blocked_point.options[0])
    blocked_point.options = [wrapper]
    blocked = {tile_identity(dict(row)) for row in rows}
    assert _stream_tiers(blocked_point, _CountingPrior(), blocked, None) == (NO_OPTION, None, None, None)
    assert len(wrapper.expansions) == 4 * 64  # four attempts per drawn row, and no exhaustive fallback


def _cut_fork(db_ctx):
    """A placement fork on a real tile kernel: the fuse arm and the cut of its first subroutine seam, the shape the
    cut pass offers."""
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
    from tests.compiler.helpers import case_target_tile

    tile = case_target_tile("fused/norm-linear-f16-scalar-reduce.json")
    seam = next(seam for seam in cuttable_seams(tile) if seam.target is not None)
    fuse = DeferredFork(materialize=lambda: None, knobs={"PLACE": "fuse"})
    cut = DeferredFork(materialize=lambda: None, knobs={seam.spelling: "cut"}, structural=True)
    options = [fuse, cut]
    fork = SimpleNamespace(options=options, leaves=lambda: iter(options), splices=(), node_id="node", root_op=tile, ctx=db_ctx)
    return fork, tile, fuse, cut


def test_a_stored_cut_is_priced_from_its_pieces_at_the_fork() -> None:
    """The tune DB holds no row spelling a cut: the decision is a routing row, and at the fork it is
    priced as the sum of its pieces' fastest rows on this card — every piece, or the arm is off the
    ballot. The parent is matched by exact identity, so another kernel's cut never prices this one."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.db import RoutingRow, SearchDB
    from tests.compiler.pipeline.search.helpers import GPU_5090, kernel_row

    ctx = Context.from_target((12, 0), gpu_name=GPU_5090)
    point, tile, _fuse, cut = _cut_fork(ctx)
    parent = tile.identity_key(with_io=True)
    db = SearchDB()
    for row in (kernel_row(parent), kernel_row("c1"), kernel_row("c2")):
        db.record_kernel(row)
    db.record_routing(RoutingRow(parent=parent, arm=dict(cut.knobs), children=("c1", "c2")))

    def measured(kernel: str, us: float, work: str = "w1x8") -> None:
        # Through the live context, so the row lands in the regime this compile reads (the suite's flags included).
        db.record_perf(ctx, kernel, bindings={}, knobs={"WORK": work}, status="ok", us=us)

    measured("c1", 30.0)
    assert _route_candidates(point, db) == [], "a piece without a row leaves the cut unpriced"
    measured("c2", 50.0)
    measured("c2", 70.0, work="t8")
    assert _route_candidates(point, db) == [(cut, 80.0)]
    assert _route_candidates(point, None) == []
    other = Context.from_target((12, 0), gpu_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")
    assert _route_candidates(SimpleNamespace(**{**vars(point), "ctx": other}), db) == []


def test_a_measured_split_is_priced_from_its_pieces_with_no_routing_row() -> None:
    """A sweep benches a split's pieces but writes no routing row: the deploy reads only perf rows. The
    split arm is then priced as the sum of its pieces' fastest rows, so a 21 + 1.4 us split beats a
    52 us unsplit GEMV, and a split whose pieces are slower than the GEMV loses to it."""
    from emmy.compiler.context import Context
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.frontend.ir import MatmulOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from tests.compiler.pipeline.search.helpers import GPU_5090

    ctx = Context.from_target((12, 0), gpu_name=GPU_5090)
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, 1024), "f16"), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (1024, 16), "f16"), node_id="w")
    g.add_node(MatmulOp(), ["x", "w"], Tensor("y", (1, 16), "f16"), node_id="y")
    g.inputs, g.outputs = ["x", "w"], ["y"]

    def kernels(decide) -> dict:
        """The kernels the cut pass leaves, by node id: what a sweep benches, before any is scheduled."""
        lowered = Pipeline.build(LOOP_PASSES).run(g, ctx=ctx)
        terminal, _trace = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=ctx).resolve(lowered, decide)
        return {nid: node.op for nid, node in terminal.nodes.items() if isinstance(node.op, TileOp)}

    def arm(reduce: str):
        return lambda fp: next(o for o in fp.options if leaf_knobs(o).get("REDUCE", "") == reduce)

    def measured(db, op, us: float) -> None:
        db.record_kernel(kernel_row(op))
        db.record_perf(ctx, op.identity_key(with_io=True), bindings={}, knobs={"WORK": "w1x8"}, status="ok", us=us)

    [fused] = kernels(arm("")).values()
    pieces = kernels(arm("g8k"))
    assert set(pieces) == {"y__partial", "y"}, "the g8k arm runs as a partial and a finalize"

    def deployed(partial_us: float) -> set[str]:
        db = SearchDB()
        measured(db, fused, 52.0)
        for nid, op in pieces.items():
            measured(db, op, partial_us if nid == "y__partial" else 1.4)
        return set(kernels(greedy.greedy_decide(prior=None, db=db)))

    assert deployed(21.0) == {"y__partial", "y"}, "a measured split faster than the unsplit kernel must be taken"
    assert deployed(60.0) == {"y"}, "a measured split slower than the unsplit kernel must lose to it"


def test_a_kernel_measured_at_two_sizes_is_ranked_at_the_size_it_compiles_at() -> None:
    """One kernel over a symbolic reduction, measured at two sizes (native's attention, priced per range of windows):
    a compile at each size ranks the rows measured there. Unsplit, the matvec takes 10 us over 4,096 positions and
    300 us over 131,072, where a split takes 21 us: the short compile keeps it whole and the long one splits, never
    pricing the long kernel at its short time."""
    import torch

    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.specialize import rehint_program
    from emmy.compiler.trace.torch import trace_module
    from emmy.compiler.wire import kernel_bindings
    from tests.compiler.pipeline.search.helpers import GPU_5090

    class Matvec(torch.nn.Module):
        def forward(self, x, w):
            return x @ w

    n = torch.export.Dim("n", min=2, max=1 << 20)
    examples = (torch.zeros(1, 512, dtype=torch.float16), torch.zeros(512, 16, dtype=torch.float16))
    traced = trace_module(Matvec(), examples, dynamic_shapes={"x": {1: n}, "w": {0: n}})
    ctx = Context.from_target((12, 0), gpu_name=GPU_5090)

    def kernels(size: int, decide) -> dict:
        lowered = Pipeline.build(LOOP_PASSES).run(rehint_program(traced, {"n": size}), ctx=ctx)
        terminal, _trace = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=ctx).resolve(lowered, decide)
        return {nid: node.op for nid, node in terminal.nodes.items() if isinstance(node.op, TileOp)}

    def arm(reduce: str):
        return lambda fp: next(o for o in fp.options if leaf_knobs(o).get("REDUCE", "") == reduce)

    def measured(op, us: float) -> None:
        db.record_kernel(kernel_row(op))
        identity = op.identity_key(with_io=True)
        db.record_perf(ctx, identity, bindings=kernel_bindings(op), knobs={"WORK": "w1x8"}, status="ok", us=us)

    db = SearchDB()
    for size, us in ((4096, 10.0), (131072, 300.0)):
        [fused] = kernels(size, arm("")).values()
        measured(fused, us)
    for nid, op in kernels(131072, arm("g8k")).items():
        measured(op, 20.0 if nid.endswith("__partial") else 1.0)

    assert len(kernels(4096, greedy.greedy_decide(prior=None, db=db))) == 1, "measured whole at 4,096, the matvec stays whole"
    assert len(kernels(131072, greedy.greedy_decide(prior=None, db=db))) == 2, "the long matvec's whole time is its own 300 us"


def test_a_kernel_with_the_key_of_a_stored_one_reads_its_rows() -> None:
    """Two spellings of one kernel, a type its buffers imply stated in one and not in the other, have two exact
    identities and one key. The key finds the stored first for the second, with its buffers in the same roles and its
    size under the stored name, and the pick reads the first's rows for it. A kernel that differs in a number has
    another key. A kernel whose key is refused takes nothing, and neither does one with a buffer of another shape, in
    the stored order or in another, or with a buffer no stored cell depends on."""
    from emmy.compiler.context import Context
    from emmy.compiler.dim import Dim
    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.pipeline.search.dataset.kernel import KernelDef
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.wire import formed_from, kernel_bindings, kernel_wire
    from tests.compiler.helpers import one_kernel
    from tests.compiler.pipeline.search.helpers import GPU_5090

    plain = (
        "for i in 0..8:\n  for k in 0..64:\n    x = load X[i, k]\n    w = load W[k]\n    p = x * w\n    s <- add(s, p) over k\n  O[i] = s\n"
    )
    stated = plain.replace("x = load", "f32 x = load").replace("w = load", "f32 w = load")
    shapes = {"X": (8, 64), "W": (64,)}

    def definition(text: str, shapes: dict = shapes, out: tuple = (8,)) -> KernelDef:
        """The kernel of ``text`` as a compile stores it and lifts it again."""
        graph = one_kernel(parse_body(text), shapes, {"O": out})
        [node] = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
        tile = node.op.with_io(graph, node)
        return KernelDef(loop_ir=kernel_wire(tile), formed=formed_from(tile) is not None)

    ctx = Context.from_target((12, 0), gpu_name=GPU_5090)
    stored, live = definition(plain).op(), definition(stated).op()
    key = stored.identity_key(with_io=True)
    assert key != live.identity_key(with_io=True), "the two spellings are two exact identities"
    db = SearchDB()
    db.record_kernel(definition(plain))
    db.record_perf(ctx, key, bindings=kernel_bindings(stored), knobs={"WORK": "w1x8"}, status="ok", us=10.0)

    assert db.same_as(stored) == (key, {}, True)
    assert not db.matched, "a kernel with a row of its own is not looked up by its key"
    assert db.same_as(live) == (key, {}, True)
    assert greedy._measured(db, ctx, *greedy._evidence_key(db, live)) == [({"WORK": "w1x8"}, 10.0)]
    assert db.matched == {"taken": 2}

    def asked(definition: KernelDef) -> dict:
        """What becomes of a kernel that takes no stored one, counted."""
        db.matched.clear()
        assert db.same_as(definition.op()) is None
        return dict(db.matched)

    halved = stated.replace("0..64", "0..32")
    assert asked(definition(halved, {"X": (8, 32), "W": (32,)})) == {}
    assert asked(definition(stated, {"X": (1, 8, 64), "W": (64,)})) == {"another type or shape of a buffer": 1}

    # A size takes the name the stored kernel gives it.
    n, m = Dim("n", hint=64), Dim("m", hint=64)
    windowed = definition(plain.replace("0..64", "0..n"), {"X": (8, n), "W": (n,)})
    db.record_kernel(windowed)
    renamed = definition(stated.replace("0..64", "0..m"), {"X": (8, m), "W": (m,)}).op()
    assert db.same_as(renamed) == (windowed.exact_identity, {"m": "n"}, True)
    assert greedy._evidence_key(db, renamed) == (windowed.exact_identity, {"n": 64}, True)

    # So it does where the text is one, and an exact identity names no size: a time taken in a program that calls the size
    # ``n`` is read by one that calls it ``m``, and one taken there is filed under ``n``.
    other_name = definition(plain.replace("0..64", "0..m"), {"X": (8, m), "W": (m,)})
    assert other_name.exact_identity == windowed.exact_identity
    assert db.same_as(other_name.op()) == (windowed.exact_identity, {"m": "n"}, True)
    assert db.record_kernel(other_name) == {"m": "n"} and db.record_kernel(windowed) == {}
    assert windowed.sizes_beside(other_name, {"m": 64}) == {"m": 64, "n": 64}
    assert windowed.own_sizes({"m": 64, "n": 64}) == {"n": 64}

    # The hash of the key finds a kernel, and its text decides: with another text under one hash it is another kernel.
    other = SearchDB()
    other.record_kernel(definition(plain))
    other._conn.execute("UPDATE kernel SET key_text = 'another kernel'")
    assert other.same_as(live) is None

    # The same difference with its two buffers under each other's names: the roles go by the text, the labels do not.
    pair, alike = {"A": (8,), "B": (8,)}, "another type or shape of a buffer"
    difference = "for i in 0..8:\n  a = load A[i]\n  b = load B[i]\n  c = a - b\n  O[i] = c\n"
    db.record_kernel(definition(difference, pair))
    swapped = difference.replace("A[i]", "C[i]").replace("B[i]", "A[i]").replace("C[i]", "B[i]")
    reordered = db.same_as(definition(swapped, pair).op())
    assert reordered == (definition(difference, pair).exact_identity, {}, False)
    # The types and shapes go by the labels too: the buffer that is subtracted has another shape, whatever its role.
    assert asked(definition(swapped, {"A": (8, 1), "B": (8,)})) == {alike: 1}

    # A buffer nothing stored depends on has no label, and a kernel that loads what it stores has no key.
    dead = difference.replace("c = a - b", "z = b - b\n  c = a + z")
    db.record_kernel(definition(dead, pair))
    assert asked(definition(dead.replace("a = load", "f32 a = load"), pair)) == {"a buffer with no label": 1}
    in_place = difference.replace("load A", "load O")
    db.record_kernel(definition(in_place, {"B": (8,)}))
    assert asked(definition(in_place.replace("b = load", "f32 b = load"), {"B": (8,)})) == {"no key": 1}


#: A product read under a row statistic and at the output, there times a difference of two buffers of one shape.
_NORMED = """
for i in 0..4:
    for j in 0..6:
        for k in 0..5:
            f32 xv = load x[i, k]
            f32 wv = load w[j, k]
            p = xv * wv
            s <- add(s, p) over k
        sq = s * s
        m <- add(m, sq) over j
    for c in 0..6:
        for k in 0..5:
            f32 xc = load x[i, k]
            f32 wc = load w[c, k]
            q = xc * wc
            t <- add(t, q) over k
        f32 av = load a[i, c]
        f32 bv = load b[i, c]
        d = av - bv
        e = d * t
        o = e / m
        y[i, c] = o
"""


def test_a_kernel_in_another_order_reads_the_cuts_and_no_schedule() -> None:
    """A stored kernel, and the same kernel with the two buffers of a difference in the other's role. The
    cut stored on the first is named by the key of its value, which is the name the second offers, so it prices that
    cut for the second as the sum of its pieces' rows. A schedule row names places by the order of the body, so none is
    read: not for the kernel, and not as its price where it is a piece itself. A split stored on the first names a
    place too. A kernel with a buffer of another shape reads nothing."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import RoutingRow, SearchDB
    from tests.compiler.passes.test_cut_names import _cut, _root, _tile

    ctx = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")
    shapes = {"x": (4, 5), "w": (6, 5), "a": (4, 6), "b": (4, 6), "y": (4, 6)}
    first, live = _tile(_NORMED, shapes=shapes), _tile(_NORMED, {"a": "b", "b": "a"}, shapes)
    stored = kernel_row(first)
    fork = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut")._placement_forks(_root(live), live)
    cut = next(option for option in fork if all("." not in key and value == "cut" for key, value in option.knobs.items()))
    db = SearchDB()
    db.record_kernel(stored)
    key = stored.exact_identity
    pieces = [kernel_row(piece) for piece in _cut(first, *cut.knobs)]
    for us, piece in zip((3.0, 4.0), pieces, strict=True):
        db.record_kernel(piece)
        db.record_perf(ctx, piece.exact_identity, bindings={}, knobs={"WORK": "t16"}, status="ok", us=us)
    db.record_perf(ctx, key, bindings={}, knobs={"WORK": "w1x8"}, status="ok", us=1.0)
    children = tuple(piece.exact_identity for piece in pieces)
    db.record_routing(RoutingRow(key, dict(cut.knobs), children))
    db.record_routing(RoutingRow(key, {"REDUCE": "g2k"}, children))

    assert live.identity_key(with_io=True) != key
    assert db.same_as(live) == (key, {}, False) and db.matched == {"taken in another order": 1}
    at = dict(bindings={}, in_order=False)
    assert db.priced_arms(ctx, key, **at) == [(cut.knobs, 7.0)] and len(db.priced_arms(ctx, key, bindings={})) == 2
    assert db.measured(ctx, key, **at) == [] and db.best_per_op_time(ctx, key, **at) == 7.0
    assert db.measured(ctx, key, bindings={}) == [({"WORK": "w1x8"}, 1.0)] and db.best_per_op_time(ctx, key, bindings={}) == 1.0

    point = SimpleNamespace(
        options=fork, splices=[], root_op=live, ctx=ctx, match=SimpleNamespace(root=_root(live)), leaves=lambda: iter(fork)
    )
    assert [(option.knobs, us) for option, us in greedy._route_candidates(point, db)] == [(cut.knobs, 7.0), ({"PLACE": "fuse"}, 1.0)]

    # The whole kernel's own time is a price to compare the cut with, under no schedule of the live kernel.
    def picked() -> dict:
        priced = greedy._route_candidates(point, db)
        return min(priced, key=lambda each: each[1])[0].knobs

    assert picked() == {"PLACE": "fuse"}, "the stored kernel ran whole in 1 us, the cut in 7"
    db.record_perf(ctx, key, bindings={}, knobs={"WORK": "w1x8"}, status="ok", us=9.0)
    assert picked() == cut.knobs
    db._conn.execute("DELETE FROM routing")
    assert greedy._route_candidates(point, db) == [], "with no cut to compare, the whole kernel's time decides nothing"

    wide = _tile(_NORMED, {"a": "b", "b": "a"}, {**shapes, "b": (1, 4, 6)})
    db.matched.clear()
    assert db.same_as(wide) is None and db.matched == {"another type or shape of a buffer": 1}


def test_the_key_of_a_live_kernel_is_computed_once(monkeypatch) -> None:
    """A pick asks for one kernel at many forks, and a key can take seconds."""
    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.dataset import kernel as definitions
    from emmy.compiler.pipeline.search.db import SearchDB
    from tests.compiler.helpers import one_kernel

    def tile(first: str):
        text = f"for i in 0..8:\n  {first} = load A[i]\n  c = exp(a)\n  O[i] = c\n"
        graph = one_kernel(parse_body(text), {"A": (8,)}, {"O": (8,)})
        [node] = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
        return node.op.with_io(graph, node)

    db, asked = SearchDB(), []
    db.record_kernel(kernel_row(tile("a")))
    labelled = definitions.emmy_ir.labelled_key
    monkeypatch.setattr(definitions.emmy_ir, "labelled_key", lambda *args: asked.append(args) or labelled(*args))
    assert [db.same_as(tile("f32 a")) is not None for _ in range(3)] == [True] * 3
    assert len(asked) == 1


def _kernel_sets(decide, case: str = "fused/linear-add-place-cut-sm70.json"):
    """The kernels the cut pass leaves on a corpus case's program under ``decide``."""
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import Pipeline
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.pins import pinned_knobs, unpinned_decisions
    from tests.compiler.pipeline.search.helpers import CARDS
    from tests.compiler.realization import helpers as corpus

    case = corpus.load_case(corpus.CASES_DIR / case)
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    with pinned_knobs(case.regime), unpinned_decisions():
        terminal, _trace = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=ctx).resolve(case.program(), decide)
    return [node.op for node in terminal.nodes.values() if isinstance(node.op, TileOp)]


class _NoSchedule:
    """A schedule prior a kernel-set decision must never consult: no arm is scheduled to decide one."""

    def mean_scores_features(self, rows):
        raise AssertionError("a kernel-set fork must not score a schedule row")


def _pieces_prior(weight: float) -> SimpleNamespace:
    """A placement prior over the arms' ``P_*`` rows; lower is better, so a positive weight rewards pieces."""
    return SimpleNamespace(mean_scores_features=lambda rows: [-weight * row.get("P_n_pieces", 0.0) for row in rows])


@pytest.mark.parametrize(("weight", "kernels"), [(1.0, 3), (-1.0, 1)])
@pytest.mark.parametrize("schedule_prior", [_NoSchedule(), None], ids=["loaded", "disabled"])
def test_the_placement_prior_decides_every_unmeasured_kernel_set_fork(weight: float, kernels: int, schedule_prior) -> None:
    """A kernel-set fork with no measured arm goes to the placement prior, which ranks the arms the cut pass
    offers by their ``P_*`` rows: a prior rewarding pieces cuts the corpus case's kernel and splits a piece, one
    penalizing them keeps it one kernel — and no schedule row is scored for either answer."""
    assert len(_kernel_sets(greedy.greedy_decide(prior=schedule_prior, placement_prior=_pieces_prior(weight)))) == kernels


def test_with_no_placement_prior_every_kernel_set_fork_takes_its_first_arm() -> None:
    """With nothing to rank the arms with, the kernel stays fused and unsplit."""
    assert len(_kernel_sets(greedy.greedy_decide(prior=_NoSchedule(), placement_prior=None))) == 1


def test_an_arm_leaving_a_kernel_that_always_failed_is_off_the_ballot(monkeypatch) -> None:
    """A measurement can disqualify: where every measured variant of a kernel failed, keeping its parent whole is off
    the ballot whatever the prior says, since the parent computes it — the cut is taken even when the one cut there is
    leaves the failed kernel, which then meets its own fork. The join is the kernel's exact identity, so a failure
    recorded on another kernel condemns nothing — that is how DeepSeek-V4's post block kept a fused arm whose every
    benched variant hung, until the failures were read."""
    from emmy.compiler.wire import kernel_identity

    cut = _kernel_sets(greedy.greedy_decide(prior=_NoSchedule(), placement_prior=_pieces_prior(1.0)))
    assert len(cut) > 1

    def kernels_with_failed(failed: set[str], weight: float) -> list[str]:
        decide = greedy.greedy_decide(prior=_NoSchedule(), placement_prior=_pieces_prior(weight), db=_Failures(failed))
        return [kernel_identity(k) for k in _kernel_sets(decide)]

    [whole] = kernels_with_failed(set(), -1.0)  # a prior penalizing pieces keeps the kernel whole
    assert whole not in kernels_with_failed({kernel_identity(cut[0])}, -1.0), "the parent of a failed kernel is cut"
    assert kernels_with_failed({"another"}, 1.0) == [kernel_identity(k) for k in cut], "a failure on another kernel condemns nothing"


@pytest.mark.parametrize("failed_at", ["whole", "piece"])
def test_a_failure_takes_the_keep_whole_arm_off_its_kernel(monkeypatch, failed_at: str) -> None:
    """Every piece a cut leaves computes part of its parent, so the failure of a kernel, or of a piece one of its
    cuts leaves, rules out keeping that kernel whole, and an arm that leaves the failed kernel is off the ballot. The
    prior here prefers fewer pieces, so with nothing failed the kernel stays whole."""
    from emmy.compiler.wire import kernel_identity

    case = "attention/sdpa-hd128-softmax-v-mma.json"

    def compile_with(failed: set[str]) -> list:
        return _kernel_sets(greedy.greedy_decide(prior=_NoSchedule(), placement_prior=_pieces_prior(-1.0), db=_Failures(failed)), case)

    [whole] = compile_with(set())
    cut = compile_with({kernel_identity(whole)})
    failed = whole if failed_at == "whole" else next(op for op in cut if any("__place_" in buffer for buffer in op.outputs))

    kept = {kernel_identity(op) for op in compile_with({kernel_identity(failed)})}
    assert kernel_identity(whole) not in kept and kernel_identity(failed) not in kept


def test_a_recorded_bench_failure_moves_the_next_compile_off_the_arm_that_hung(tmp_path) -> None:
    """The failure writer and the evidence pick name one kernel: ``persist_bench_failure`` files the ``bench_fail``
    row off the compiled CUDA op (``kernel_key``: the tile its schedule fork was offered), and the next compile's
    kernel-set fork reads it back under the identity of the arm it offers (``kernel_set_ranking``) — through the tune DB,
    with no mocked index — so the fused kernel that hung is off the ballot and the fork takes a cut. The GDN audit
    read three hangs of one kernel name as three picks of one arm, back when a piece of a cut kept its parent's name;
    this test pins what the rows do, by identity."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.cuda.ir import CudaOp
    from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.bench_record import persist_bench_failure
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.pins import pinned_knobs, unpinned_decisions
    from emmy.compiler.wire import kernel_identity
    from tests.compiler.pipeline.search.helpers import CARDS
    from tests.compiler.realization import helpers as corpus

    case = corpus.load_case(corpus.CASES_DIR / "fused/linear-add-place-cut-sm70.json")
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    db = SearchDB(tmp_path / "tune.db")

    def compile_once() -> list:
        with pinned_knobs(case.regime), unpinned_decisions():
            terminal, _ = Run(pipeline=Pipeline.build(CUDA_PASSES), ctx=ctx).resolve(
                case.program(), greedy.greedy_decide(placement_prior=None, db=db)
            )
        return [node for node in terminal.nodes.values() if isinstance(node.op, CudaOp)]

    [fused] = compile_once()  # no placement prior: the first arm, the kernel kept whole
    hang = RuntimeError(f'kernel "{fused.op.kernel_name}" did not complete within 2000 ms — hung kernel')
    assert persist_bench_failure(db, ctx, [fused], hang, 2e6) == [fused]
    assert [row.status for row in db.iter_perf_rows()] == ["bench_fail"]

    cut = compile_once()
    assert len(cut) > 1, "the fused arm whose kernel hung must lose to a cut"
    assert kernel_identity(fused.op) not in {kernel_identity(node.op) for node in cut}
    assert fused.op.kernel_name not in {node.op.kernel_name for node in cut}, "each piece is named by its own identity"


def test_a_retry_takes_each_kernel_set_fork_of_one_kernel_from_the_memo(monkeypatch) -> None:
    """One kernel meets its placement fork and then its split fork. A retry that shares the memo takes both
    decisions from it: neither fork reads the other's arm, so neither is ranked again."""
    from emmy.compiler.pipeline.pipeline import _structural_domain
    from tests.compiler.helpers import case_target_tile

    tile = case_target_tile("fused/norm-linear-f16-scalar-reduce.json")
    ranked: list[tuple] = []
    monkeypatch.setattr(greedy, "kernel_set_ranking", lambda fp, *_: (ranked.append(_structural_domain(fp.options)), list(fp.options))[1])
    ctx = SimpleNamespace(backend_name="cpu", structural_key=lambda: "ctx", gpu_name="")
    match = SimpleNamespace(root_node_id="node", rule=SimpleNamespace(name="030_cut"), graph=None)

    def forks() -> list[ForkPoint]:
        place = [
            DeferredFork(materialize=lambda: None, knobs={"PLACE": "fuse"}),
            DeferredFork(materialize=lambda: None, knobs={"PLACE@s_0123456789ab": "cut"}, structural=True),
        ]
        split = [
            DeferredFork(materialize=lambda: None, knobs={"REDUCE": ""}),
            DeferredFork(materialize=lambda: None, knobs={"REDUCE": "g2k"}),
        ]
        return [ForkPoint(match=match, options=options, root_op=tile, ctx=ctx) for options in (place, split)]

    memo: dict = {}
    first = [greedy.greedy_decide(memo=memo)(fp) for fp in forks()]
    assert ranked == [("PLACE",), ("REDUCE",)]
    retry = [greedy.greedy_decide(memo=memo)(fp) for fp in forks()]
    assert ranked == [("PLACE",), ("REDUCE",)], "the retry ranks neither fork again"
    assert [leaf_knobs(arm) for arm in retry] == [leaf_knobs(arm) for arm in first]
