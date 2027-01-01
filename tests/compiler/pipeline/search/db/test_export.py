"""The golden pools of a DB instance (``db/export.golden_pools`` / ``ranking.build_golden_groups``): one pool per
card, regime, exact kernel and sizes holding a golden file's rows, enumerated from the kernel's own definition — the
same candidates the golden's stored program opens through the whole tile pipeline, at unit scale — and the export
that writes them as a dataset the readers load back unchanged."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph
from emmy.compiler.pipeline.search.dataset import Dataset, GoldenPool
from emmy.compiler.pipeline.search.db import SearchDB
from emmy.compiler.pipeline.search.db.export import export_dataset, golden_pools, placement_pools
from emmy.compiler.pipeline.search.features import tile_signature
from emmy.compiler.pipeline.search.golden import GoldenFile, Measurements, import_rows, regime_context
from emmy.compiler.pipeline.search.golden.evidence import file_source, import_constants, import_file
from emmy.compiler.pipeline.search.pins import pinned_knobs
from emmy.compiler.pipeline.search.pool import PoolSample
from emmy.compiler.pipeline.search.ranking import build_golden_groups, build_placement_groups, enumerate_graph, enumerate_pool, pool_context
from tests.compiler.pipeline.search.helpers import CARDS, F16_MATMUL_STAMPS, GPU_5090, StubKernel, kernel_row, perf_row, tuned_db
from tests.compiler.realization import helpers as corpus

_MATMUL = "matmul/f16-mma-m128n128k128-f32.json"
_SPLIT = "matmul/f16-mma-splitk-deferred.json"
_CUT = "fused/linear-add-place-cut-sm70.json"


@pytest.mark.parametrize("reduced_accumulate", [False, True])
@pytest.mark.parametrize("cold", [False, True])
def test_recorded_pool_candidates_ignore_opposite_ambient_precision_and_cache(reduced_accumulate, cold):
    from emmy.compiler.pipeline.search.dataset import regime_of
    from emmy.compiler.pipeline.search.space import precision_pins

    document = GoldenFile.load(corpus.CASES_DIR / "matmul/f16-mma-f16acc-cp.json")
    regime = regime_of(cold, {"F16_MMA_F32_ACC": reduced_accumulate})
    pool = GoldenPool("NVIDIA A100 40GB", (8, 0), regime, document.kernels[0], {}, ())
    expected = precision_pins({"FAST_MATH": False, "F16_MMA_F32_ACC": reduced_accumulate})
    assert expected["F16_MMA_F32_ACC"] is reduced_accumulate and not expected["FAST_EXP"] and expected["CONTRACT_FMA"]
    assert pool.pins == {**expected, "COLD_CACHE": cold}
    draws = []
    for ambient in (False, True):
        with pinned_knobs({name: ambient for name in (*expected, "COLD_CACHE")}):
            ctx = replace(pool_context(pool), pool_sample=PoolSample(32, 0, ()))
            assert ctx.precision_pins() == expected and ctx.cold_cache is cold
            draws.append(enumerate_pool(pool, ctx))
    assert draws[0].rows == draws[1].rows and draws[0].total == draws[1].total
    tiles = [str(value) for row in draws[0].rows for name, value in row.items() if name.startswith("TILE")]
    assert any("f16_f16" in tile for tile in tiles) is reduced_accumulate


def test_a_kernel_pool_opens_the_candidates_its_golden_program_opens(tmp_path):
    """The DB pool is enumerated from the kernel's definition through the tile lowering alone; the golden
    file's program goes through the whole tile pipeline. Same candidates in the same order, the same golden
    row among them — so a rank over the DB is the rank the file-side fit computed. A pool holds only what a
    golden file sourced, and the builder's ``kernel`` narrows on the kernel's C name."""
    db = tuned_db(None, (_MATMUL,), source="golden:case")
    [pool], dropped = golden_pools(db)
    assert pool.kernel.formed and pool.name == pool.kernel.name and (pool.regime, pool.bindings) == ("", {}) and dropped == {}
    assert build_golden_groups([pool], kernel="k_ffffffffffff") == ([], [])
    groups, skipped = build_golden_groups([pool], kernel=pool.kernel.name)
    assert skipped == []
    [group] = groups
    assert (group.key, group.name, group.tier, group.gpu) == (f"{GPU_5090}/{pool.name}", pool.name, "warp", GPU_5090)

    case = corpus.load_case(corpus.CASES_DIR / _MATMUL)
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    with pinned_knobs(case.row.pins):
        file_side = enumerate_graph(case.program(), ctx)
    db_side = enumerate_pool(pool, pool_context(pool))
    assert group.total == file_side.total == len(group.feats) == len(db_side.rows)
    assert list(map(tile_signature, db_side.rows)) == list(map(tile_signature, file_side.rows))
    want = tile_signature(case.row.knobs)
    assert group.golden_ids == (next(i for i, row in enumerate(file_side.rows) if tile_signature(row) == want),)

    assert golden_pools(tuned_db(None, (_MATMUL,), source="measured")) == ([], {})

    # The export carries the group, its pool (rows and kernel definition) and the provenance to a directory and back.
    dataset = export_dataset(db, source="test", pool_sample=0, seed=0)
    back = Dataset.load(dataset.dump(tmp_path / "dataset"))
    [loaded] = back.golden
    assert (loaded.golden_ids, loaded.feat_names, loaded.total) == (group.golden_ids, group.feat_names, group.total)
    assert np.array_equal(loaded.feats, group.feats, equal_nan=True) and loaded.pools == (pool,)
    assert dataset.provenance["sources"] == {"golden:case": 1} and back.provenance == dataset.provenance


def test_a_carried_kernels_pool_offers_both_storages_and_a_golden_lands_on_its_own():
    """A kernel whose carried state fits shared memory offers its schedule rows in both storages, so the fit can
    learn either, and a golden row recorded in shared storage lands on that row, not on the global one of its
    schedule; one that spells no storage was measured in global storage and lands there. The process that built the
    group keeps nothing of its kernel."""
    from emmy.compiler.pipeline.passes.tile._row import _WALKS
    from emmy.compiler.pipeline.search.dataset import GoldenRow, KernelDef, regime_of
    from tests.compiler.passes.test_shared_carry import _PINS, _scan
    from tests.compiler.passes.test_shared_carry import _graph as carried_state_graph

    graph = carried_state_graph()
    scan = _scan(graph)
    kernel = KernelDef(loop_ir=graph.to_wire(), formed=True)
    ctx = Context.from_target((7, 0), gpu_name=CARDS[(7, 0)], precision={})
    schedule = {k: v for k, v in _PINS.items() if k in ("WORK", "REDUCE")}
    with pinned_knobs({"FAST_MATH": True}):
        file_side = enumerate_graph(graph, ctx, prefer=schedule)
    arms = {str(row[scan]) for row in file_side.rows if all(str(row.get(k)) == v for k, v in schedule.items())}
    assert arms == {"", "serial", "d1/smem"}
    shared, legacy = GoldenRow({**schedule, scan: "d1/smem"}, 1.0, "golden:a"), GoldenRow(dict(schedule), 1.05, "golden:b")
    pool = GoldenPool(CARDS[(7, 0)], (7, 0), regime_of(False, {"FAST_MATH": True}), kernel, {}, (shared, legacy))
    db_side = enumerate_pool(pool, pool_context(pool))
    assert [tile_signature(r) for r in db_side.rows] == [tile_signature(r) for r in file_side.rows]
    assert db_side.total == len(db_side.rows) == len(file_side.rows)
    assert _WALKS
    [group], skipped = build_golden_groups([pool])
    assert not _WALKS
    column = group.feat_names.index("D_state_shared")
    assert skipped == [] and len(set(group.golden_ids)) == 2
    assert sorted(group.feats[i, column] for i in group.golden_ids) == [0.0, 1.0]
    [sampled], skipped = build_golden_groups([pool], sample=4, seed=0)
    column = sampled.feat_names.index("D_state_shared")
    assert skipped == [] and sorted(sampled.feats[i, column] for i in sampled.golden_ids) == [0.0, 1.0]
    # A verified row the pool's fastest beats by more than measurement noise is no positive: it measured slower.
    slow = GoldenPool(CARDS[(7, 0)], (7, 0), regime_of(False, {"FAST_MATH": True}), kernel, {}, (shared, replace(legacy, us=2.0)))
    [group], skipped = build_golden_groups([slow])
    column = group.feat_names.index("D_state_shared")
    assert skipped == [] and [group.feats[i, column] for i in group.golden_ids] == [1.0]


def test_candidates_label_a_pool_by_how_much_slower_than_its_golden_they_measured(tmp_path):
    """The candidate file's rows on a golden pool's group label it: one measured more than ``POSITIVE_WITHIN``
    slower than the golden is a negative, one faster is no positive but a stale golden the export reports, one within
    the noise is neither. A verified row the golden beats by more than the noise is a negative too. All of them are
    measured rows, which the trainer never draws. The export reads the file as the DB holds it: a row of the pool's
    kernel in another regime is no candidate of the pool."""
    from emmy.compiler.pipeline.search.dataset import GoldenRow, KernelDef, regime_of
    from emmy.compiler.pipeline.search.db.export import with_candidates
    from emmy.compiler.pipeline.search.golden import Kernel, Row
    from tests.compiler.passes.test_shared_carry import _graph as carried_state_graph

    kernel = KernelDef(loop_ir=carried_state_graph().to_wire(), formed=True)
    regime = regime_of(False, {"FAST_MATH": True})
    bare = GoldenPool(CARDS[(7, 0)], (7, 0), regime, kernel, {}, ())
    rows = enumerate_pool(bare, pool_context(bare)).rows
    first = {}
    for i, row in enumerate(rows):
        first.setdefault(tile_signature(row), (i, {str(k): str(v) for k, v in row.items()}))
    (golden, knobs), (slow_golden, slow_knobs), *others = first.values()
    (slower, a), (faster, b), (near, c) = others[:3]
    pool = replace(bare, rows=(GoldenRow(knobs, 1.0, "golden:a"), GoldenRow(slow_knobs, 1.5, "golden:b")))
    timed = ((a, 1.2), (b, 0.5), (c, 1.05))
    rows = [
        Row(name=f"c{n}", kernel=0, pins=dict(pins), knobs=knobs, measurements=Measurements(emmy_us=us))
        for pins in ({"FAST_MATH": True}, {"FAST_MATH": False})
        for n, (knobs, us) in enumerate(timed)
    ]
    path = GoldenFile(gpu_name=pool.gpu, compute_cap=(7, 0), kernels=[Kernel(loop_ir=kernel.loop_ir, formed=True)], rows=rows).dump(
        tmp_path / "candidates.json"
    )
    [labeled], stale = with_candidates([pool], [path])
    by_time = sorted(labeled.candidates, key=lambda row: row.us)
    assert by_time == [GoldenRow(knobs, us, file_source("candidate", path)) for knobs, us in sorted(timed, key=lambda row: row[1])]
    assert stale == [(pool.gpu, pool.name, 0.5, 1.0)]
    assert with_candidates([pool], []) == ([pool], [])
    [group], skipped = build_golden_groups([labeled])
    assert skipped == [] and group.golden_ids == (golden,)
    assert group.negative_ids == tuple(sorted((slow_golden, slower)))
    assert group.measured_ids == tuple(sorted((golden, slow_golden, slower, faster, near)))


def test_the_placement_space_is_one_pool_per_fork_with_the_golden_arm_marked(tmp_path):
    """A golden that cut its kernel is, in the placement space, the parent's placement fork: the arms the cut
    pass offers unpinned — keep fused, one kernel; the cut, two — featurized from the kernels each leaves, the
    cut arm marked and the fused one not. The parent's pool holds the routing decision as its one row. A piece the
    golden left unsplit is a split fork with the unsplit arm marked; a piece with no kernel-set fork is skipped by
    name. The dataset round-trips with its space."""
    db = tuned_db(None, (_CUT,), source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    [parent] = [pool for pool in pools if pool.rows]
    [cut] = [row.knobs for row in parent.rows]
    assert len(pools) == 3 and len(cut) == 1 and set(cut.values()) == {"cut"}

    dataset = export_dataset(db, source="test", pool_sample=0, seed=0, space="placement")
    [group] = [group for group in dataset.golden if group.tier == "place"]
    assert (group.key, group.total, group.golden_ids) == (f"{parent.gpu}/{parent.name}", 2, (1,))
    assert list(group.feats[:, group.feat_names.index("P_n_pieces")]) == [1.0, 2.0]
    splits = [group for group in dataset.golden if group.tier == "split"]
    assert splits and all(split.golden_ids == (0,) and split.feats[0, split.feat_names.index("P_n_pieces")] == 1.0 for split in splits)
    assert {reason for *_, reason in dataset.skipped} == {"no kernel-set fork"} and dataset.measured == []

    back = Dataset.load(dataset.dump(tmp_path / "placement"))
    [loaded] = [group for group in back.golden if group.tier == "place"]
    assert back.provenance["space"] == "placement" and loaded.golden_ids == (1,) and np.array_equal(loaded.feats, group.feats)
    assert [pool.kernel.exact_identity for pool in loaded.pools] == [parent.kernel.exact_identity]


def test_symbolic_placement_fork_exports_in_the_dynamic_tier():
    """A recorded symbolic cut must export with the same regime its arm features carry."""
    golden = GoldenFile.load(Path(__file__).parents[5] / "recipes" / "DeepSeek-V4-Flash-0731" / "golden" / "v100_sm70.json")
    # The first symbolic kernel of the file a recorded route cuts.
    parents = [golden.kernel(route.parent) for route in golden.routing if "cut" in route.arm.values()]
    target = next(kernel.name for kernel in parents if Graph.from_wire(kernel.loop_ir).symbolic_hints())
    row = next(row for row in golden.rows if any(golden.kernel(route.parent).name == target for route in golden.path_to(row.kernel)))
    db = SearchDB()
    import_rows(db, regime_context(golden, row.pins), golden, [row], source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    pool = next(pool for pool in pools if pool.kernel.name == target)

    groups, _skipped = build_placement_groups(pools)

    mine = [group for group in groups if group.name == pool.name]
    assert mine and all(group.tier == "dyn" and group.dynamic for group in mine)


def test_a_static_piece_under_a_symbolic_root_exports_in_its_own_regime():
    """A cut recorded on a symbolic kernel leaves a piece with no symbolic axis (a statistic of a weight, computed
    once for every row); the fork on that piece is a static-regime group, whatever its root's regime, and the group's
    tier agrees with the rows it packs."""
    from emmy.compiler.dim import Dim
    from emmy.compiler.graph import Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import Pipeline
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
    from emmy.compiler.pipeline.search.dataset import GoldenRow, KernelDef, regime_of

    body = """
for m in 0..seq_len:
  for n in 0..64:
    for k in 0..256:
      wv = load w[n, k]
      sq = multiply(wv, wv)
      acc <- add(acc, sq) over k
    xv = load x[m, n]
    o = multiply(xv, acc)
    out[m, n] = o
"""
    rows = Dim("seq_len", hint=512)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("w", (64, 256), "f32"), node_id="w")
    graph.add_node(InputOp(), [], Tensor("x", (rows, 64), "f32"), node_id="x")
    graph.add_node(LoopOp(body=parse_body(body)), ["w", "x"], Tensor("out", (rows, 64), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["w", "x"], ["out"]
    lifted = Pipeline.build(["tile/lift"]).run(graph.copy(), ctx=Context.from_target((12, 0)))
    [node] = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    [seam] = cuttable_seams(node.op.with_io(lifted, node))
    kernel = KernelDef(loop_ir=graph.to_wire(), formed=True)
    regime = regime_of(False, {"FAST_MATH": True})
    pool = GoldenPool(GPU_5090, (12, 0), regime, kernel, {"seq_len": 512}, (GoldenRow({seam.spelling: "cut"}, 1.0, "golden:a"),))

    # The statistic alone, timed: a piece nobody timed or decided has no group.
    statistic = Graph()
    statistic.add_node(InputOp(), [], Tensor("w", (64, 256), "f32"), node_id="w")
    alone = """
for n in 0..64:
  for k in 0..256:
    wv = load w[n, k]
    sq = multiply(wv, wv)
    acc <- add(acc, sq) over k
  out[n] = acc
"""
    statistic.add_node(LoopOp(body=parse_body(alone)), ["w"], Tensor("out", (64,), "f32"), node_id="out")
    statistic.inputs, statistic.outputs = ["w"], ["out"]
    whole = (GoldenRow({}, 1.0, "golden:a"),)
    timed = replace(pool, kernel=KernelDef(loop_ir=statistic.to_wire(), formed=True), rows=whole, priced=whole)

    groups, _skipped = build_placement_groups([pool, timed])
    groups = [group for group in groups if group.name == pool.name]

    assert groups and all((group.tier == "dyn") == group.dynamic for group in groups)
    assert {group.tier == "dyn" for group in groups} == {True, False}


def test_a_golden_over_a_kernel_set_is_one_pool_per_piece():
    """A golden that lowers to several kernels — a deferred split-K, its main kernel and its combine — is one
    pool per piece, each holding the receipt measured on that kernel, where the file-side builder had one pool
    for the whole target's forks."""
    pools, _dropped = golden_pools(tuned_db(None, (_SPLIT,), source="golden:case"))
    assert len(pools) == 2 and [len(pool.rows) for pool in pools] == [1, 1]
    assert len({pool.kernel.exact_identity for pool in pools}) == 2
    assert all(row.source == "golden:case" for pool in pools for row in pool.rows)


def test_a_split_a_golden_took_is_the_label_at_the_split_fork():
    """A golden that split its kernel across CTAs is, in the placement space, the kernel's split fork: the unsplit
    arm, one kernel, beside every split width, two — the width the golden recorded marked. The pieces it minted
    split nothing further and are skipped by name."""
    from emmy.compiler.pipeline.search.ranking import placement_decisions, pool_context, walk_placement

    db = tuned_db(None, (_SPLIT,), source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    [parent] = [pool for pool in pools if pool.rows]
    assert [row.knobs for row in parent.rows] == [{"REDUCE": "g2k"}]
    [fork], unmatched = walk_placement(parent, pool_context(parent), placement_decisions(pools, parent), own=True)
    assert unmatched == [] and fork.tier == "split" and fork.labels[0] == "unsplit" and [fork.labels[i] for i in fork.positives] == ["g2k"]

    [group] = export_dataset(db, source="test", pool_sample=0, seed=0, space="placement").golden
    assert (group.key, group.tier, group.golden_ids) == (f"{parent.gpu}/{parent.name}", "split", tuple(fork.positives))
    assert group.feats[0, group.feat_names.index("P_n_pieces")] == 1.0
    assert set(group.feats[1:, group.feat_names.index("P_n_pieces")]) == {2.0}


def test_the_right_arms_of_a_fork_are_those_within_noise_of_the_best_price():
    """A golden records one arm of two that measure alike, and which one was the draw of a run. So an arm the DB prices
    within noise of the best is right beside the recorded one; an arm priced beyond it is not, the recorded one among
    them, one with a piece nobody timed has no price, and a decision only another card's golden took does not count. The
    label the fit reads and the reproduction gate's verdict are one."""
    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.prior.reproduce import reproduce_placement
    from emmy.compiler.pipeline.search.ranking import (
        POSITIVE_WITHIN,
        placement_decisions,
        pool_context,
        priced_arms,
        walk_placement,
    )

    db = tuned_db(None, (_SPLIT, _CUT), source="golden:case")
    [parent] = [pool for pool in placement_pools(db, golden_pools(db)[0]) if pool.rows and pool.rows[0].knobs == {"REDUCE": "g2k"}]
    ctx, identity = pool_context(parent), parent.kernel.exact_identity
    [(_recorded, us)] = db.priced_arms(ctx, identity, bindings={})
    pieces = [child for (child,) in db._conn.execute("SELECT child FROM routing WHERE parent = ? ORDER BY position", (identity,))]
    untimed = next(pool.kernel.exact_identity for pool in golden_pools(db)[0] if pool.gpu != parent.gpu)

    def right(whole: float) -> list[str]:
        db.record_perf(ctx, identity, bindings={}, knobs={}, status="ok", us=whole)
        pools = placement_pools(db, golden_pools(db)[0])
        pool = next(pool for pool in pools if pool.kernel.exact_identity == identity and pool.regime == parent.regime)
        [fork], _ = walk_placement(pool, ctx, placement_decisions(pools, pool), own=True, priced=priced_arms(pools, pool))
        [verdict] = [verdict for verdict in reproduce_placement(pools, None) if verdict.pool is pool]
        assert verdict.golden == " | ".join(fork.labels[i] for i in fork.positives)
        groups = export_dataset(db, source="test", pool_sample=0, seed=0, space="placement").golden
        assert tuple(fork.positives) in [group.golden_ids for group in groups if group.name == pool.name]
        assert fork.labels[fork.pick] == "g2k", "the walk still takes the recorded arm"
        return [fork.labels[i] for i in fork.positives]

    # g4k: the same pieces and one of them again, priced beyond noise. g8k: a piece timed on another card alone, with a cut
    # this card's golden did not take. g16k: the cheapest of all, not taken either. The first two it took in another regime.
    db.record_routing(RoutingRow(parent=untimed, arm={"REDUCE": "g2a"}, children=(pieces[0],)), source="golden:case")
    other = Context.from_target(parent.cap, gpu_name=parent.gpu, precision={"FAST_MATH": True})
    for split, children in (("g4k", (*pieces, pieces[0])), ("g8k", (untimed,)), ("g16k", (pieces[0],))):
        db.record_routing(RoutingRow(parent=identity, arm={"REDUCE": split}, children=children), source="golden:case")
        if split != "g16k":
            db.record_taken(other, identity, bindings={}, arm={"REDUCE": split}, source="golden:case")
    assert right(us * (POSITIVE_WITHIN - 0.01)) == ["unsplit", "g2k"]
    assert right(us * (POSITIVE_WITHIN + 0.01)) == ["g2k"]
    assert right(us / 2) == ["unsplit"], "the recorded split takes twice as long"


def test_a_piece_nobody_timed_or_decided_teaches_nothing():
    """A golden that cut a kernel and recorded nothing of a piece does not say that the piece is right whole: it may never
    have finished. The cut stays a label, and so does a piece that has a time."""
    db = tuned_db(None, (_CUT,), source="golden:case")
    [piece] = [pool.kernel.exact_identity for pool in golden_pools(db)[0] if len(pool.kernel.op().axes) == 3]

    def taught() -> list[str]:
        return [group.tier for group in export_dataset(db, source="test", pool_sample=0, seed=0, space="placement").golden]

    assert taught() == ["place", "split", "split"], "the cut, and the piece's own split fork in the walk and on its own"
    db._conn.execute("DELETE FROM perf WHERE kernel = ?", (piece,))
    assert taught() == ["place"]


@pytest.mark.parametrize("pieces, counted", [((0,), True), ((0, 1, 0), False)], ids=["faster", "slower"])
def test_a_second_timed_decision_counts_where_it_beats_the_first(pieces, counted):
    """Two decisions on one kernel share a piece, so the way down to its row names one of them. The other one counts as taken
    too, and is the label, where the sum of its pieces is the faster one."""
    document = replace(GoldenFile.load(corpus.CASES_DIR / _CUT, repository=False), gpu_name=CARDS[7, 0])
    first, second = document.routing[0], {"REDUCE": "g2k"}
    document.add_routing(replace(first, arm=second, children=tuple(first.children[i] for i in pieces)))
    row = replace(document.rows[0], measurements=Measurements(emmy_us=5.0))
    document.rows[:] = [replace(row, kernel=ref, name=f"piece{ref}") for ref in first.children]
    db = SearchDB()
    import_rows(db, regime_context(document, row.pins), document, document.rows, source="golden:case")

    parent = document.identities()[first.parent]
    [pool] = [pool for pool in placement_pools(db, golden_pools(db)[0]) if pool.kernel.exact_identity == parent]
    assert (pool.rows[0].knobs == second) == counted
    assert len([taken for taken in db.iter_taken() if taken[2] == parent]) == 1 + counted


def test_a_layout_decision_on_another_kernel_steers_no_cut():
    """A layout decision spells several keys, like a several-seam cut, but cuts nothing: one recorded on another
    kernel of the card leaves this kernel's walk as it was."""
    from emmy.compiler.pipeline.search.ranking import placement_decisions, pool_context, walk_placement

    db = tuned_db(None, (_CUT,), source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    [parent] = [pool for pool in pools if pool.rows]
    decisions = placement_decisions(pools, parent)
    forks, _unmatched = walk_placement(parent, pool_context(parent), decisions, own=True)
    layout = {**decisions, "another": {"LAYOUT@w1": "source", "LAYOUT@w2": "source"}}
    assert walk_placement(parent, pool_context(parent), layout, own=True) == (forks, _unmatched)


def test_placement_export_includes_weight_layout_from_golden_program(tmp_path):
    """A kernel body alone has no constant provenance; the constants its golden program binds, filed at import,
    supply the layout fork."""
    from emmy.compiler.pipeline.search.ranking import placement_decisions, pool_context, priced_arms, walk_placement

    document = GoldenFile.load(Path(__file__).parents[5] / "emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json")
    row = next(row for row in document.rows if row.name.startswith("linear.sq.k3584.m512.") and row.knobs)
    source = "golden:case"
    db = SearchDB()
    import_rows(db, regime_context(document, row.pins), document, [row], source=source)
    assert import_constants(db, document, [row], source=source) > 0
    pools = placement_pools(db, golden_pools(db)[0])
    [pool] = [pool for pool in pools if pool.kernel.name == document.kernel(row.kernel).name]
    # The row is the kernel's own time, which is what says that its weight stays folded.
    decisions, priced = placement_decisions(pools, pool), priced_arms(pools, pool)
    forks, unmatched = walk_placement(pool, pool_context(pool), decisions, own=True, priced=priced)
    assert unmatched == []
    [layout] = [fork for fork in forks if fork.tier == "layout"]
    assert (layout.labels, layout.positives) == (["folded", "source"], [0])

    dataset = export_dataset(db, source="test", pool_sample=0, seed=0, space="placement")
    [group] = [group for group in dataset.golden if group.tier == "layout" and group.name == pool.name]
    assert group.golden_ids == (0,) and group.total == 2
    [loaded] = [
        group for group in Dataset.load(dataset.dump(tmp_path / "placement")).golden if group.tier == "layout" and group.name == pool.name
    ]
    assert loaded.pools[0].placement_constants == pool.placement_constants


def test_an_imported_files_constants_reach_its_placement_pool(tmp_path):
    """The import files, beside a target's rows, the constant inputs its program binds at the row's sizes; the
    placement export reads them off the instance under the file's source, so the dataset DB alone opens the forks a
    deploy sees and no golden file is opened again. A target is reached by a row of its own or by a piece's."""
    from emmy.compiler.ir.base import ConstantOp

    case = corpus.load_case(corpus.CASES_DIR / "fused/computed-a-linear-tma-d1.json")
    measured = Measurements(emmy_us=1.0, reference_us=1.0, reference_backend="corpus")
    document = replace(case.document, gpu_name=CARDS[case.compute_cap], rows=[replace(row, measurements=measured) for row in case.rows])
    path = document.dump(tmp_path / "golden.json")
    source = file_source("golden", path)
    db = SearchDB()
    counts = import_file(db, path, source)
    assert counts["constants"] == 1 and counts["perf rows"] == len(document.rows)

    [target] = document.targets()
    [pool] = placement_pools(db, golden_pools(db)[0])
    bound = document.executable(target, pool.bindings)
    assert pool.kernel.exact_identity == target.exact_identity and set(pool.placement_constants) == {"linear_wt"}
    assert pool.placement_constants == {name: bound.nodes[name].op.to_wire() for name in pool.placement_constants}
    assert all(isinstance(ConstantOp.from_wire(wire), ConstantOp) for wire in pool.placement_constants.values())
    assert db.constants() == {(source, target.exact_identity, "{}"): pool.placement_constants}

    groups = export_dataset(db, source="test", pool_sample=0, seed=0, space="placement").golden
    assert groups and all(group.pools[0].placement_constants == pool.placement_constants for group in groups)


def test_a_placement_label_is_what_the_golden_of_that_card_did():
    """One card's golden cut the kernel; another's only measured it whole. Each card keeps its own label: the first
    card's cut beats the kernel whole there, whatever the other card measured."""
    db = tuned_db(None, (_CUT,), source="golden:case")
    [parent] = [pool for pool in placement_pools(db, golden_pools(db)[0]) if pool.rows]
    other = "NVIDIA Tesla V100 SXM3 32GB"
    whole = dict(bindings=parent.bindings, knobs={"WORK": "t1"})
    db.record_perf_row(perf_row(parent.kernel.exact_identity, us=3.0, gpu=parent.gpu, cc=70, source="golden:case", **whole))
    db.record_perf_row(perf_row(parent.kernel.exact_identity, us=1.0, gpu=other, cc=70, source="golden:other", **whole))
    assert {pool.gpu for pool in golden_pools(db)[0] if pool.kernel == parent.kernel} == {parent.gpu, other}
    dataset = export_dataset(db, source="test", pool_sample=0, seed=0, space="placement")
    assert {group.gpu: group.golden_ids for group in dataset.golden if group.tier == "place"} == {parent.gpu: (1,), other: (0,)}


def test_a_cut_a_golden_took_is_the_label_with_no_piece_measured():
    """What a golden did is the label, not what it measured: a file whose rows lost their times still says where
    it cut the kernel, and the placement space marks that cut though the DB holds no measurement of any piece."""
    case = corpus.load_case(corpus.CASES_DIR / _CUT)
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    db = SearchDB()
    assert import_rows(db, ctx, case.document, [replace(row, measurements=None) for row in case.rows], source="golden:case") == 0
    pools, _dropped = golden_pools(db)
    [parent] = placement_pools(db, pools)
    [cut] = [row.knobs for row in parent.rows]
    assert pools == [] and parent.gpu == CARDS[case.compute_cap] and len(cut) == 1 and set(cut.values()) == {"cut"}


def test_a_pool_of_a_kernel_formed_from_no_loop_op_is_skipped_by_name():
    """A piece carved from a twisted tree has no definition the lowering takes back to it; its rows are counted
    out under their kernel's name rather than enumerated through a body that would make another kernel."""
    db = SearchDB()
    db.record_kernel(kernel_row("twisted", formed=False))
    db.record_perf_row(perf_row("twisted", us=500.0, source="golden:case"))  # plausible: admitted
    groups, skipped = build_golden_groups(golden_pools(db, lambda row: StubKernel(F16_MATMUL_STAMPS))[0])
    assert groups == [] and skipped == [(GPU_5090, "k_twisted", "kernel formed from no loop op")]


def test_a_several_seam_cut_is_walked_one_seam_at_a_time():
    """A golden that cut a kernel at several seams, one of them on a piece of its own, is in the placement space the
    sequence of single cuts a deploy with no recorded route takes: at the kernel's fork the single seams carving a piece of the
    recorded kernel set are positive; the fork of the piece each cut leaves to cut is the next, with the seams still to
    cut positive; the last such piece is a piece of the set and stays whole. No arm cuts several seams at once, and the
    reproduction gate grades every fork on the way."""
    from emmy.compiler.pipeline.search.prior.reproduce import reproduce_placement, reproduction_rate
    from emmy.compiler.pipeline.search.ranking import placement_decisions, pool_context, priced_arms, walk_placement

    golden = GoldenFile.load(Path(__file__).parents[5] / "recipes" / "DeepSeek-V4-Flash-0731" / "golden" / "v100_sm70.json")
    # The first kernel of the file a recorded route cuts at several seams: named by its place, so a re-key moves nothing.
    several = next(route for route in golden.routing if sum(value == "cut" for value in route.arm.values()) > 1)
    target = golden.kernel(several.parent).name
    row = next(row for row in golden.rows if any(golden.kernel(route.parent).name == target for route in golden.path_to(row.kernel)))
    db = SearchDB()
    # Every row of the kernel set: a piece with neither a time nor a decision has no fork.
    rows = [each for each in golden.rows if each.kernel in golden.kernel_set(several.parent) and each.pins == row.pins]
    import_rows(db, regime_context(golden, row.pins), golden, rows, source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    parent = next(pool for pool in pools if pool.kernel.name == target and pool.rows)
    seams = sum(value == "cut" for value in parent.rows[0].knobs.values())
    assert seams == len(several.arm) > 1

    decisions, priced = placement_decisions(pools, parent), priced_arms(pools, parent)
    forks, unmatched = walk_placement(parent, pool_context(parent), decisions, own=True, priced=priced)

    assert unmatched == [] and [fork.tier for fork in forks] == ["place"] * (seams + 1)
    assert all(" " not in label for fork in forks for label in fork.labels), "no arm cuts several seams at once"
    # One seam a fork on the way to the set, then the last piece stays whole.
    assert all(fork.positives and fork.pick == fork.positives[0] for fork in forks)
    assert all(fork.labels[fork.pick] != "fuse" for fork in forks[:-1]) and forks[-1].labels[forks[-1].pick] == "fuse"
    assert reproduction_rate([verdict for verdict in reproduce_placement(pools, None) if verdict.pool is parent]) == 1.0


def test_a_piece_reached_through_its_parents_pool_carries_the_next_recorded_cut():
    """A golden that cut a piece, then cut a piece that cut left, records the second cut on that piece under
    its identity. Walked as its own pool, that piece's fork is that cut; walked from its parent's pool, the piece
    is minted inside the piece's program, and its identity must be the one the file records, or the walk keeps it whole
    and labels the same fork "fuse" — two labels on one feature row, which no prior reproduces both of. That held only
    while the normal form had one fixed point for the piece's body: with two (the sibling reductions merged in one loop
    or kept apart by a value between them), the two programs lifted to trees whose seams carved different halves. The
    RTX 5090 golden cuts a piece three times this way."""
    from emmy.compiler.pipeline.search.prior.reproduce import reproduce_placement, reproduction_rate
    from emmy.compiler.pipeline.search.ranking import placement_decisions, pool_context, walk_placement

    golden = GoldenFile.load(Path(__file__).parents[5] / "emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json")
    # The pieces its successive cuts left to cut further, each a kernel of its own name.
    cut = {route.parent for route in golden.routing if "cut" in route.arm.values()}
    left = {child for route in golden.routing if "cut" in route.arm.values() for child in route.children}

    def thrice(ref: int) -> bool:
        """Whether the kernel set under ``ref`` is cut three times, one seam and one decision a kernel."""
        below = [route for route in golden.routing if route.parent in golden.kernel_set(ref)]
        return len(below) == 3 == len({route.parent for route in below}) and all(list(route.arm.values()) == ["cut"] for route in below)

    # The first piece of the file a cut left that is cut three times this way: named by its place, so a re-key moves
    # nothing.
    ref = next(ref for ref in sorted(cut & left) if thrice(ref))
    piece = golden.kernel(ref).name
    deeper_names = {golden.kernel(below).name for below in golden.kernel_set(ref) if below in cut and below != ref}
    rows = [row for row in golden.rows if row.kernel in golden.kernel_set(ref)]
    db = SearchDB()
    import_rows(db, regime_context(golden, rows[0].pins), golden, rows, source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    [first] = [pool for pool in pools if pool.kernel.name == piece]
    deeper = [pool for pool in pools if pool.kernel.name in deeper_names and pool.rows]

    def walk(pool):
        return walk_placement(pool, pool_context(pool), placement_decisions(pools, pool), own=True)

    walked, unmatched = walk(first)
    picks, cuts = [fork.labels[fork.pick] for fork in walked], len(deeper) + 1
    assert unmatched == [] and len(picks) >= cuts and "fuse" not in picks[:cuts], "the piece's walk takes every recorded cut below it"
    # The last piece stays whole, and has no fork at all where it offers no cut.
    assert picks[cuts:] in ([], ["fuse"])
    # The next piece's fork, reached from the piece, carries a cut: the one that piece's own pool records on it.
    assert [walked[1].labels[i] for i in walked[1].positives] != ["fuse"]
    assert {walked[1].labels[i] for i in walked[1].positives} & {walk(pool)[0][0].labels[walk(pool)[0][0].pick] for pool in deeper}
    assert reproduction_rate([verdict for verdict in reproduce_placement(pools, None) if verdict.pool is first]) == 1.0


def test_a_composed_route_is_no_arm_of_the_walk():
    """A pinned compile consumed three seams as one decision; the walk never offers that arm. Where no single seam
    reaches the kernel set it left (two of its pieces are the producers of two seams, spliced into one kernel), the
    kernel is counted out by name rather than labelled with a route no deploy can take."""
    from emmy.compiler.pipeline.search.ranking import placement_decisions, pool_context, walk_placement

    db = tuned_db(None, ("attention/rmsnorm-qk-sdpa-composed-cut.json",), source="golden:case")
    pools = placement_pools(db, golden_pools(db)[0])
    [parent] = [pool for pool in pools if pool.rows and pool.kernel.formed and "cut" in pool.rows[0].knobs.values()]
    assert sum(value == "cut" for value in parent.rows[0].knobs.values()) == 3

    forks, unmatched = walk_placement(parent, pool_context(parent), placement_decisions(pools, parent), own=True)

    assert unmatched == [parent.kernel.exact_identity[:12]], "the recorded set is out of reach one seam at a time"
    assert [fork.tier for fork in forks] == ["split"], "no placement fork is labelled"


def test_constants_follow_the_input_names_of_the_kernel_copy_the_db_keeps(tmp_path):
    """Two files can store one kernel under other input names, and the DB keeps the first copy it imports. The
    constants a later file binds are filed under that copy's names, which the placement walk restores them by."""
    case = corpus.load_case(corpus.CASES_DIR / "fused/computed-a-linear-tma-d1.json")
    measured = Measurements(emmy_us=1.0, reference_us=1.0, reference_backend="corpus")
    document = replace(case.document, gpu_name=CARDS[case.compute_cap], rows=[replace(row, measurements=measured) for row in case.rows])
    [target] = document.targets()
    db = SearchDB()
    renamed = replace(target, loop_ir=json.loads(json.dumps(target.loop_ir).replace("linear_wt", "other_wt")))
    db.record_kernel(renamed.keyed(target.exact_identity))
    import_file(db, document.dump(tmp_path / "golden.json"), "golden:test")
    [pool] = placement_pools(db, golden_pools(db)[0])
    assert set(pool.placement_constants) == {"other_wt"}
    assert set(pool.placement_constants) <= set(pool.kernel.program(pool.bindings).inputs)


@pytest.mark.parametrize("name", ["FAST_EXP", "F16_MMA_F32_ACC", "FP8_MMA"])
def test_golden_pools_keep_an_independent_precision_regime_apart(monkeypatch, name):
    """A row measured with one precision decision overridden is a pool of its own, in the regime its own decisions
    spell: the ambient policy of the process that builds the pools is no row's context."""
    from emmy.compiler.pipeline.search.dataset import regime_of
    from emmy.compiler.pipeline.search.space import precision_pins

    monkeypatch.setenv("EMMY_FAST_MATH", "1")
    monkeypatch.setenv(f"EMMY_{name}", "0")
    db = tuned_db(None, ("fused/norm-linear-f16-scalar-reduce.json",), source="golden:case", us=500.0)
    original = list(db.iter_perf_rows())
    for row in original:
        db.record_perf_row(replace(row, precision={"FAST_MATH": False, name: True}))
    rows = list(db.iter_perf_rows())
    assert len(rows) == 2 * len(original) and {row.precision[name] for row in rows} == {False, True}
    pools, dropped = golden_pools(db)
    assert not dropped and len(pools) == len(rows)
    for pool in pools:
        ctx = pool_context(pool)
        assert ctx.precision_pins() == precision_pins(pool.pins)
        assert sum(row.precision == ctx.precision_pins() and row.cold_cache == ctx.cold_cache for row in rows) == len(original)
        assert pool.regime == regime_of(ctx.cold_cache, ctx.precision_pins())
