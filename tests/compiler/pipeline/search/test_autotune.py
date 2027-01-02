"""The autotuner's proposals: the prior's best rows first, then rows near what measured fast, never a row twice; and
its candidates: every schedule row crossed with the arms of the forks the kernel lowering opens afterwards."""

import argparse
import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.pipeline.passes.tile._fromloop import node_ports
from emmy.compiler.pipeline.search.autotune import START, Autotuner, _encode, prior_scores, schedule_space
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.passes.test_shared_carry import _graph as _carried_state_graph
from tests.compiler.passes.test_shared_carry import _scan


def _space():
    rows = [
        {"WORK": f"w{w}x{h}", "TILE": f"mma_m16n8k16_f16_f32/f{f}x2/k{k}", "STAGE": s}
        for w in (1, 2, 4)
        for h in (1, 2, 4)
        for f in (1, 2, 4, 8)
        for k in (2, 4, 8)
        for s in ("d1/smem", "d2/smem-tma")
    ]

    # A smooth latency with its optimum at w4x2 / f4 / k4 / d2, far from where the scores point.
    def us(r):
        w, h = (int(x) for x in r["WORK"][1:].split("x"))
        f, k = int(r["TILE"].split("/f")[1].split("x")[0]), int(r["TILE"].split("/k")[1])
        return (
            10
            + (math.log2(w) - 2) ** 2
            + (math.log2(h) - 1) ** 2
            + (math.log2(f) - 2) ** 2
            + (math.log2(k) - 2) ** 2
            + (r["STAGE"] != "d2/smem-tma")
        )

    return rows, us, [float(i) for i in range(len(rows))]


def test_prior_best_rows_come_first():
    rows, _, scores = _space()
    tuner = Autotuner(rows, scores[::-1])
    assert tuner.propose(4) == [len(rows) - 1 - i for i in range(4)]


def test_finds_the_optimum_from_a_bad_start_without_repeats():
    rows, us, scores = _space()
    tuner = Autotuner(rows, scores)
    proposed: list[int] = []
    while len(tuner.us) < 60:
        batch = tuner.propose(8)
        assert batch and not set(batch) & set(proposed)
        proposed += batch
        tuner.observe((i, us(rows[i])) for i in batch)
    assert us(rows[tuner.best()]) == min(us(r) for r in rows)


def test_failed_rows_are_never_the_best():
    rows, _, scores = _space()
    tuner = Autotuner(rows, scores)
    first = tuner.propose(START)
    tuner.observe([(first[0], math.inf), *((i, 20.0 + i) for i in first[1:])])
    assert tuner.best() == first[1]
    assert first[0] not in tuner.propose(8)


@pytest.mark.parametrize("latency", [1.0, math.inf])
def test_a_schedule_with_only_off_values_is_measured_once(latency):
    """The scalar/default row is still a candidate when it has no numeric or categorical knob parts."""
    row = {"WORK": "", "RASTER": ""}
    tuner = Autotuner([row], [0.0])
    assert tuner.propose(12) == [0]
    assert tuner.rows[0] == row
    tuner.observe([(0, latency)])
    assert tuner.propose(12) == []
    assert tuner.best() == (0 if math.isfinite(latency) else None)


def test_featureless_candidates_survive_the_bayesian_phase_without_repeats():
    """Zero-dimensional points have equal distance; observation still distinguishes measured candidates."""
    tuner = Autotuner([{"WORK": ""} for _ in range(START + 2)], list(range(START + 2)))
    assert tuner.propose(START) == list(range(START))
    tuner.observe((index, 1.0 + index) for index in range(START))
    assert tuner.propose(8) == [START, START + 1]
    tuner.observe([(START, math.inf), (START + 1, 0.5)])
    assert tuner.best() == START + 1
    assert tuner.propose(8) == []


@pytest.mark.parametrize(("cells", "rows"), [(1, [{}]), (4, [{"TILE": ""}, {"TILE": "f2"}, {"TILE": "f4"}])])
def test_a_kernel_with_no_choice_of_threads_keeps_its_rows(cells, rows):
    """A row names only what its kernel leaves open. A kernel with one ``WORK`` value names none, and its rows are
    candidates all the same; one cell leaves nothing open, and its one schedule is the row of no knob, measured once."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (cells,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (cells,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    op, offered = schedule_space(graph, ctx := Context.from_target((9, 0)))
    assert offered == rows
    tuner = Autotuner(offered, prior_scores(op, offered, ctx))
    assert sorted(tuner.propose(12)) == list(range(len(rows)))


def test_candidates_spell_the_carried_states_storage_on_every_row_that_can_hold_it():
    """A kernel that carries a state has a ``STAGE`` site for it, at the carrying fold. Its rows offer the state in
    global memory in one launch and launched once a step (``serial``), and in shared memory, whose rows a
    one-dimensional thread tile runs and no other."""
    with pinned_knobs({"FAST_MATH": True}):
        graph = _carried_state_graph()
        scan = _scan(graph)
        _, rows = schedule_space(graph, Context.from_target((7, 0)))
    assert rows and all("WORK" in row for row in rows)
    assert {row[scan] for row in rows} == {"", "serial", "d1/smem"}
    shared = {row["WORK"] for row in rows if row[scan] == "d1/smem"}
    assert shared and all(work.startswith("t") and "x" not in work for work in shared)


def test_a_two_valued_knob_keeps_its_arms_apart_and_the_other_arm_is_proposed_next():
    """Global storage is not shared storage to the process: the two arms are distinct points, and once one measures
    the other is a one-part neighbour of the best row, so the next proposal reaches it."""
    rows = [{"WORK": f"t{t}", "STAGE": s} for t in (128, 256, 512) for s in ("", "d1/smem")]
    _, points = _encode(rows)
    assert not np.allclose(points[0], points[1])
    tuner = Autotuner(rows, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    tuner.observe([(0, 100.0), (2, 110.0), (4, 120.0)])
    assert 1 in tuner.propose(1)


def test_a_programs_tune_prices_an_arm_the_compile_did_not_take_from_its_kernels_alone(tmp_path):
    """What a tune of a whole program stands on, with no card: each kernel of the kernel set the compile takes is
    a program of its own, the same kernel with no fork left open; an arm the compile did not take is taken on the
    fork's kernel alone and leaves the kernels the whole program would; and once those kernels hold rows that beat
    the first set's, with the decision stored as a routing row, the next compile takes that arm."""
    from emmy.compiler.pipeline.search.autotune import kernel_set
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.inventory import record_measured_routing
    from emmy.compiler.pipeline.search.pins import unpinned_decisions
    from emmy.compiler.wire import kernel_bindings, kernel_identity, kernel_tile
    from tests.compiler.pipeline.search.helpers import CARDS
    from tests.compiler.realization import helpers as corpus

    case = corpus.load_case(corpus.CASES_DIR / "fused/linear-add-place-cut-sm70.json")
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    db = SearchDB(tmp_path / "tune.db")

    def identities(found) -> list:
        return sorted(kernel_identity(op) for op, _ in found.kernels)

    def measure(found, us: float) -> None:
        for op, _ in found.kernels:
            db.record_kernel(kernel_row(kernel_tile(op)))
            db.record_perf(ctx, kernel_identity(op), bindings=kernel_bindings(kernel_tile(op)), knobs={}, status="ok", us=us)
        record_measured_routing(db, found.decisions, set(identities(found)))

    with pinned_knobs(case.regime), unpinned_decisions():
        first = kernel_set(case.program(), ctx, db)
        for op, alone in first.kernels:
            again = kernel_set(alone.program.copy(), ctx, db)
            assert identities(again) == [kernel_identity(op)]
            assert all(len(arms) == 1 for _, _, arms, _ in again.forks), "a kernel alone has no fork left to decide"
        _kernel, alone, arms, taken = first.forks[0]
        assert len(arms) > 1 and taken == arms[0], "with nothing measured the compile takes the placement prior's first arm"
        other = kernel_set(alone.program.copy(), ctx, db, take=arms[1])
        assert other.forks[0][3] == arms[1] and identities(other) != identities(first)

        measure(first, 100.0)
        assert identities(kernel_set(case.program(), ctx, db)) == identities(first)
        measure(other, 1.0)
        assert identities(kernel_set(case.program(), ctx, db)) == identities(other), "the measured arm must be taken"


def test_a_kernel_alone_keeps_the_paging_of_the_buffers_it_reads():
    """A paged buffer takes fewer schedules (no TMA), so a kernel tuned alone must stay paged as its program
    declares, or its rows are schedules the program's compile never offers."""
    from emmy.compiler.pipeline.search.autotune import kernel_set
    from emmy.compiler.pipeline.search.pins import unpinned_decisions
    from tests.compiler.pipeline.search.helpers import CARDS
    from tests.compiler.realization import helpers as corpus

    case = corpus.load_case(corpus.CASES_DIR / "fused/linear-add-place-cut-sm70.json")
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    program = case.program()
    name = program.inputs[0]
    program.hints.set("cuda.paged_buffers", ((name, 0, 1), ("absent", 0, 1)))
    with pinned_knobs(case.regime), unpinned_decisions():
        found = kernel_set(program, ctx, None)
    reading = [alone.program for _, alone in found.kernels if alone.program.buffer(name) is not None]
    assert reading, "some kernel of the set reads the paged input"
    assert all(alone.hints.get("cuda.paged_buffers", ()) == ((name, 0, 1),) for alone in reading)


def test_a_split_of_a_recurrence_gives_each_piece_what_it_reads_at_the_shape_it_reads_it():
    """A split leaves pieces that run states of their own. How such a state is laid out is that kernel's own schedule's
    choice (every step, or the last two alone), so it is no input of the piece that reads the kernel's result, and no
    output two schedules are compared by."""
    from emmy.compiler.backend.plan import plan_from_graph
    from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.search.autotune import kernel_set
    from tests.compiler.ir.test_carried_state import _graph as recurrence

    ctx = Context.from_target((12, 0))
    found = kernel_set(Pipeline.build(LOOP_PASSES).run(recurrence(steps=4), ctx=ctx), ctx)
    splits = [(alone, arm) for _, alone, arms, _ in found.forks for arm in arms if "g4k" in arm.values()]
    fed = behind_a_state = 0
    for alone, arm in splits:
        pieces = kernel_set(alone.program.copy(), ctx, take=arm, ahead=alone.ahead).kernels
        states = {name for op, _ in pieces for name in node_ports(op)}
        for _, piece in pieces:
            assert states.isdisjoint((*piece.program.inputs, *piece.program.outputs)), arm
            made = {}
            for program in piece.ahead:
                lowered = Pipeline.build(CUDA_PASSES).run(program.copy(), ctx=ctx)
                plan_from_graph(lowered)
                made |= {name: lowered.buffer(name).shape for name in lowered.outputs}
                behind_a_state += any(states.intersection(node.buffer_names()) for node in program.nodes.values())
            computed = [name for name in piece.program.inputs if name not in alone.program.inputs]
            assert {name: made[name] for name in computed} == {name: piece.program.buffer(name).shape for name in computed}, arm
            fed += len(computed)
    assert fed and behind_a_state


def test_an_arm_that_leaves_a_failed_kernel_says_so():
    """A tune lists a fork's arms before it measures them. A kernel that fails while one arm is measured takes every
    other arm that leaves it off the ballot, and the tune says that of the arm."""
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.search.autotune import kernel_set
    from tests.compiler.ir.test_carried_state import _graph as recurrence

    ctx = Context.from_target((12, 0))
    _, alone, arms, _ = kernel_set(Pipeline.build(LOOP_PASSES).run(recurrence(steps=8), ctx=ctx), ctx).forks[0]
    gone = {"REDUCE@s_0": "g8k1"}
    assert gone not in arms
    with pytest.raises(ValueError, match="failed to bench"):
        kernel_set(alone.program.copy(), ctx, take=gone)


@pytest.fixture
def tuned(monkeypatch, tmp_path):
    """``_tune_kernel_sets`` on a program of several kernel sets, with no card: a launch is a row in the DB, at the time
    ``us`` gives its kernel, and a line in ``launched``."""
    from emmy.commands import run
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline.search import autotune
    from emmy.compiler.pipeline.search.autotune import kernel_set
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.inventory import record_measured_routing
    from emmy.compiler.pipeline.search.pins import unpinned_decisions
    from emmy.compiler.wire import kernel_bindings, kernel_identity, kernel_tile
    from tests.compiler.pipeline.search.helpers import CARDS
    from tests.compiler.realization import helpers as corpus

    case = corpus.load_case(corpus.CASES_DIR / "fused/linear-add-place-cut-sm70.json")
    ctx = Context.from_target(case.compute_cap, gpu_name=CARDS[case.compute_cap], precision={})
    db = SearchDB(tmp_path / "tune.db")
    state = SimpleNamespace(ctx=ctx, db=db, launched=[], us={}, program=case.program)

    def identities(found) -> list:
        return sorted(kernel_identity(op) for op, _ in found.kernels)

    def record(op, rows: int, us: float) -> None:
        db.record_kernel(kernel_row(kernel_tile(op)))
        for i in range(rows):
            knobs = {"WORK": f"t{32 << i}"}
            db.record_perf(ctx, kernel_identity(op), bindings=kernel_bindings(kernel_tile(op)), knobs=knobs, status="ok", us=us + i)

    def store(found, us: float) -> None:
        for op, _ in found.kernels:
            record(op, 1, us)
        record_measured_routing(db, found.decisions, set(identities(found)))

    async def session(args, _backend, _compiled, *, source, **_kwargs):
        (op,) = (node.op for node in source.nodes.values() if isinstance(node.op, TileOp))  # a kernel alone
        state.launched.append((kernel_identity(op), args.tune))
        record(op, args.tune, state.us.get(kernel_identity(op), 50.0))
        return SimpleNamespace(rows=[], isolated=None)

    monkeypatch.setattr(autotune, "ARMS", 1)  # the arms of a round are no part of these tests
    monkeypatch.setattr(run, "_bench_session", session)
    monkeypatch.setattr(run, "_record_bench_evidence", lambda *_args, **_kwargs: None)
    state.identities, state.store = identities, store
    state.taken = lambda: kernel_set(case.program(), ctx, db)

    def tune(rows: int = 8) -> None:
        backend = SimpleNamespace(compile=lambda graph: graph)
        asyncio.run(run._tune_kernel_sets(backend, argparse.Namespace(tune=rows), case.program, ctx, db, state.taken()))

    state.tune = tune
    with pinned_knobs(case.regime), unpinned_decisions():
        state.model = kernel_set(case.program(), ctx, None)  # nothing measured: what the priors take
        _, alone, arms, _ = state.model.forks[0]
        state.other = kernel_set(alone.program.copy(), ctx, None, take=arms[1])
        yield state


def test_a_tune_times_the_kernel_set_the_priors_would_take_before_the_stored_one(tuned):
    """A stored kernel set of one schedule a kernel holds every compile, and the set the priors take instead loses only
    because nobody timed it: the tune times that one first, in a quarter of the rows, and the compile takes the faster."""
    tuned.store(tuned.other, 900.0)
    assert tuned.identities(tuned.taken()) == tuned.identities(tuned.other) != tuned.identities(tuned.model)
    tuned.us = dict.fromkeys(tuned.identities(tuned.model), 5.0)
    tuned.tune(8)
    model = set(tuned.identities(tuned.model)) - set(tuned.identities(tuned.other))
    first = tuned.launched[: len(model)]
    assert {kernel for kernel, _ in first} == model
    assert sum(rows for _, rows in first) <= max(len(model), 8 * len(tuned.other.kernels) // 4)
    assert tuned.identities(tuned.taken()) == tuned.identities(tuned.model)


def test_a_tune_whose_compile_takes_the_priors_kernel_set_times_it_once(tuned):
    tuned.tune(8)
    assert [rows for _, rows in tuned.launched[: len(tuned.model.kernels)]] == [8] * len(tuned.model.kernels)


@pytest.mark.parametrize("why", ["far larger", "failed before", "a whole layer"])
def test_a_tune_launches_no_kernel_set_that_could_hold_the_card(monkeypatch, caplog, tuned, why):
    """One kernel far over the largest of the compiled set, or one that only ever failed, keeps its whole set off the
    card, an untaken arm's too; for a compile of very many kernels the priors' set is not asked for. Each says so."""
    from emmy.compiler.pipeline.search import autotune
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.wire import kernel_bindings, kernel_identity, kernel_tile

    tuned.store(tuned.other, 900.0)
    stored = set(tuned.identities(tuned.other))
    mine = next(op for op, _ in tuned.model.kernels if kernel_identity(op) not in stored)
    if why == "far larger":
        monkeypatch.setattr(autotune, "statements", lambda op: 1e12 if kernel_identity(op) == kernel_identity(mine) else 1e6)
    elif why == "failed before":
        tuned.db.record_kernel(kernel_row(kernel_tile(mine)))
        bindings = kernel_bindings(kernel_tile(mine))
        tuned.db.record_perf(tuned.ctx, kernel_identity(mine), bindings=bindings, knobs={}, status="bench_fail", us=1e7)
    else:
        monkeypatch.setattr(autotune, "MODEL_KERNELS", 0)
        monkeypatch.setattr(autotune, "ARMS", 0)
    tuned.tune(8)
    assert kernel_identity(mine) not in {kernel for kernel, _ in tuned.launched}
    assert {"far larger": "over 100 times", "failed before": "failed before", "a whole layer": "not tried"}[why] in caplog.text
