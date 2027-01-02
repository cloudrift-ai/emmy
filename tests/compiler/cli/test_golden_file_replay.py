"""Explicit working-golden replay for ``compile`` / ``run``: a row is selected by name, the file is the compile's golden
evidence, the kernel-set decisions that mint a row's kernel are its route, and what a run records is what the next
compile picks."""

import asyncio
import functools
import json
import logging
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from emmy.commands.compile import CommandError, GoldenSelection, PinnedRow
from emmy.compiler.backend.base import BenchmarkResult
from emmy.compiler.backend.cuda import compare as compare_mod
from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F16
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.ir.frontend.ir import MatmulOp, ReshapeOp, RmsNormOp
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.knob import schedule_row_key
from emmy.compiler.pipeline.search.golden import (
    GoldenFile,
    Kernel,
    Latency,
    Measurements,
    Row,
    evidence_scope,
    record_greedy_pick,
    sole_evidence,
)
from emmy.compiler.pipeline.search.inventory import KernelInventory
from emmy.compiler.pipeline.search.pins import pinned_knobs
from emmy.compiler.pipeline.search.space import precision_pins
from emmy.compiler.wire import kernel_tile
from tests.compiler.helpers import inventory_document, rootmost_cuts


def _seam_key(tile, what: str) -> str:
    """The ``PLACE`` key of one seam of ``tile``, a kernel that holds an RMS norm, named by what it stores: the
    normalized value, which alone reads the norm's weight (``normalized``), or the norm's statistic, a reduction
    (``statistic``). The scale of a row between them is computed once ahead of the sweep that reads it, and is no
    seam."""
    from emmy.compiler.ir.stmt import Accum  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams  # noqa: PLC0415

    def stores(target) -> str:
        if isinstance(target.body.definitions[target.result], Accum):
            return "statistic"
        return "normalized" if "wn" in target.buffers else "scale"

    [seam] = [seam for seam in cuttable_seams(tile) if seam.target is not None and stores(seam.target) == what]
    return seam.spelling


@functools.cache
def _cut(what: str = "normalized") -> dict[str, str]:
    """The cut of one seam of the norm-into-matmul kernel (see ``_seam_key``), as a pin: by default the normalized
    value the matmul reads, which leaves the norm as one piece and the matmul as the other."""
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415

    with pinned_knobs({"FAST_MATH": False}):
        lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(_norm_matmul_graph(), ctx=Context.from_target((8, 9)), db=None)
    [node] = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    return {_seam_key(node.op.with_io(lifted, node), what): "cut"}


def _statistic_cut(pieces) -> dict[str, str]:
    """The cut of the norm's statistic as a pin on the one of ``pieces`` that still holds it as a seam."""
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams  # noqa: PLC0415

    [piece] = [piece for piece in pieces if cuttable_seams(piece)]
    return {f"PLACE@{piece.name}/{_seam_key(piece, 'statistic').partition('@')[2]}": "cut"}


@functools.cache
def _split(cap=(8, 9)) -> dict[str, str]:
    """The residual matmul's cross-CTA split, pinned on the piece ``_cut()`` leaves on graph node ``y``: the route a
    recorded golden replays is the test's input, not the prior's pick."""
    from unittest import mock  # noqa: PLC0415

    from emmy.compiler.pipeline.search.policy import greedy as policy  # noqa: PLC0415

    with evidence_scope([]), pinned_knobs({"FAST_MATH": False, **_cut()}), mock.patch.object(policy, "_load_placement_prior", lambda: None):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(_norm_matmul_graph(), ctx=Context.from_target(cap), db=None)
    return {f"REDUCE@{cut.nodes['y'].op.name}": "g2k"}


def _relu_graph() -> Graph:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (16,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (16,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    return graph


def _working_loop(path, *, state="inventory", pins=None) -> GoldenFile:
    """A working golden of one relu kernel with no Torch twin, its one row ``working.relu`` traced only
    (``inventory``), scheduled (``proposal``) or scheduled and measured (``verified``)."""
    document = inventory_document(_relu_graph(), (8, 9))
    [row], [kernel] = document.rows, document.kernels
    row = replace(row, name="working.relu", pins=dict(pins) if pins is not None else row.pins)
    if state in {"proposal", "verified"}:
        row = replace(row, knobs={"WORK": "w1x1"})
    if state == "verified":
        row = replace(row, measurements=Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="torch"))
    document = replace(document, kernels=[replace(kernel, origins=())], rows=[row])
    document.dump(path, overwrite=True)
    return document


def _norm_matmul_graph() -> Graph:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (Dim(1), Dim(2), Dim(16)), dtype=F16), node_id="x")
    graph.add_node(InputOp(), [], Tensor("wn", (Dim(16),), dtype=F16), node_id="wn")
    graph.add_node(InputOp(), [], Tensor("w", (Dim(16), Dim(16)), dtype=F16), node_id="w")
    graph.add_node(RmsNormOp(), ["x", "wn"], Tensor("xn", (Dim(1), Dim(2), Dim(16)), dtype=F16), node_id="xn")
    graph.add_node(MatmulOp(), ["xn", "w"], Tensor("y", (Dim(1), Dim(2), Dim(16)), dtype=F16), node_id="y")
    graph.inputs, graph.outputs = ["x", "wn", "w"], ["y"]
    return graph


def _cuda_nodes(graph):
    return [graph.nodes[nid] for nid in graph.topological_order() if isinstance(graph.nodes[nid].op, CudaOp)]


@pytest.mark.parametrize("selection", ["--kernel", "--realization"])
def test_cold_golden_selection_reaches_bench_in_its_regime(tmp_path, monkeypatch, selection):
    import argparse

    import torch

    from emmy.commands import run
    from emmy.compiler.pipeline.search.space import cold_cache

    path = tmp_path / "working.json"
    document = _working_loop(path)
    parser = argparse.ArgumentParser()
    run.register_run_command(parser.add_subparsers())
    name = document.kernels[0].name if selection == "--kernel" else "working.relu"
    args = parser.parse_args(["run", "--golden", str(path), selection, name, "--bench", "--cold-cache"])
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run, "_handle_run_ir", lambda *args: seen.append(cold_cache()))
    run.handle_run(args)
    assert seen == [True]


def _picked(graph) -> list[tuple[str, dict]]:
    """Each CUDA kernel of a compiled graph in launch order: its tile's exact identity and its schedule row."""
    return [
        (kernel_tile(node.op).identity_key(with_io=True), dict(schedule_row_key(dict(node.op.knobs or {})))) for node in _cuda_nodes(graph)
    ]


def _compile_pinned(document: GoldenFile, pins: dict, cap=(8, 9), gpu_name=None):
    """The document's one target compiled under hand pins with no golden evidence and no placement prior — a
    kernel-set fork the pins leave open keeps the kernel whole, so the decisions are the pins' alone — and the
    decisions the compile took."""
    from unittest import mock  # noqa: PLC0415

    from emmy.compiler.pipeline.search.policy import greedy as policy  # noqa: PLC0415

    taken: list = []
    watcher = KernelInventory(on_routing=lambda parent, arm, pieces, _ids: taken.append((parent, arm, pieces)))
    ctx = Context.from_target(cap, gpu_name=gpu_name)
    [target] = document.targets()
    with evidence_scope([]), pinned_knobs(pins), mock.patch.object(policy, "_load_placement_prior", lambda: None):
        picked = Pipeline.build(CUDA_PASSES).with_strategies(watcher).run(target.program({}), ctx=ctx, db=None)
    return picked, taken


def _working_placement_route(path, cap=(8, 9), gpu_name=None) -> GoldenFile:
    """A working golden whose one target, a norm into a matmul, was cut once and its residual matmul split: the seed row
    ``working.route``, each decision as a routing row, and a measured row per piece — what ``run --record-greedy`` writes."""
    document = inventory_document(_norm_matmul_graph(), cap, gpu_name=gpu_name)
    [row] = document.rows
    document = replace(document, rows=[replace(row, name="working.route", pins={"FAST_MATH": False})])
    document.dump(path, overwrite=True)
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **_cut(), **_split(cap)}, cap, gpu_name)
    assert taken and taken[0][1] == _cut()
    record_greedy_pick(
        path,
        "working.route",
        decisions=taken,
        kernels=[(node.op, 1.0, 2.0, None) for node in _cuda_nodes(picked)],
        reference_backend="torch",
    )
    return GoldenFile.load(path)


def _cut_piece(document: GoldenFile):
    """The kernel the cut on the file's target carved: the child of its route that no decision cuts or splits again."""
    [target] = document.targets()
    route = next(route for route in document.routing if route.parent == target.ref)
    parents = {route.parent for route in document.routing}
    [kernel] = [kernel for kernel in document.kernels if kernel.ref in route.children and kernel.ref not in parents]
    return kernel


def _routed_cut(document: GoldenFile) -> dict[str, str]:
    """``_cut()`` as a recorded route replays it: a pin on the document's target, by its name."""
    [target] = document.targets()
    return {f"PLACE@{target.name}/{key.partition('@')[2]}": value for key, value in _cut().items()}


def _piece_name(document: GoldenFile) -> str:
    """The name of a row on a piece the decision on the file's target minted."""
    [target] = document.targets()
    route = next(route for route in document.routing if route.parent == target.ref)
    return next(row.name for row in document.rows if row.kernel in route.children)


@pytest.mark.parametrize("child_first", [False, True])
@pytest.mark.parametrize("traced", [None, 0])
def test_restamp_preserves_nested_routes_in_either_file_order(tmp_path, child_first, traced):
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    document = _working_placement_route(tmp_path / "nested.json")
    parent, child = document.routing
    assert child.parent in parent.children
    if child_first:
        document.routing.reverse()
    fresh, report = restamp(document, traced=traced)
    assert not report.changed, report.lines()
    assert fresh == document, "route order cannot change the kernels, decisions, or measured rows"


@pytest.mark.parametrize("changed", [False, True])
def test_restamp_matches_reordered_children_before_rekeying(tmp_path, changed):
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    document = _working_placement_route(tmp_path / "reordered.json")
    parent, nested = document.routing
    document.routing[0] = replace(parent, children=parent.children[::-1])
    altered = next(ref for ref in parent.children if ref != nested.parent)
    if changed:
        [other] = inventory_document(_relu_graph(), (8, 9)).kernels
        document.kernels[:] = [replace(k, loop_ir=other.loop_ir, formed=other.formed) if k.ref == altered else k for k in document.kernels]
    fresh, report = restamp(document)
    assert fresh.routing == document.routing, "the nested decision must follow its exact child despite reordering"
    assert not report.dropped_kernels and not report.dropped_routes and not report.dropped_rows
    for old, new in zip(document.rows, fresh.rows, strict=True):
        if changed and old.kernel == altered:
            assert old.measured and new == replace(old, measurements=None, latency=None)
        else:
            assert new == old, "an unchanged kernel keeps its measured row"
    if changed:
        assert len(report.rekeyed) == 1
        assert report.demoted == [row.name for row in document.rows if row.kernel == altered]
    else:
        assert not report.changed and fresh == document


@pytest.mark.parametrize("parent_stands", [True, False])
def test_restamp_keeps_a_decision_that_leaves_another_number_of_pieces(tmp_path, parent_stands):
    """A change to what a cut builds can leave more or fewer pieces of a kernel that is the one it was. Under one exact
    identity a cut's name is of one value, so the decision stands: a piece that is as it was keeps its rows and the
    decisions on it, a new one comes in with no row, and one that goes takes its own rows and the whole times that
    timed it along. Of a parent that is another kernel the name alone proves nothing, and the decision is dropped."""
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    document = _working_placement_route(tmp_path / "counts.json")
    (route, nested), [target] = document.routing, document.targets()
    [built] = [ref for ref in route.children if ref != nested.parent]
    # The file as an older cut left it: two pieces of one kernel where today's cut builds ``built``.
    [other] = inventory_document(_relu_graph(), (8, 9)).kernels
    old = document.add_kernel(replace(other, traced=None, origins=()))
    document.kernels[:] = [kernel for kernel in document.kernels if kernel.ref != built]
    document.routing[0] = replace(route, children=(old.ref, nested.parent, old.ref))
    if not parent_stands:
        [stale] = (kernel for kernel in document.kernels if kernel.ref == target.ref)
        wire = json.loads(json.dumps(stale.loop_ir).replace("add(", "maximum("))
        document.kernels[:] = [replace(kernel, loop_ir=wire) if kernel is stale else kernel for kernel in document.kernels]
        assert document.kernel(target.ref).exact_identity != target.exact_identity
    below = [row for row in document.rows if row.kernel in (nested.parent, *nested.children)]
    timed = next(row for row in document.rows if row.kernel == built)
    document.rows[:] = [
        *(row for row in document.rows if row.kernel != built),
        replace(timed, name="old piece", kernel=old.ref),
        Row(name="timed the old piece", kernel=nested.parent, latency={"card": Latency(emmy_us=3.0, kernels=(nested.parent, old.ref))}),
        Row(name="timed what stands", kernel=nested.parent, latency={"card": Latency(emmy_us=2.0, kernels=nested.children)}),
    ]

    fresh, report = restamp(document)

    assert all(row.kernel != old.ref for row in fresh.rows)
    if not parent_stands:
        assert not fresh.routing and len(report.dropped_routes) == 2
        return
    assert not report.dropped_routes and fresh.routing[1] == nested
    [new] = [ref for ref in fresh.routing[0].children if ref != nested.parent]
    assert fresh.routing[0].arm == route.arm and len(fresh.routing[0].children) == 2
    assert fresh.kernel(new).exact_identity != old.exact_identity and all(row.kernel != new for row in fresh.rows)
    assert below and [row for row in fresh.rows if row in below] == below, "a piece that stands keeps its rows"
    latencies = {row.name: row.latency for row in fresh.rows}
    assert latencies["timed the old piece"] is None
    assert latencies["timed what stands"] == {"card": Latency(emmy_us=2.0, kernels=nested.children)}
    assert not restamp(fresh)[1].changed, "the restamp is at rest"


@pytest.mark.parametrize("rekeyed", [False, True])
def test_restamp_clears_a_latency_exactly_when_a_kernel_it_names_changes(tmp_path, rekeyed):
    """A whole-target latency names the kernel set it timed. It survives a restamp while every kernel it names keeps
    its identity and is cleared when one of them is re-keyed, whichever row carries it; a sibling target's latency,
    naming its own kernel, stays either way. A latency written before the field, naming no kernel, is filled once
    with the whole recorded set of its row's target."""
    from emmy.compiler.pipeline.search.golden.restamp import restamp

    document = _working_placement_route(tmp_path / "timed.json")
    [target] = document.targets()
    piece = next(route for route in document.routing if route.parent == target.ref).children[0]
    sibling = inventory_document(_relu_graph(), (8, 9))
    document.programs.extend(sibling.programs)
    other = document.add_kernel(replace(sibling.targets()[0], traced=1))
    seed = next(row for row in document.rows if row.kernel == target.ref)
    document.rows[document.rows.index(seed)] = replace(seed, latency={"card": Latency(emmy_us=3.0, kernels=(target.ref, piece))})
    document.rows.append(Row(name="sibling", kernel=other.ref, latency={"card": Latency(emmy_us=1.0, kernels=(other.ref,))}))
    document.rows.append(Row(name="unfilled", kernel=piece, latency={"card": Latency(emmy_us=2.0)}))
    if rekeyed:
        document.kernels[:] = [replace(k, loop_ir=other.loop_ir, formed=other.formed) if k.ref == piece else k for k in document.kernels]

    fresh, report = restamp(document)

    timed = {row.name: row.latency for row in fresh.rows}
    assert timed["sibling"] == {"card": Latency(emmy_us=1.0, kernels=(other.ref,))}
    assert report.filled_latencies == ["unfilled"] and report.changed
    if rekeyed:
        assert timed[seed.name] is None and timed["unfilled"] is None
        stale = document.kernel(piece).name
        assert report.cleared_latencies == [f"{seed.name}: {stale} was re-keyed", f"unfilled: {stale} was re-keyed"]
    else:
        assert timed[seed.name] == {"card": Latency(emmy_us=3.0, kernels=(target.ref, piece))}
        assert timed["unfilled"] == {"card": Latency(emmy_us=2.0, kernels=document.kernel_set(target.ref))}
        assert not report.cleared_latencies and not report.demoted


def _exit_code(run) -> int:
    """The exit code ``run`` ends with: the code it returns, or the code of the refusal it raises, logged as the
    command's handler logs it."""
    try:
        return int(bool(run()))
    except CommandError as exc:
        logging.getLogger("emmy.commands.run").error("%s", exc)
        return exc.code


def _args(path, **overrides):
    values = {
        "realization": "working.relu",
        "kernel": None,
        "golden": str(path),
        "code": None,
        "input": None,
        "ir": "ptx",
        "dynamic": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("corruption", [None, "missing_route", "stale_arm", "stale_body"])
def test_kernel_selector_reconstructs_only_the_exact_derived_piece(tmp_path, caplog, corruption):
    """A piece the lift cannot form — one carved from a twisted tree — has only its parent's program: the selector
    replays the recorded route to it and slices out the exact live kernel, and refuses a missing or stale route."""
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.ir.tile import TileOp
    from tests.compiler.realization import helpers as corpus

    path = tmp_path / "working.json"
    document = corpus.load_case(corpus.CASES_DIR / "attention/sdpa-gqa-decode-split-kv.json").document
    kernel, _ = [kernel for kernel in document.kernels if not kernel.formed]  # the partial; the finalize is the other
    assert any(row.kernel == kernel.ref for row in document.rows)
    if corruption == "missing_route":
        document.routing.clear()
    elif corruption == "stale_arm":
        document.routing[0] = replace(document.routing[0], arm={"PLACE@missing": "cut"})
    elif corruption == "stale_body":
        [other] = inventory_document(_relu_graph(), tuple(document.compute_cap)).kernels
        document.kernels[:] = [replace(k, loop_ir=other.loop_ir) if k.ref == kernel.ref else k for k in document.kernels]
    document.dump(path, overwrite=True)
    args = _args(path, realization=None, kernel=document.kernel(kernel.ref).name)  # a stale body is named by what it now holds
    if corruption:
        assert _exit_code(lambda: resolve_golden_arg(args)) == 2
        assert "no recorded route" in caplog.text if corruption == "missing_route" else "stale recorded route" in caplog.text
        return

    selection = resolve_golden_arg(args)
    graph = selection.graph
    [node] = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
    assert node.op.with_io(graph, node).identity_key(with_io=True) == kernel.exact_identity
    assert len(graph.outputs) == len(kernel.op().outputs)  # buffer names follow the seam spelling, not the identity
    assert selection.scope == [document]


def test_a_cut_piece_reads_its_programs_constants():
    """A piece of a cut is stored as a body of its own, whose weights and tables are plain inputs. The program a bench
    starts from binds each to what the target it was cut from reads there, so an input the program fixes is never drawn
    at random: a schedule that decodes the packed bytes itself, without the table, then gives what the table gives."""
    from emmy.compiler.pipeline.search.golden.realize import realized
    from emmy.compiler.pipeline.search.golden.restamp import isolated_program

    case = Path(__file__).parents[1] / "realization/cases/fused/nvfp4-w4a16-sibling-cut-async.json"
    document = GoldenFile.load(case, repository=False)
    assert len(document.rows) == 2 and all(document.path_to(row.kernel) for row in document.rows)
    for row in document.rows:
        piece = document.kernel(row.kernel)
        graph = isolated_program(document, piece, row.bindings)
        assert graph.inputs == ["x"] and len(piece.loop_ir["inputs"]) == 5
        assert row.knobs["STAGE"] == "d2/smem-async" and realized(document, row) is None


@pytest.mark.parametrize(
    "case",
    ["fused/gdn-conv-join-in-place-name", "attention/rmsnorm-qk-sdpa-composed-cut", "matmul/f16-cut-splitk-unit-row"],
)
def test_the_pieces_ahead_compute_every_buffer_a_piece_reads_from_them(case):
    """A bench of one piece runs the pieces ahead of it once and hands over what they store, a chain of cuts and a split's
    partial results among it. What is left to draw is an input of the program itself. The stored piece may name a
    buffer as another parent did, so the names are the ones it reads."""
    from emmy.compiler.pipeline.search.golden.restamp import producing_program

    document = GoldenFile.load(Path(__file__).parents[1] / f"realization/cases/{case}.json", repository=False)
    reading = 0
    for kernel in document.kernels:
        if not (path := document.path_to(kernel.ref)):
            assert producing_program(document, kernel, {}) is None
            continue
        reads, own = set(kernel.program({}).inputs), set(document.kernel(path[0].parent).program({}).inputs)
        ahead = producing_program(document, kernel, {})
        assert reads - own <= (set(ahead.outputs) if ahead is not None else set())
        assert ahead is None or set(ahead.inputs) <= own
        reading += ahead is not None
    assert reading


def test_a_program_of_the_kernels_ahead_holds_no_buffer_that_nobody_takes():
    """A kernel two steps ahead also stores a value for a kernel that is not ahead. The runtime loads no program with a
    buffer that is neither read nor an output, so it goes out."""
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.pipeline.search.slice import producers_graph
    from emmy.compiler.tensor import Tensor

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], outputs=(Tensor("first", (4,)), Tensor("second", (4,))), node_id="first")
    graph.add_node(ElementwiseOp("relu"), ["first"], Tensor("middle", (4,)), node_id="middle")
    graph.add_node(ElementwiseOp("add"), ["middle", "second"], Tensor("elsewhere", (4,)), node_id="elsewhere")
    graph.add_node(ElementwiseOp("relu"), ["middle"], Tensor("benched", (4,)), node_id="benched")
    graph.inputs, graph.outputs = ["x"], ["elsewhere", "benched"]

    ahead = producers_graph(graph, "benched")

    assert list(ahead.nodes) == ["x", "first", "middle"] and ahead.outputs == ["middle", "second"]


def test_isolated_derived_piece_can_take_its_own_cut(tmp_path):
    """Replay's default fuse decision must not close the piece's tuning space."""
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.wire import kernel_wire
    from tests.compiler.realization import helpers as corpus

    document = corpus.load_case(corpus.CASES_DIR / "attention/rmsnorm-qk-sdpa-composed-cut.json").document
    # The norms' piece of the composed cut, which still holds a seam, stored as a kernel formed from no loop op: the
    # selector then replays the route to it. No stored file holds such a piece that takes a cut of its own. Such a
    # kernel holds its derived body, which is the lifted kernel's and not the Loop kernel it was lifted from: the
    # lift reads two loops that walk a buffer's rows on end as one.
    [route] = document.routing
    kernel = document.kernel(route.children[0])
    derived = kernel_wire(replace(kernel.op(), loop=None, source=None))
    document = replace(
        document, kernels=[replace(held, loop_ir=derived, formed=False) if held.ref == kernel.ref else held for held in document.kernels]
    )
    path = tmp_path / "working.json"
    document.dump(path)
    args = _args(path, realization=None, kernel=kernel.name)
    selection = resolve_golden_arg(args)
    taken = []
    watcher = KernelInventory(on_routing=lambda parent, arm, pieces, _ids: taken.append((parent, arm, pieces)))
    pipeline = Pipeline.build(["tile/cut"]).with_strategies(watcher)
    with pinned_knobs(rootmost_cuts(selection.graph)):
        Run(pipeline=pipeline, ctx=Context.from_target(tuple(document.compute_cap))).resolve(
            selection.graph, lambda fork: next(fork.leaves())
        )
    assert taken, "the isolated piece must still offer its cut"
    parent, arm, pieces = taken[0]
    assert parent.identity_key(with_io=True) == kernel.exact_identity
    assert "cut" in arm.values() and len(pieces) > 1


def test_isolated_split_piece_keeps_its_partition_receipt(tmp_path):
    """Isolation starts at the piece's birth, but what its parent's split gave it stays: each piece's sliced axis
    remains a partition, so the isolated piece is not offered the same split again."""
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.ir.tile import TileOp
    from tests.compiler.realization import helpers as corpus

    document = corpus.load_case(corpus.CASES_DIR / "attention/sdpa-gqa-decode-split-kv.json").document
    pieces = [kernel for kernel in document.kernels if not kernel.formed]
    assert len(pieces) == 2  # the partial and the finalize
    path = tmp_path / "working.json"
    document.dump(path)
    for kernel in pieces:
        args = _args(path, realization=None, kernel=kernel.name)
        selection = resolve_golden_arg(args)
        graph = selection.graph
        [node] = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
        assert node.op.with_io(graph, node).identity_key(with_io=True) == kernel.exact_identity
        assert any(axis.window is not None and axis.window.partition for axis in node.op.axes), kernel.ref


def test_a_row_replays_its_kernel_whole_everywhere(tmp_path):
    """A row leaves out the key of its kernel's split where that site offers one value. Every replay of the row spells
    it, so the kernel stays whole although nothing measured says so, and a value the row names stays the row's."""
    from emmy.commands.compile import golden_row, resolve_golden_arg, selected_decisions
    from emmy.compiler.ir.loop.ir import LoopOp
    from emmy.compiler.pipeline.search.golden.realize import realized
    from emmy.compiler.pipeline.search.pins import held_whole
    from tests.compiler.realization import helpers as corpus

    document = corpus.load_case(corpus.CASES_DIR / "attention/sdpa-volta-causal-mask-sm70.json").document
    row = replace(document.rows[0], measurements=None, latency=None)
    document = replace(document, rows=[row])
    split = "REDUCE@map.1/twist"
    assert split not in row.knobs
    assert realized(document, row) is None

    path = tmp_path / "working.json"
    document.dump(path)
    args = _args(path, realization=row.name, kernel=document.kernel(row.kernel).name)
    assert selected_decisions(args, resolve_golden_arg(args)) == {"PLACE": "fuse", "LAYOUT": "folded", split: "", **row.knobs}
    assert golden_row(document, row).route == {"PLACE": "fuse", split: ""}
    kernel = document.kernel(row.kernel)
    assert held_whole(document, replace(row, knobs={**row.knobs, split: "coop"}), kernel.op()) == {"PLACE": "fuse"}
    [derived] = [node.op for node in kernel.program({}).nodes.values() if isinstance(node.op, LoopOp)]
    assert held_whole(document, row, derived) == {"PLACE": "fuse"}, "a kernel stored as its derived body"


def test_a_target_with_neither_schedule_nor_time_runs_as_the_evidence_cuts_it():
    """A target nobody timed has a row with an empty schedule, as one whose whole time a restamp cleared is left. It names
    the target: held whole, it would be benched as one kernel where the file's evidence cuts it."""
    from emmy.commands.compile import golden_row

    document = _branching_route_document()
    [target] = document.targets()
    assert any(route.parent == target.ref for route in document.routing)
    empty = Row(name="target", kernel=target.ref, knobs={})
    assert golden_row(document, empty).route == {}
    assert golden_row(document, replace(empty, measurements=Measurements(emmy_us=1.0))).route["PLACE"] == "fuse"


def test_a_kernel_replayed_alone_reads_a_weight_as_it_is_stored():
    """A weight the program transposes can be read folded, as the stored kernel reads it, or from its source layout by
    another kernel. No row names a layout, so a replay of the kernel alone has to: nothing measured is asked for one."""
    from emmy import config
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.ir.frontend.ir import TransposeOp
    from emmy.compiler.pipeline.search.golden.realize import realized

    weight = ConstantOp(name="w", load_ops=(TransposeOp((-2, -1)),), source_path="w", source_shape=(16, 16))
    graph = _norm_matmul_graph()
    graph.nodes["w"].op = weight
    graph.inputs.remove("w")
    document = inventory_document(graph, (8, 9))
    [target], [row] = document.targets(), document.rows
    program = document.executable(target, {})
    with evidence_scope([]), pinned_knobs({"FAST_MATH": False, "PLACE": "fuse", "REDUCE": "", "LAYOUT": "folded"}):
        picked = Pipeline.build(CUDA_PASSES).run(program, ctx=Context.from_target((8, 9)), db=None)
    [(identity, knobs)] = _picked(picked)
    assert identity == target.exact_identity
    row = replace(row, pins={"FAST_MATH": False}, knobs=knobs)
    with config.strict_evidence_override(True):
        assert realized(replace(document, rows=[row]), row) is None


def test_a_compile_and_a_serve_still_split_a_kernel_a_row_holds_whole(tmp_path):
    """A kernel is held whole in the replay of a row of it alone. A compile and a serve from the same file publish its
    regime and no decision, and split the kernel where the split is what was measured."""
    from emmy import config
    from emmy.commands.compile import resolve_golden_arg, selected_decisions
    from emmy.commands.serve import _golden_regime_env
    from emmy.compiler.pipeline.search.golden.realize import realized
    from tests.compiler.realization import helpers as corpus

    path, split, cap = tmp_path / "working.json", {"REDUCE@map.1/twist": "g8k"}, (7, 0)
    document = corpus.load_case(corpus.CASES_DIR / "attention/sdpa-volta-causal-mask-sm70.json").document
    whole = replace(document.rows[0], name="whole", measurements=None, latency=None)
    seed = replace(whole, name="seed", knobs=None)
    replace(document, rows=[whole, seed]).dump(path)
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **split}, cap)
    kernels = [(node.op, 1.0, 2.0, None) for node in _cuda_nodes(picked)]
    record_greedy_pick(path, "seed", decisions=taken, kernels=kernels, reference_backend="torch")

    document = GoldenFile.load(path)
    assert [route.arm for route in document.routing] == [split]
    [target] = document.targets()
    args = _args(path, realization="whole")
    decisions = selected_decisions(args, resolve_golden_arg(args))
    assert decisions == {} and _golden_regime_env(str(path)).keys() == {f"EMMY_{name}" for name in precision_pins({})}
    with sole_evidence([document]), pinned_knobs({"FAST_MATH": False, **decisions}), config.strict_evidence_override(True):
        compiled = Pipeline.build(CUDA_PASSES).run(target.program(whole.bindings), ctx=Context.from_target(cap), db=None)
    assert _picked(compiled) == _picked(picked) and len(_picked(compiled)) == 2
    [row] = document.rows_of("whole")
    assert realized(document, row) is None


@pytest.mark.parametrize("selection", ["valid", "wrong_kernel", "substring", "bindings", "regime"])
def test_kernel_row_selector_requires_one_exact_owned_row(tmp_path, monkeypatch, selection):
    from emmy.commands.compile import resolve_golden_arg, selected_decisions, selected_regime

    for key in precision_pins({}):
        monkeypatch.delenv(f"EMMY_{key}", raising=False)
    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    path = tmp_path / "working.json"
    document = _working_placement_route(path)
    kernel = _cut_piece(document)
    row = next(row for row in document.rows if row.kernel == kernel.ref and row.measured)
    name = row.name
    if selection == "wrong_kernel":
        name = "working.route"
    elif selection == "substring":
        name = row.name[:-1]
    elif selection in {"bindings", "regime"}:
        document.rows.append(replace(row, **({"bindings": {"n": 2}} if selection == "bindings" else {"pins": {"FAST_MATH": True}})))
        document.dump(path, overwrite=True)
    args = _args(path, realization=name, kernel=kernel.name)
    if selection != "valid":
        assert _exit_code(lambda: resolve_golden_arg(args)) == 2
        return

    selection = resolve_golden_arg(args)
    assert selection.rows == [row] and selection.pinned == []
    assert selected_regime(selection) == row.pins | precision_pins(row.pins)
    assert selected_decisions(args, selection) == {"PLACE": "fuse", "LAYOUT": "folded", **row.knobs}
    with pinned_knobs(selected_regime(selection) | selected_decisions(args, selection)):
        compiled = Pipeline.build(CUDA_PASSES).run(selection.graph, ctx=Context.from_target((8, 9)), db=None)
    assert _picked(compiled) == [(kernel.exact_identity, dict(schedule_row_key(row.knobs)))]


@pytest.mark.parametrize("kind", ["regime", "schedule"])
def test_kernel_row_selector_disambiguates_only_with_explicit_pins(tmp_path, monkeypatch, kind):
    from emmy.commands.compile import resolve_golden_arg, selected_decisions

    path = tmp_path / "working.json"
    document = _working_loop(path, state="proposal", pins={"FAST_MATH": False})
    [row] = document.rows
    other = replace(row, **({"pins": {"FAST_MATH": True}} if kind == "regime" else {"knobs": {"WORK": "w2x1"}}))
    document.rows.append(other)
    document.dump(path, overwrite=True)
    with pinned_knobs({"FAST_MATH": True} if kind == "regime" else {"WORK": "w2x1"}):
        args = _args(path, kernel=document.kernel(row.kernel).name)
        selection = resolve_golden_arg(args)
        assert selection.rows == [other]
        assert selected_decisions(args, selection) == {"PLACE": "fuse", "LAYOUT": "folded", **other.knobs}
    # Boolean and integer storage spellings must compare through the knob codec.
    selection = replace(selection, rows=[replace(other, knobs={"FAST_EXP": False, "UNROLL": 0})])
    with pinned_knobs({"FAST_EXP": "off", "UNROLL": "0"}):
        assert selected_decisions(args, selection)["FAST_EXP"] is False


@pytest.mark.parametrize("flags", [["--record"], ["--record-greedy"]])
def test_isolated_record_requires_named_row_and_excludes_target_latency(tmp_path, flags):
    import argparse

    from emmy.commands import run

    parser = argparse.ArgumentParser()
    run.register_run_command(parser.add_subparsers())
    args = parser.parse_args(["run", "--golden", str(tmp_path / "unused.json"), "--kernel", "k", "--bench", *flags])
    with pytest.raises(SystemExit) as exc:
        run.handle_run(args)
    assert exc.value.code == 2


def test_isolated_row_pins_remain_live_through_the_run_boundary(tmp_path, monkeypatch):
    import argparse

    import torch

    from emmy import config
    from emmy.commands import run

    path = tmp_path / "working.json"
    document = _working_loop(path, state="proposal", pins={"FAST_MATH": False})
    parser = argparse.ArgumentParser()
    run.register_run_command(parser.add_subparsers())
    args = parser.parse_args(
        ["run", "--golden", str(path), "--kernel", document.kernels[0].name, "--realization", "working.relu", "--bench"]
    )
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run, "_handle_run_ir", lambda *_args: seen.append((config.knob_raw("WORK"), precision_pins())))
    run.handle_run(args)
    assert seen == [("w1x1", precision_pins({"FAST_MATH": False}))]


def test_compile_working_file_uses_exact_loop_target(run_cli, tmp_path):
    path = tmp_path / "working.json"
    _working_loop(path)
    rc, stdout, stderr = run_cli("compile", "--golden", str(path), "--realization", "working.relu", "--target", "sm_89", "--ir", "loop")
    assert rc == 0, stderr
    assert "relu" in stdout


def test_working_file_requires_name_and_reports_its_own_available_rows(run_cli, tmp_path):
    path = tmp_path / "working.json"
    _working_loop(path)
    rc, stdout, stderr = run_cli("compile", "--golden", str(path), "--target", "sm_89")
    assert rc == 2 and "requires --realization NAME" in stdout + stderr
    rc, stdout, stderr = run_cli("compile", "--golden", str(path), "--realization", "missing", "--target", "sm_89")
    assert rc == 2 and "working.relu" in stdout + stderr


def test_working_file_golden_conflicts_with_direct_input(run_cli, tmp_path):
    path = tmp_path / "working.json"
    _working_loop(path)
    rc, stdout, stderr = run_cli("compile", "--golden", str(path), "--realization", "working.relu", "--code", "torch.randn(4)")
    assert rc == 2
    assert "mutually exclusive" in stdout + stderr


def test_a_realization_substring_resolves_to_the_exact_name_on_args(tmp_path):
    """``--realization`` accepts an unambiguous substring, and everything after resolution — the record path above
    all — must see the exact name it selected."""
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working.json"
    _working_loop(path)
    args = _args(path)
    args.realization = "relu"
    resolve_golden_arg(args)
    assert args.realization == "working.relu"


def test_a_specialized_row_uses_its_own_kernels_reference(tmp_path):
    """A row template with sizes specializes the program: the kernel at that size is a kernel of its own, and the
    symbolic row's reference runs at any size while the specialized one's does not."""
    import torch

    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.backend import torch_ref

    tokens = Dim("num_tokens")
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (tokens, 4)), node_id="x")
    graph.add_node(ReshapeOp(shape=(1, "num_tokens", 4)), ["x"], Tensor("y", (1, tokens, 4)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    templates = [
        {"name": "m1", "bindings": {"num_tokens": 1}, "pins": {"FAST_MATH": False}},
        {"name": "dynamic", "bindings": {}, "pins": {"FAST_MATH": False}},
    ]
    document = inventory_document(graph, (8, 9), realizations=templates)
    assert len(document.kernels) == 2 and {row.name.rsplit(".", 1)[1] for row in document.rows} == {"m1", "dynamic"}
    path = tmp_path / "working-dynamic.json"
    document.dump(path)

    args = _args(path, realization="dynamic")
    selection = resolve_golden_arg(args)
    static = document.kernel(next(row.kernel for row in document.rows if row.name.endswith(".m1")))
    assert static.bindings == {"num_tokens": 1}
    x = torch.arange(24).reshape(6, 4)
    first_fn, first_inputs = torch_ref.build_callable(document.reference_program(static), {"x": x})
    with pytest.raises(RuntimeError, match="shape"):
        first_fn(*first_inputs)
    fn, inputs = torch_ref.build_callable(selection.reference, {"x": x})
    assert fn(*inputs).shape == (1, 6, 4)


def test_a_name_recorded_on_two_kernels_is_ambiguous(tmp_path, caplog):
    """A repeated row name must not silently choose between distinct kernels."""
    from emmy.commands.compile import resolve_golden_arg

    document = inventory_document(_relu_graph(), (8, 9))
    other = inventory_document(_norm_matmul_graph(), (8, 9))
    [relu], [norm] = document.rows, other.rows
    both = replace(
        document,
        programs=[*document.programs, *other.programs],
        kernels=[*document.kernels, *(replace(k, traced=1, ref=k.ref + len(document.kernels)) for k in other.kernels)],
        rows=[replace(relu, name="working.relu"), replace(norm, name="working.relu", kernel=norm.kernel + len(document.kernels))],
    )
    path = tmp_path / "working.json"
    both.dump(path)
    assert _exit_code(lambda: resolve_golden_arg(_args(path))) == 2
    assert "resolves to 2 different kernels" in caplog.text


def test_named_proposal_is_pinned_and_a_file_walk_leaves_it_unbenched(tmp_path):
    """Naming a realization asks for that row: it benches as a pinned row whatever its measurement state. A whole-file
    walk benches a target's measured rows only."""
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working.json"
    _working_loop(path, state="proposal")
    explicit = _args(path)
    explicit_selection = resolve_golden_arg(explicit)
    assert [sample.knobs for sample in explicit_selection.pinned] == [{"WORK": "w1x1"}]
    walk_selection = resolve_golden_arg(_args(path), explicit=False)
    assert walk_selection.pinned == []


@pytest.mark.parametrize(
    "knobs,measured,timed,automatic",
    [
        ({}, False, True, False),
        (None, False, True, False),
        ({"WORK": "w1x1"}, False, True, True),
        ({}, True, True, True),
        ({}, False, False, True),
        (None, False, False, True),
    ],
    ids=["canonical-latency", "working-latency", "scheduled-latency", "measured-defaults", "proposal-defaults", "untuned"],
)
def test_target_latency_without_a_schedule_adds_no_automatic_comparison(tmp_path, knobs, measured, timed, automatic):
    from emmy.commands.compile import resolve_golden_arg, selected_regime

    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    seed = replace(
        document.rows[0],
        knobs=knobs,
        measurements=Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="torch") if measured else None,
        latency={"test-card": Latency(emmy_us=3.0, tcompile_us=4.0, kernels=document.kernel_set(document.rows[0].kernel))}
        if timed
        else None,
    )
    document.rows[0] = seed
    document.dump(path, overwrite=True)
    args = _args(path, realization=seed.name)

    selection = resolve_golden_arg(args)

    assert bool(selection.pinned) == automatic
    assert selection.rows == [seed]
    assert selection.scope == [document]
    assert selection.reference is not None
    assert selected_regime(selection) == precision_pins({"FAST_MATH": False})
    if automatic:
        assert selection.pinned[0].knobs == (knobs or {})


@pytest.mark.parametrize("whole", [False, True])
def test_latency_only_selection_pins_the_kernel_set_it_timed(tmp_path, monkeypatch, whole):
    """A whole-target latency with no schedule and no measurement benches as no pinned row; under ``--pin-route`` it
    pins the decisions that mint the kernel set its latency names — nothing for a timing of the target alone, the
    recorded cut and the split below it for a timing of the whole recorded set — whichever row carries it."""
    from emmy.commands.compile import resolve_golden_arg, selected_decisions

    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    [target] = document.targets()
    kernels = document.kernel_set(target.ref) if whole else (target.ref,)
    row = next(row for row in document.rows if row.kernel == target.ref)
    seed = replace(row, knobs={}, measurements=None, latency={"test-card": Latency(emmy_us=3.0, kernels=kernels)})
    document.rows[document.rows.index(row)] = seed
    document.dump(path, overwrite=True)
    args = _args(path, realization=seed.name, pin_route=True)

    selection = resolve_golden_arg(args)

    assert selection.pinned == []
    selected = selected_decisions(args, selection)
    split = {key: value for key, value in selected.items() if key.startswith("REDUCE@")}
    assert selected == ({**_routed_cut(document), **split} if whole else {})
    assert list(split.values()) == (["g2k"] if whole else [])


def test_a_kernel_two_routes_mint_takes_the_route_of_the_set_its_latency_timed(tmp_path, monkeypatch):
    """The file stores one kernel per identity, so a re-record that reaches a stored kernel by another route leaves it
    the child of two decisions. Under ``--pin-route`` a whole-target latency pins the decisions of the kernel set it
    names: a decision with a child outside that set is another route, even where it comes first in the file."""
    from emmy.commands.compile import resolve_golden_arg, selected_decisions

    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    [target] = document.targets()
    kernels = document.kernel_set(target.ref)
    row = next(row for row in document.rows if row.kernel == target.ref)
    seed = replace(row, knobs={}, measurements=None, latency={"test-card": Latency(emmy_us=3.0, kernels=kernels)})
    document.rows[document.rows.index(row)] = seed
    document.dump(path, overwrite=True)
    args = _args(path, realization=seed.name, pin_route=True)
    selection = resolve_golden_arg(args)
    own = selected_decisions(args, selection)
    [loaded] = selection.scope
    [split] = [route for route in loaded.routing if route.parent != target.ref]
    other = replace(split, arm={next(iter(split.arm)): "g4k"}, children=(split.children[0], "k_another_route"))
    selection = replace(selection, scope=[replace(loaded, routing=[other, *loaded.routing])])

    assert selected_decisions(args, selection) == own
    assert list(value for key, value in own.items() if key.startswith("REDUCE@")) == ["g2k"]


@pytest.mark.parametrize("timed", [False, True])
def test_a_program_pins_the_kernel_sets_its_rows_timed(tmp_path, monkeypatch, timed):
    """``--program N --pin-route`` compiles the traced program under the cuts its file records: the decisions that mint
    the kernel set each of its targets' rows timed. A program none of whose rows times a cut has nothing to pin, which
    is refused rather than compiled from the evidence."""
    from emmy.commands.compile import CommandError, resolve_golden_arg, selected_decisions

    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    [target] = document.targets()
    row = next(row for row in document.rows if row.kernel == target.ref)
    latency = {"test-card": Latency(emmy_us=3.0, kernels=document.kernel_set(target.ref))} if timed else None
    document.rows[document.rows.index(row)] = replace(row, knobs={}, measurements=None, latency=latency)
    document.dump(path, overwrite=True)
    args = _args(path, realization=None, program=target.traced, pin_route=True)
    selection = resolve_golden_arg(args)

    if not timed:
        with pytest.raises(CommandError, match="no row of the program times a kernel set"):
            selected_decisions(args, selection)
        return
    selected = selected_decisions(args, selection)
    split = {key: value for key, value in selected.items() if key.startswith("REDUCE@")}
    assert selected == {**_routed_cut(document), **split}
    assert list(split.values()) == ["g2k"]


def test_pin_route_without_a_golden_selection_is_empty():
    from emmy.commands.compile import resolve_golden_arg, selected_decisions

    args = _args(None, golden=None, realization=None, code="torch.randn(4)", pin_route=True)
    selection = resolve_golden_arg(args)
    assert selection is None
    assert selected_decisions(args, selection) == {}


def test_a_recorded_kernel_set_is_the_evidence_a_compile_cuts_by(tmp_path, monkeypatch):
    """The kernel set a file records is the one a compile of its target takes: the routing row priced from its pieces'
    rows outranks the fused arm, which nothing measured, so the cut is taken with no pin anywhere."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    [target] = document.targets()
    with evidence_scope([document]), pinned_knobs({"FAST_MATH": False}):
        picked = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((8, 9)), db=None)
    nodes = [node.id for node in _cuda_nodes(picked)]
    assert len(nodes) >= 2 and sum("__place_" in node for node in nodes) == 1, nodes


def test_a_file_walk_does_not_pin_a_pieces_schedule_across_its_target(tmp_path):
    """A seedless route is named by a piece's row. Its schedule belongs to that piece only; the target replays
    from the file's measured evidence, in the selected row's regime even when the file also has another regime."""
    from emmy.commands.compile import resolve_golden_arg, selected_regime

    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    pieces = [row for row in document.rows if row.measured]
    document = replace(document, rows=[*pieces, replace(pieces[0], name="fast", pins={"FAST_MATH": True})])
    document.dump(path, overwrite=True)
    args = _args(path, realization=_piece_name(document))

    selection = resolve_golden_arg(args, explicit=False)

    assert selection.pinned == []
    assert selected_regime(selection) == precision_pins({"FAST_MATH": False})
    assert selection.scope == [document]
    assert selection.reference is not None


@pytest.mark.parametrize("explicit", [False, True], ids=["ordinary", "explicit"])
def test_recorded_route_cuts_the_selected_compile_target(run_cli, tmp_path, monkeypatch, explicit):
    """``--pin-route`` compiles a named piece's row under the decisions that mint its kernel: the route is pinned for
    the compile (`compile.selected_decisions`), so the pass's own cut arm is taken and the compile splits into the
    placed producer plus its consumers. A hand pin of the same route through ``EMMY_KNOBS`` lands identically."""
    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    monkeypatch.setenv("EMMY_TUNE_DB", str(tmp_path / "tune.db"))
    if explicit:
        [(key, value)] = _routed_cut(document).items()
        monkeypatch.setenv("EMMY_KNOBS", f"{key}={value}")

    rc, stdout, stderr = run_cli(
        "compile", "--golden", str(path), "--realization", _piece_name(document), "--pin-route", "--target", "sm_89", "--ir", "tile"
    )

    # Kernel names are identity digests, so assert the kernel set's shape: three kernels, one of them the producer
    # of the cut's workspace.
    assert rc == 0, stderr
    headers = [line for line in stdout.splitlines() if line.startswith("=== ")]
    assert len(headers) == 3, stdout
    assert len(set(re.findall(r"y__place_\w+(?=\[)", stdout))) == 1, stdout


@pytest.mark.parametrize("umbrella", [False, True])
@pytest.mark.parametrize("override", [None, "FAST_EXP", "F16_MMA_F32_ACC", "FP8_MMA", "FAST_DIV"])
def test_recorded_regime_is_published_whole_and_a_hand_pin_against_it_is_refused(umbrella, override, caplog):
    """The recorded regime is published with every effective precision decision, whatever the ambient defaults; a hand
    pin that contradicts it is refused, because under the pinned regime none of the selected rows is evidence."""
    from emmy.commands.compile import selected_regime

    pins = {"FAST_MATH": umbrella, "UNROLL": 0}
    expected = precision_pins({"FAST_MATH": umbrella})
    if override:
        pins[override] = expected[override] = not umbrella
    row = Row(name="recorded", kernel=0, pins=dict(pins))
    selection = GoldenSelection(document=GoldenFile(compute_cap=(8, 9), rows=[row]))
    published = selected_regime(selection)
    assert published == {**expected, "UNROLL": 0}
    with pinned_knobs(published):
        assert Context.from_target((8, 9)).precision_pins() == expected
    assert row.pins == pins, "publication must not rewrite the stored row's exact matching pins"
    with pinned_knobs({"FAST_MATH": not umbrella}), pytest.raises(CommandError) as refused:
        selected_regime(selection)
    assert refused.value.code == 2 and f"FAST_MATH={umbrella}" in str(refused.value) and f"FAST_MATH={not umbrella}" in str(refused.value)


def test_a_traced_program_or_kernel_takes_the_regime_of_its_own_rows(caplog):
    """A file recording both lanes publishes none as a whole; a ``--program N`` or ``--kernel REF`` selection reads the
    regime of its own rows, and a selection whose rows span both lanes says which lane the replay takes."""
    from emmy.commands.compile import selected_regime
    from emmy.compiler.pipeline.search.space import FAST_MATH, precision_pin

    standard, fast = (Kernel(loop_ir={}, formed=True, traced=index) for index in range(2))
    rows = [Row(name="std", kernel=0, pins={"FAST_MATH": False}), Row(name="fast", kernel=1, pins={"FAST_MATH": True})]
    document = GoldenFile(compute_cap=(8, 9), programs=[{}, {}], kernels=[standard, fast], rows=rows)

    assert selected_regime(GoldenSelection(document=document, program=0)) == precision_pins({"FAST_MATH": False})
    assert selected_regime(GoldenSelection(document=document, program=1)) == precision_pins({"FAST_MATH": True})
    assert selected_regime(GoldenSelection(document=document, kernel=0)) == precision_pins({"FAST_MATH": False})
    assert selected_regime(GoldenSelection(document=document, kernel=1)) == precision_pins({"FAST_MATH": True})
    assert "more than one input regime" not in caplog.text
    assert selected_regime(GoldenSelection(document=document)) == {}
    assert f"takes the live one (FAST_MATH={precision_pin(FAST_MATH)})" in caplog.text


def test_equivalent_recorded_defaults_share_a_regime_but_empty_or_mixed_scopes_do_not():
    from emmy.commands.compile import selected_regime

    row = Row(name="recorded", kernel=0)
    document = GoldenFile(compute_cap=(8, 9), rows=[row, replace(row, pins={"FAST_MATH": False, "FP8_MMA": False})])
    selection = GoldenSelection(document=document)
    assert selected_regime(selection) == precision_pins({"FAST_MATH": False})
    document.rows.append(replace(row, pins={"FAST_MATH": False, "FAST_EXP": True}))
    for scope in (
        selection,
        GoldenSelection(document=document, rows=[]),
        GoldenSelection(document=GoldenFile(compute_cap=(8, 9))),
        None,
    ):
        with pinned_knobs({"FAST_MATH": True, "FAST_EXP": False}):
            before = Context.from_target((8, 9))
            assert selected_regime(scope) == {}
            with pinned_knobs(selected_regime(scope)):
                assert Context.from_target((8, 9)).structural_key() == before.structural_key()


def test_recorded_sample_pins_are_complete_but_ab_pins_remain_partial(tmp_path):
    from emmy.commands.compile import golden_row
    from emmy.commands.run import _ab_samples

    document = _working_loop(tmp_path / "standard.json", pins={"FAST_MATH": False}, state="verified")
    [row] = document.rows
    sample = golden_row(document, row)
    [ab] = _ab_samples(["FAST_MATH=false,WORK=t32"])
    with pinned_knobs({"FAST_MATH": True, "FAST_EXP": True}):
        with pinned_knobs(sample.replay_knobs()):
            assert Context.from_target((8, 9)).precision_pins() == precision_pins({"FAST_MATH": False})
        with pinned_knobs(ab.replay_knobs()):
            ctx = Context.from_target((8, 9))
            assert ctx.precision_pins()["FAST_MATH"] is False and ctx.precision_pins()["FAST_EXP"] is True
    assert sample.pins == row.pins == {"FAST_MATH": False}


def test_a_pieces_row_carries_the_decisions_that_mint_it(tmp_path):
    """A row on a piece replays under the decisions that mint its kernel — its route — beside its own schedule;
    a row on a kernel that ran whole pins the kernel whole."""
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working-route.json"
    document = _working_placement_route(path)
    args = _args(path, realization=_piece_name(document))
    selection = resolve_golden_arg(args)
    (sample,) = selection.pinned
    assert sample.route == _routed_cut(document) and sample.pins == {"FAST_MATH": False}
    assert sample.replay_knobs() == {**precision_pins({"FAST_MATH": False}), **_routed_cut(document), **sample.knobs}

    whole = tmp_path / "working.json"
    _working_loop(whole, state="verified")
    args = _args(whole)
    selection = resolve_golden_arg(args)
    (sample,) = selection.pinned
    assert sample.route == {"PLACE": "fuse"}
    assert sample.replay_knobs() == {**precision_pins({"FAST_MATH": True}), "PLACE": "fuse", "WORK": "w1x1"}


def test_selected_file_scopes_the_evidence_and_a_split_regime_publishes_nothing(monkeypatch, tmp_path):
    """The selected file is the compile's whole golden scope; the input regime (the precision pins) reaches the
    environment only when every selected row agrees on it."""
    from emmy.commands.compile import resolve_golden_arg, selected_regime
    from emmy.compiler.pipeline.search.golden import repository

    path = tmp_path / "working.json"
    document = _working_loop(path, pins={"FAST_MATH": False})
    [row] = document.rows
    document = replace(document, rows=[row, replace(row, pins={"FAST_MATH": True})])
    document.dump(path, overwrite=True)
    args = _args(path)

    selection = resolve_golden_arg(args)

    assert [sample.record.pins for sample in selection.pinned] == [{"FAST_MATH": False}, {"FAST_MATH": True}]
    assert selected_regime(selection) == {}
    selection = replace(selection, rows=selection.rows[:1])
    assert selected_regime(selection) == precision_pins({"FAST_MATH": False})
    assert [len(scope.rows) for scope in selection.scope] == [2]

    # Without --golden PATH the live card's repository goldens are searched, and a match scopes the compile to its file.
    monkeypatch.setattr(repository, "live_gpu_key", lambda: None)
    monkeypatch.setattr(repository, "repository_documents", lambda *_: [document])
    canonical = _args(path, golden=None)
    canonical_selection = resolve_golden_arg(canonical)
    assert [sample.name for sample in canonical_selection.pinned] == ["working.relu", "working.relu"]
    assert canonical_selection.scope == [document]


def test_named_run_records_only_the_selected_precision_regime(monkeypatch, tmp_path):
    """A row recorded in one regime leaves the other regime's rows of the same kernel untouched."""
    import torch

    from emmy.commands import compile as compile_module
    from emmy.commands import run as run_module
    from emmy.compiler.pipeline.search.pins import measured_regime_pins

    path = tmp_path / "working.json"
    document = _working_loop(path, pins={"FAST_MATH": False})
    [kernel] = document.kernels
    picked, _taken = _compile_pinned(document, {"FAST_MATH": False})
    [node] = _cuda_nodes(picked)
    fast = Row(
        name=f"working.relu.{kernel.name}",
        kernel=kernel.ref,
        pins={"FAST_MATH": True},
        knobs=dict(schedule_row_key(dict(node.op.knobs or {}))),
        measurements=Measurements(emmy_us=9.0, reference_us=10.0, reference_backend="same-input-greedy"),
    )
    with GoldenFile.edit(path) as editing:
        editing.rows.append(fast)
    monkeypatch.delenv("EMMY_FAST_MATH", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(compile_module, "validate_trace_adapter_args", lambda _args: None)

    def record(args, _backend, _dump, selection, *_):
        assert [sample.record.pins for sample in selection.pinned] == [{"FAST_MATH": False}]
        assert measured_regime_pins()["FAST_MATH"] is False
        record_greedy_pick(path, args.realization, decisions=[], kernels=[(node.op, 1.0, 2.0, None)], reference_backend="same-input-greedy")

    monkeypatch.setattr(run_module, "_handle_run_ir", record)
    run_module._handle_run_once(_args(path, ir=None, ab=[], bench=True, bench_backends=None, strict_correctness=False, json=None))

    rows = GoldenFile.load(path).rows
    assert sorted((row.pins["FAST_MATH"], row.measurements.emmy_us) for row in rows if row.measured) == [(False, 1.0), (True, 9.0)]


def test_working_verified_row_is_automatically_pinned(tmp_path):
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working.json"
    _working_loop(path, state="verified")
    args = _args(path)

    selection = resolve_golden_arg(args)

    assert len(selection.pinned) == 1
    assert selection.pinned[0].knobs == {"WORK": "w1x1"}
    assert selection.pinned[0].pins == {"FAST_MATH": True}
    assert selection.pinned[0].replay_knobs() == {**precision_pins({"FAST_MATH": True}), "PLACE": "fuse", "WORK": "w1x1"}


def test_run_replays_embedded_loop_golden_through_structural_stamps(tmp_path):
    from emmy.commands.compile import resolve_golden_arg
    from emmy.commands.run import _passes_after_stage, _replay_stage_and_passes

    path = tmp_path / "working.json"
    _working_loop(path)
    args = _args(path)
    selection = resolve_golden_arg(args)

    stage, passes = _replay_stage_and_passes(selection.graph, embedded_golden=True)
    assert stage == "golden Loop"
    assert passes == CUDA_PASSES

    stage, passes = _replay_stage_and_passes(selection.graph, embedded_golden=False)
    assert stage == "loop"
    assert passes == _passes_after_stage("loop")
    assert passes != CUDA_PASSES


def test_emmy_only_benchmark_returns_same_input_reference():
    """Embedded Loop replay can return its greedy inputs/outputs without a Torch twin. The inputs are the ones the
    run took: the drawn input, and no static scalar, which a backend fills itself."""
    import numpy as np

    from emmy.compiler.backend.cuda.compare import bench_lowered_vs_torch

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4,)), node_id="x")
    graph.add_node(ConstantOp(name="y", value=2.0), [], Tensor("y", (1,)), node_id="y")
    graph.outputs = ["y"]
    outputs = {"y": np.array([2.0], dtype=np.float32)}
    taken = []

    class FakeBackend:
        def run(self, _graph, *, input_data, taps=()):
            taken.append(input_data)
            return SimpleNamespace(outputs=outputs), None

        async def benchmark_async(self, *_args, **_kwargs):
            return BenchmarkResult(time_ms=0.001, captured=True)

    refs = []
    asyncio.run(
        bench_lowered_vs_torch(None, graph, FakeBackend(), seed=0, do_bench=True, warmup=1, iters=1, bench_backends="emmy", ref_out=refs)
    )
    assert len(refs) == 1
    assert refs[0][0] is taken[0] and set(taken[0]) == {"x"}
    assert refs[0][1] is outputs


def test_constant_cast_fragment_has_no_whole_op_reference(monkeypatch):
    """A cast's synthetic boundary cannot be compared with the original constant's value."""
    from emmy.compiler import pipeline
    from emmy.compiler.ir.expression import Var
    from emmy.compiler.ir.tensor.ir import IndexMapOp, IndexSource

    # Keep the cast boundary that a larger unfusable consumer region leaves behind.
    monkeypatch.setattr(pipeline, "LOOP_PASSES", [p for p in pipeline.LOOP_PASSES if p != "loop/fusion"])
    graph = Graph()
    graph.add_node(ConstantOp(name="weight", source_path="weight"), [], Tensor("weight", (256,), "f16"), node_id="weight")
    graph.add_node(
        IndexMapOp(out_shape=(Dim(256),), sources=(IndexSource(0, (Var("out_coord_0"),)),)),
        ["weight"],
        Tensor("out", (256,), "f32"),
        node_id="out",
    )
    graph.outputs = ["out"]
    document = inventory_document(graph, (7, 0))
    assert len(document.kernels) == 2, "the cast boundary stays: two kernels"
    fragment = next(kernel for kernel in document.targets() if not kernel.origins)
    assert document.reference_program(fragment) is None


def test_emmy_only_benchmark_does_not_duplicate_inputs_on_torch(monkeypatch):
    """A reference-free Loop target owns one device input allocation, not a redundant Torch copy."""
    import numpy as np

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (8,), "f16"), node_id="x")
    graph.outputs = ["x"]

    class FakeBackend:
        def run(self, _graph, *, input_data, taps=()):
            assert input_data["x"].shape == (8,)
            return SimpleNamespace(outputs={"x": np.ones(8, dtype=np.float16)}, time_ms=0.001), None

        async def benchmark_async(self, *_args, **_kwargs):
            return BenchmarkResult(time_ms=0.001, captured=True)

    monkeypatch.setattr(
        "emmy.compiler.backend.cuda.compare.to_cuda_tensor",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("reference-free replay must not make a Torch copy")),
    )
    asyncio.run(
        compare_mod.bench_lowered_vs_torch(None, graph, FakeBackend(), seed=0, do_bench=True, warmup=1, iters=1, bench_backends="emmy")
    )


def _run_args(path, **overrides):
    return _args(
        path,
        ir=None,
        bench=True,
        ab=None,
        debug=False,
        dump_dir=None,
        bench_backends="emmy",
        warmup=5,
        iters=20,
        seed=0,
        json=None,
        profile=False,
        **overrides,
    )


class _FakeDump:
    @staticmethod
    def resolve(_path):
        return None


def test_embedded_loop_pins_receive_greedy_output_reference(monkeypatch, tmp_path, caplog):
    """Exact Loop targets have no Torch twin, so pinned replay must compare against the greedy Loop execution."""
    import numpy as np

    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working.json"
    _working_loop(path, state="verified")
    args = _run_args(path)
    selection = resolve_golden_arg(args)

    reference = ({"x": object()}, {"y": object()})
    returned = {"reference": reference, "greedy_error": None, "reference_run_us": None, "accuracy_error": None}
    seen = {}

    class FakePipeline:
        def with_strategies(self, _watcher):
            return self

        def run(self, graph, **_kwargs):
            return graph

    class FakeBackend:
        name = "cuda"
        tune_db = None
        bench_compile_timeout_s = 1.0
        bench_run_timeout_s = 1.0

        def __init__(self, **_kwargs):
            pass

        async def benchmark_compare_async(self, _graph, **kwargs):
            seen["want_ref"] = kwargs["want_ref"]
            return {
                "results": {},
                "result": None,
                "captured": False,
                "torch_available": False,
                "accuracy_error": returned["accuracy_error"],
                "run_io": returned["reference"],
                "greedy_error": returned["greedy_error"],
                "reference_run_us": returned["reference_run_us"],
            }

        async def aclose_async_worker(self):
            pass

    async def fake_isolated(*_args, **_kwargs):
        return None

    scopes = []

    async def fake_pinned(_backend, _source, _pins, **kwargs):
        from emmy.compiler.pipeline.search.golden import repository

        scopes.append(repository.SCOPE)  # the pinned rows compile under the file's own scope
        seen["ref"] = kwargs["ref"]
        if kwargs["strict_correctness"]:
            seen["strict_reference"] = kwargs["strict_reference"]
        return []

    monkeypatch.setattr(Pipeline, "build", lambda _passes: FakePipeline())
    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fake_isolated)
    monkeypatch.setattr(run_module, "_bench_golden_variants", fake_pinned)
    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)

    run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)

    assert seen == {"want_ref": True, "ref": reference}
    assert scopes == [selection.scope]

    args.strict_correctness = True
    returned["accuracy_error"] = "strict eager correctness unavailable: frontend IR is not runnable"
    returned["reference"] = ({"x": np.array([1.0])}, {"y": np.array([1.0])})
    seen.clear()
    assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)) == 1
    assert seen == {"want_ref": True, "ref": returned["reference"], "strict_reference": "same-input-greedy"}
    assert "strict: no PyTorch reference: values not checked" in caplog.text

    args.strict_correctness = False
    returned["accuracy_error"] = None
    returned["reference"] = reference

    async def fail_if_isolated(*_args, **_kwargs):
        raise AssertionError("a failed greedy timing must not be re-benched or made eligible")

    seen.clear()
    returned["greedy_error"] = "HungKernelError: repeated timing crossed the watchdog"
    returned["reference_run_us"] = 4_000_000.0
    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fail_if_isolated)
    assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)) == 1
    assert seen == {"want_ref": True, "ref": reference}
    assert "untimed greedy is ineligible; pinned rows still bench" in caplog.text

    seen.clear()
    returned["greedy_error"] = None
    returned["reference_run_us"] = None
    returned["reference"] = None
    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fake_isolated)
    assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)) == 1
    assert seen == {"want_ref": True}
    assert "requires same-input greedy outputs" in caplog.text


def test_a_walk_recording_the_greedy_pick_still_times_it_isolated(monkeypatch, tmp_path):
    """``--record-greedy`` records the greedy pick from its per-kernel ISOLATED re-bench, and asks the worker for the
    greedy's own outputs — the only reference a target with no Torch twin has — on a walk over a fresh trace
    inventory too, which holds no measured row to pin."""
    import numpy as np

    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working.json"
    _working_loop(path)
    args = _run_args(path, record_greedy=True)
    selection = replace(resolve_golden_arg(args), pinned=[])  # a walk pins a target's measured rows; a trace inventory has none
    seen = {}
    returned = {"accuracy_error": None}

    class FakePipeline:
        def with_strategies(self, _taken):
            return self

        def run(self, graph, **_kwargs):
            return graph

    class FakeBackend:
        name = "cuda"
        tune_db = None
        bench_compile_timeout_s = 1.0
        bench_run_timeout_s = 1.0

        def __init__(self, **_kwargs):
            pass

        async def benchmark_compare_async(self, _graph, **kwargs):
            seen["want_ref"] = kwargs["want_ref"]
            return {
                "results": {},
                "result": None,
                "captured": False,
                "torch_available": False,
                "accuracy_error": returned["accuracy_error"],
                "run_io": ({"x": np.array([1.0])}, {"y": np.array([1.0])}),
                "greedy_error": None,
                "reference_run_us": None,
            }

        async def aclose_async_worker(self):
            pass

    async def fake_isolated(*_args, **_kwargs):
        seen["isolated"] = True
        return None

    monkeypatch.setattr(Pipeline, "build", lambda _passes: FakePipeline())
    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fake_isolated)
    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run_module, "_record_greedy_pick", lambda *_args, **_kwargs: seen.__setitem__("recorded", True))
    monkeypatch.setattr(run_module, "_record_bench_evidence", lambda *_args, **_kwargs: None)

    run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)

    assert seen["want_ref"] is True, "the greedy outputs are the only reference a twinless target has"
    assert seen.get("isolated") is True, "the recorded row's per-kernel timings come from the isolated re-bench"
    assert seen.get("recorded") is True

    # And a row whose ANSWER --strict rejected is not recorded: on sm_70 a wrong answer can run faster than the
    # right neighbour, and a recorded row outranks every later compile.
    seen.pop("recorded")
    args.strict_correctness = True
    returned["accuracy_error"] = "strict eager correctness failed: output 'y' exceeds rtol=0.001"
    assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)) == 1
    assert "recorded" not in seen

    # A strict file walk also needs the reference when only the cut pieces have measured rows.
    # It has no whole-target pin and is not recording anything.
    args.record_greedy = False
    args.no_record_evidence = True
    returned["accuracy_error"] = None
    seen.clear()
    assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)) == 1
    assert seen == {"want_ref": True}


@pytest.mark.parametrize("card,cap", [("NVIDIA GeForce RTX 4090", (8, 9)), ("NVIDIA A100-SXM4-40GB", (8, 0))])
def test_recorded_greedy_pick_is_picked_again_under_strict_evidence(tmp_path, card, cap, monkeypatch):
    """The kernel set a compile picked, recorded as the DB holds it — a routing row per kernel-set decision it took
    and a measured row per kernel — is evidence enough: those rows alone yield the same kernels with the same rows
    under strict evidence, with no prior and no tune DB."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    from emmy import config

    path = tmp_path / "working-route.json"
    document = inventory_document(_norm_matmul_graph(), cap, gpu_name=card)
    [row] = document.rows
    document = replace(document, rows=[replace(row, name="working.route", pins={"FAST_MATH": False})])
    document.dump(path)
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **_cut()}, cap, card)
    rows = _picked(picked)
    # The routing row's cut first; the pieces may take further kernel-set decisions of their own (a cross-CTA split
    # of the residual), each recorded as a routing row of its own kernel.
    assert len(rows) >= 2 and taken[0][1] == _cut()

    written = record_greedy_pick(
        path,
        "working.route",
        decisions=taken,
        kernels=[(node.op, 1.0, 2.0, None) for node in _cuda_nodes(picked)],
        reference_backend="same-input-greedy",
    )

    reloaded = GoldenFile.load(path)
    added = [r for r in reloaded.rows if r.name in written]
    assert len(added) == len(rows) and len(reloaded.routing) == len(taken)
    assert all(r.measured and r.pins == {"FAST_MATH": False} for r in added)
    [target] = reloaded.targets()
    with sole_evidence([reloaded]), pinned_knobs({"FAST_MATH": False}), config.strict_evidence_override(True):
        again = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target(cap, gpu_name=card), db=None)
    assert _picked(again) == rows


def test_recorded_composed_pick_is_picked_again_under_strict_evidence(tmp_path, monkeypatch):
    """A pinned compile consumes every scoped PLACE pin that resolves on one kernel as ONE composed decision, and
    ``--record-greedy`` records it as one routing row naming every seam. Those rows are evidence enough for the same
    composed cut under strict evidence — the cut pass offers the composed arm the row spells beside its single
    seams on the deploy that reads it."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    from emmy import config

    path = tmp_path / "working-route.json"
    document = inventory_document(_norm_matmul_graph(), (8, 9))
    [row] = document.rows
    document = replace(document, rows=[replace(row, name="working.route", pins={"FAST_MATH": False})])
    document.dump(path)
    both = {**_cut(), **_cut("statistic")}
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **both})
    rows = _picked(picked)
    assert len(rows) >= 3 and taken[0][1] == both, "one composed decision minting at least two pieces"

    record_greedy_pick(
        path,
        "working.route",
        decisions=taken,
        kernels=[(node.op, 1.0, 2.0, None) for node in _cuda_nodes(picked)],
        reference_backend="same-input-greedy",
    )
    reloaded = GoldenFile.load(path)
    [target] = reloaded.targets()
    with sole_evidence([reloaded]), pinned_knobs({"FAST_MATH": False}), config.strict_evidence_override(True):
        again = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((8, 9)), db=None)
    assert _picked(again) == rows


def test_record_replays_a_cut_pinned_on_a_cut_piece(tmp_path, monkeypatch):
    """A cut leaves its fresh pieces eligible for their own recorded cut decisions: the norm's piece, which the cut
    of the normalized value mints, still holds the statistic as a seam."""
    from emmy import config  # noqa: PLC0415
    from emmy.commands.compile import golden_row, selected_decisions
    from emmy.commands.run import _applied_place_pins, _placement_knob_dicts
    from emmy.compiler.pipeline.search.pins import unreproducible_pin_flag

    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    path = tmp_path / "working-route.json"
    document = inventory_document(_norm_matmul_graph(), (8, 9))
    [row] = document.rows
    document = replace(document, rows=[replace(row, name="working.route", pins={"FAST_MATH": False})])
    document.dump(path)
    root = _cut()
    _, [(_, _, pieces)] = _compile_pinned(document, {"FAST_MATH": False, **root})
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **root, **_statistic_cut(pieces)})
    assert len(taken) == 2, "the pin on the piece cuts it again as a decision of its own"

    record_greedy_pick(
        path,
        "working.route",
        decisions=taken,
        kernels=[(node.op, 1.0, 2.0, None) for node in _cuda_nodes(picked)],
        reference_backend="same-input-greedy",
    )
    reloaded = GoldenFile.load(path)
    assert len(reloaded.routing) == 2
    [target] = reloaded.targets()
    with sole_evidence([reloaded]), pinned_knobs({"FAST_MATH": False}), config.strict_evidence_override(True):
        again = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((8, 9)), db=None)
    assert _picked(again) == _picked(picked)
    [scoped] = _statistic_cut(pieces)
    assert reloaded.routing[1].arm == {f"PLACE@{scoped.partition('/')[2]}": "cut"}, (
        "the routing row's parent is the kernel, its arm the seam"
    )
    samples = [golden_row(reloaded, row) for row in reloaded.rows if row.measured]
    route = selected_decisions(SimpleNamespace(pin_route=True), GoldenSelection(pinned=samples))
    with sole_evidence([reloaded]), pinned_knobs({"FAST_MATH": False, **route}), config.strict_evidence_override(True):
        pinned = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((8, 9)), db=None)
    assert _picked(pinned) == _picked(picked), "--pin-route must apply the piece's cut to its recorded child"
    assert (
        unreproducible_pin_flag(route, [{}], placement_knobs=_placement_knob_dicts(pinned), applied_place_pins=_applied_place_pins(pinned))
        is None
    )


def _branching_route_document():
    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.golden.restamp import definition

    document = inventory_document(_norm_matmul_graph(), (8, 9))
    root = _cut()
    _, [(_, _, pieces)] = _compile_pinned(document, {"FAST_MATH": False, **root})
    _, taken = _compile_pinned(document, {"FAST_MATH": False, **root, **_statistic_cut(pieces), **_split()})
    for parent, arm, pieces in taken:
        stored = document.add_kernel(definition(parent))
        children = [document.add_kernel(definition(piece)) for piece in pieces]
        document.add_routing(RoutingRow(stored.ref, arm, tuple(child.ref for child in children)))
    assert len(document.routing) == 3
    return document


def test_record_validates_sibling_routes_in_one_replay(monkeypatch):
    from emmy.compiler.pipeline.search.golden import working

    document = _branching_route_document()
    replays = []
    mint = working.mint

    def observed(*args, **kwargs):
        result = mint(*args, **kwargs)
        replays.append(result)
        return result

    monkeypatch.setattr(working, "mint", observed)
    working._refuse_unreplayable(document, document.routing)
    assert len(replays) == 1, "the common root lowers once for both child decisions"
    assert all(any(taken == route and same for taken, same, _ in replays[0]) for route in document.routing)


@pytest.mark.parametrize("branch", [1, 2])
@pytest.mark.parametrize("corruption", ["missing_arm", "child_count"])
def test_record_refuses_each_invalid_sibling_route(branch, corruption):
    from emmy.compiler.pipeline.search.golden import working

    document = _branching_route_document()
    routes = list(document.routing)
    route = routes[branch]
    routes[branch] = (
        replace(route, arm={"PLACE@missing": "cut"})
        if corruption == "missing_arm"
        else replace(route, children=(*route.children, route.children[0]))
    )
    with pytest.raises(ValueError, match="restamp would drop it"):
        working._refuse_unreplayable(document, routes)


def test_record_validates_new_routes_through_each_other_past_a_stale_route():
    """A piece the fresh lowering mints unchanged is also a child of the stale route the file still holds on the same
    parent; the recorded nested decision on it replays under the decision recorded with it, not the stale one."""
    from emmy.compiler.pipeline.search.golden import working

    document = _branching_route_document()
    routes = list(document.routing)
    document.routing.insert(0, replace(routes[0], arm={"PLACE@missing": "cut"}))
    working._refuse_unreplayable(document, routes)


def test_record_replays_conflicting_route_alternatives_separately(monkeypatch):
    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.golden import working
    from emmy.compiler.pipeline.search.golden.restamp import definition

    document = _branching_route_document()
    # Another decision on the root: the cut of the statistic, where the document cut the normalized value.
    _, taken = _compile_pinned(document, {"FAST_MATH": False, **_cut("statistic")})
    parent, arm, pieces = taken[0]
    stored = document.add_kernel(definition(parent))
    children = [document.add_kernel(definition(piece)) for piece in pieces]
    document.add_routing(RoutingRow(stored.ref, arm, tuple(child.ref for child in children)))
    replays = []
    mint = working.mint

    def observed(*args, **kwargs):
        result = mint(*args, **kwargs)
        replays.append(result)
        return result

    monkeypatch.setattr(working, "mint", observed)
    working._refuse_unreplayable(document, document.routing)
    assert len(replays) == 2, "different decisions on the same parent remain independent replays"
    assert all(any(taken == route and same for replay in replays for taken, same, _ in replay) for route in document.routing)


def test_run_records_the_greedy_pick_of_an_embedded_golden(monkeypatch, tmp_path):
    """``run --golden PATH --realization NAME --bench --record-greedy``: the greedy row compiles with the file as its
    golden evidence (here the routing row and its pieces' rows, so the cut is taken), and after the bench the kernel
    set it picked is written back — a routing row per kernel-set decision, a row per kernel with its isolated launch
    timing, the greedy comparison row as every reference — while the per-kernel perf rows every embedded-golden
    bench records by default are recorded too."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler import target as target_mod

    path = tmp_path / "working-route.json"
    before = _working_placement_route(path)
    args = _run_args(path, realization="working.route", record=False, record_greedy=True, pin_route=True, strict_correctness=False)
    selection = resolve_golden_arg(args)

    def launches(graph, ms_per_launch):
        n = len(_cuda_nodes(graph))
        # ``time_ms`` is the per-launch median; the samples' minimum sits below it, so a record that took the
        # minimum would miss the ``[1, 2, ...]`` the assertion below expects.
        per_launch = [
            SimpleNamespace(idx=i, time_ms=ms_per_launch * (i + 1), samples=[ms_per_launch * (i + 1) * f for f in (0.5, 1.0, 1.5)])
            for i in range(n)
        ]
        total = sum(launch.time_ms for launch in per_launch)
        return BenchmarkResult(min_ms=total, time_ms=total, e2e_min_ms=None, captured=True, num_launches=n, per_launch=per_launch)

    class FakeBackend:
        name = "cuda"
        tune_db = None
        bench_compile_timeout_s = 1.0
        bench_run_timeout_s = 1.0

        def __init__(self, **_kwargs):
            pass

        async def benchmark_compare_async(self, graph, **_kwargs):
            return {
                "results": {"Emmy": 1.0},
                "result": launches(graph, 0.002),
                "captured": True,
                "torch_available": False,
                "accuracy_error": None,
                "run_io": ({"x": object()}, {"y": object()}),
                "greedy_error": None,
                "reference_run_us": None,
            }

        async def aclose_async_worker(self):
            pass

    async def fake_isolated(_backend, compiled, *, warmup, iters, ref=None, ref_key=None):
        sample = PinnedRow(name="greedy (isolated)", knobs={})
        return run_module._GoldenBench(sample, compiled, launches(compiled, 0.001), [], "ok")

    async def fake_pinned(_backend, _source, _pins, **_kwargs):
        return []

    recorded = {}
    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fake_isolated)
    monkeypatch.setattr(run_module, "_bench_golden_variants", fake_pinned)
    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run_module, "_record_bench_evidence", lambda _args, benches, iso, **_kw: recorded.update(benches=benches, iso=iso))
    target_mod.set_target((8, 9))
    try:
        run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)
    finally:
        target_mod.set_target(None)

    assert not recorded["benches"] and recorded["iso"].status == "ok", "the knob-less seed is no pinned comparison"
    document = GoldenFile.load(path)
    assert document.routing[0].arm == _cut() and len(document.routing) == 2, "the cut, then the residual's cross-CTA split"
    assert re.fullmatch(r"g\d+[ak]", next(iter(document.routing[1].arm.values())))
    measured = [row for row in document.rows if row.measured]
    assert len(measured) >= 2 and len(document.rows) == len(before.rows)
    # Each kernel's row at its isolated launch timing, the greedy comparison row as its reference.
    assert sorted(row.measurements.emmy_us for row in measured) == [float(i + 1) for i in range(len(measured))]
    assert all(row.measurements.reference_us == 2 * row.measurements.emmy_us for row in measured)
    assert all(row.measurements.reference_backend == "same-input-greedy" for row in measured)


def _timed(graph, ms_per_launch=0.001):
    """A bench of ``graph`` with one per-kernel launch window per CUDA kernel, in launch order."""
    per_launch = [SimpleNamespace(idx=i, time_ms=ms_per_launch * (i + 1), samples=[]) for i in range(len(_cuda_nodes(graph)))]
    total = sum(launch.time_ms for launch in per_launch)
    return BenchmarkResult(min_ms=total, time_ms=total, e2e_min_ms=None, captured=True, num_launches=len(per_launch), per_launch=per_launch)


def test_bench_routing_rows_let_strict_evidence_take_a_nested_cut(monkeypatch, tmp_path):
    """A cut whose piece is cut again: that piece never runs as a kernel, so the pieces' perf rows alone price
    neither decision and a strict compile refuses the route. The decisions the benched compile took, stored as
    routing rows beside those perf rows, price both — and the strict compile takes the same kernel set with no pin."""
    from emmy.compiler.pipeline.search.bench_record import record_bench_perf, record_bench_routing
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.policy.greedy import EvidenceError

    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    document = inventory_document(_norm_matmul_graph(), (8, 9))
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **_cut(), **_split()})
    assert len(taken) == 2 and taken[0][1] == _cut(), "the cut, then the split of one of its pieces"
    ctx = Context.from_target((8, 9))
    db_path = tmp_path / "autotune.db"
    assert record_bench_perf(db_path, ctx, picked, _timed(picked)) == len(_cuda_nodes(picked))
    [target] = document.targets()

    def strict_compile():
        from emmy import config  # noqa: PLC0415

        db = SearchDB(db_path)
        try:
            with evidence_scope([]), pinned_knobs({"FAST_MATH": False}), config.strict_evidence_override(True):
                return Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=ctx, db=db)
        finally:
            db.close()

    with pytest.raises(EvidenceError):
        strict_compile()
    assert record_bench_routing(db_path, picked, taken) == (2, [])
    assert _picked(strict_compile()) == _picked(picked)


def test_bench_routing_skips_a_decision_whose_piece_nothing_measured(tmp_path):
    """A decision is priced from its pieces' rows, so a decision with an unmeasured piece is not stored — nor the
    decision above it, whose piece only the skipped decision could price."""
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.inventory import record_measured_routing

    document = inventory_document(_norm_matmul_graph(), (8, 9))
    picked, taken = _compile_pinned(document, {"FAST_MATH": False, **_cut(), **_split()})
    measured = {identity for identity, _ in _picked(picked)}
    split_piece = taken[1][2][0].identity_key(with_io=True)
    db = SearchDB(tmp_path / "autotune.db")
    try:
        stored, refused = record_measured_routing(db, taken, measured - {split_piece})
        assert stored == 0 and len(refused) == 2 and all("nothing measured" in reason for reason in refused)
        assert list(db.iter_routing()) == []
        assert record_measured_routing(db, list(reversed(taken)), measured) == (2, []), "a nested decision may come first"
        assert record_measured_routing(db, taken + taken, measured) == (2, []), "a retry's repeated report counts once"
        assert len(list(db.iter_routing())) == 2
    finally:
        db.close()


class _TimedBackend:
    """A bench backend whose greedy comparison times every kernel (:func:`_timed`) and returns the run's inputs and
    outputs, with no GPU."""

    name = "cuda"
    tune_db = None
    bench_compile_timeout_s = 1.0
    bench_run_timeout_s = 1.0

    def __init__(self, **_kwargs):
        pass

    def compile(self, graph):
        return graph

    async def benchmark_compare_async(self, graph, **_kwargs):
        return {
            "results": {"Emmy": 1.0},
            "result": _timed(graph, 0.002),
            "captured": True,
            "torch_available": False,
            "accuracy_error": None,
            "run_io": ({"x": object()}, {"y": object()}),
            "greedy_error": None,
            "reference_run_us": None,
        }

    async def aclose_async_worker(self):
        pass


async def _fake_isolated(_backend, compiled, **_kwargs):
    """The greedy pick's isolated re-bench, clean, every kernel timed."""
    from emmy.commands import run as run_module

    sample = PinnedRow(name="greedy (isolated)", knobs={})
    return run_module._GoldenBench(sample, compiled, _timed(compiled), [], "ok")


@pytest.mark.parametrize("failure", [False, True])
def test_isolated_record_fills_only_the_named_proposal_without_target_latency(monkeypatch, tmp_path, failure):
    from emmy.commands import run
    from emmy.commands.compile import resolve_golden_arg, selected_regime
    from emmy.compiler import target

    path = tmp_path / "working.json"
    document = _working_placement_route(path)
    kernel = _cut_piece(document)
    row = next(row for row in document.rows if row.kernel == kernel.ref and row.measured)
    document.rows[:] = [replace(stored, measurements=None) if stored == row else stored for stored in document.rows]
    document.dump(path, overwrite=True)
    before = path.read_bytes()
    args = _run_args(path, kernel=kernel.name, realization=row.name, record=False, record_greedy=True, strict_correctness=False)
    selection = resolve_golden_arg(args)

    class Backend(_TimedBackend):
        async def benchmark_compare_async(self, graph, **kwargs):
            result = await super().benchmark_compare_async(graph, **kwargs)
            result["results"].update({"torch.compile": 3.0, "Eager PyTorch": 4.0})
            return result

    async def isolated(backend, graph, **kwargs):
        assert kwargs["ref"] is not None, "the writer must reuse the comparison inputs"
        result = await _fake_isolated(backend, graph, **kwargs)
        if failure:
            result.flags.append("wrong answer")
        return result

    monkeypatch.setattr(run, "_bench_greedy_isolated", isolated)
    monkeypatch.setattr(run, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    target.set_target((8, 9))
    try:
        with pinned_knobs(selected_regime(selection)):
            if failure:
                assert _exit_code(lambda: run._handle_run_ir(args, Backend, _FakeDump, selection)) == 1
            else:
                run._handle_run_ir(args, Backend, _FakeDump, selection)
    finally:
        target.set_target(None)
    if failure:
        assert path.read_bytes() == before
        return

    after = GoldenFile.load(path)
    assert after.kernels == document.kernels and after.routing == document.routing and after.programs == document.programs
    assert len(after.rows) == len(document.rows)
    [written] = after.rows_of(row.name)
    assert written.pins == row.pins and written.bindings == row.bindings
    assert written.latency == row.latency, "an isolated timing must not replace the whole-target comparison"
    assert written.measurements.emmy_us == 1.0 and written.measurements.reference_us == 2.0
    assert written.measurements.reference_backend == "same-input-greedy"
    assert [r for r in after.rows if r.name != row.name] == [r for r in document.rows if r.name != row.name]


@pytest.mark.parametrize(
    ("distance", "exact_error", "record", "refused"),
    [
        ({"mean_error": 1.04, "max_error": 1.2}, 0.0, True, None),
        ({"mean_error": 1.04, "max_error": 1.2}, 0.3, True, "the same cuts without fast math: strict eager correctness failed"),
        ({"mean_error": 1.04, "max_error": 1.6}, None, True, "too far"),
        ({"codes": 0.004}, None, True, None),
        ({"codes": 0.02}, None, True, "too far"),
        (None, None, True, "strict eager correctness failed: too wrong"),
        ({"mean_error": 1.04, "max_error": 1.2}, None, False, "where the same cuts pass without fast math"),
    ],
)
def test_a_time_beyond_strict_is_recorded_with_a_mark(monkeypatch, tmp_path, caplog, distance, exact_error, record, refused):
    """A pick that fails the strict check keeps its time, marked with how far off it is, where the same cuts pass without
    fast math, or where inner codes alone are off. ``exact_error`` is how far off the exact version is; ``None`` says
    it must not run. Every other failure is refused as ever, with what was measured in the message."""
    import numpy as np

    from emmy.commands import run
    from emmy.commands.compile import resolve_golden_arg, selected_regime
    from emmy.compiler import target

    path = tmp_path / "working.json"
    document = inventory_document(_norm_matmul_graph(), (8, 9))
    [row] = document.rows
    replace(document, rows=[replace(row, name="working.fast", pins={"FAST_MATH": True})]).dump(path, overwrite=True)
    before = path.read_bytes()
    args = _run_args(path, realization="working.fast", record=record, record_greedy=False, strict_correctness=True)
    selection = resolve_golden_arg(args)
    values = np.arange(1.0, 33.0).reshape(1, 2, 16)
    compiled = {}

    class Backend(_TimedBackend):
        def compile(self, graph):
            return Pipeline.build(CUDA_PASSES).run(graph, ctx=Context.from_target((8, 9)), db=None)

        async def benchmark_compare_async(self, graph, **kwargs):
            compiled["picked"] = graph
            return {
                **await super().benchmark_compare_async(graph, **kwargs),
                "results": {"Emmy": 5.0, "torch.compile": 3.0, "Eager PyTorch": 4.0},
                "torch_available": True,
                "accuracy_error": "strict eager correctness failed: too wrong",
                "correctness": {"status": "fail", "error": "too wrong", **({"beyond_strict": distance} if distance else {})},
                "run_io": ({}, {"y": values}, {"y": values}),
            }

        async def bench_pinned_async(self, graph, **_kwargs):
            bench = replace(_timed(graph), e2e_min_ms=1.0)
            if precision_pins() != precision_pins({}):
                return bench, {"y": values}  # the file's own row
            assert exact_error is not None, "nothing to prove"
            compiled["exact"] = graph
            return bench, {"y": values + exact_error}

    monkeypatch.setattr(run, "_bench_greedy_isolated", _fake_isolated)
    monkeypatch.setattr(run, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run, "_record_bench_evidence", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("EMMY_WORKERS", "1")
    target.set_target((8, 9))
    try:
        with pinned_knobs({**selected_regime(selection), **_cut()}):
            code = _exit_code(lambda: run._handle_run_ir(args, Backend, _FakeDump, selection))
    finally:
        target.set_target(None)

    if exact_error is not None:
        assert len(_cuda_nodes(compiled["exact"])) == len(_cuda_nodes(compiled["picked"])) > 1, "the same cut"
    if refused is not None:
        assert code == 1 and path.read_bytes() == before
        assert refused in caplog.text
        return
    assert code == 0
    [latency] = GoldenFile.load(path).rows_of("working.fast")[0].latency.values()
    assert latency.emmy_us == 5.0 and latency.beyond_strict == distance


@pytest.mark.parametrize("captured", [False, True])
def test_strict_isolated_record_requires_captured_comparison_before_write(monkeypatch, tmp_path, captured):
    import numpy as np

    from emmy.commands import run
    from emmy.commands.compile import resolve_golden_arg, selected_decisions, selected_regime
    from emmy.compiler import target

    path = tmp_path / "working.json"
    document = _working_placement_route(path)
    kernel = _cut_piece(document)
    row = next(row for row in document.rows if row.kernel == kernel.ref and row.measured)
    document.rows[:] = [replace(stored, measurements=None) if stored == row else stored for stored in document.rows]
    document.dump(path, overwrite=True)
    before = path.read_bytes()
    args = _run_args(path, kernel=kernel.name, realization=row.name, record=False, record_greedy=True, strict_correctness=True)
    selection = resolve_golden_arg(args)

    class Backend(_TimedBackend):
        async def benchmark_compare_async(self, graph, **kwargs):
            result = await super().benchmark_compare_async(graph, **kwargs)
            result["captured"] = result["result"].captured = captured
            result["run_io"] = ({"x": np.array([1.0])}, {"y": np.array([1.0])})
            return result

    monkeypatch.setattr(run, "_bench_greedy_isolated", _fake_isolated)
    monkeypatch.setattr(run, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run, "_record_bench_evidence", lambda *_args, **_kwargs: None)
    target.set_target((8, 9))
    try:
        with pinned_knobs(selected_regime(selection) | selected_decisions(args, selection)):
            if captured:
                run._handle_run_ir(args, Backend, _FakeDump, selection)
            else:
                assert _exit_code(lambda: run._handle_run_ir(args, Backend, _FakeDump, selection)) == 1
    finally:
        target.set_target(None)
    if not captured:
        assert path.read_bytes() == before
    else:
        [written] = GoldenFile.load(path).rows_of(row.name)
        assert written.measured and written.latency == row.latency
        assert written.measurements.reference_backend == "same-input-greedy"


def _bench_fresh_seed(
    monkeypatch, tmp_path, *, record_greedy: bool, whole_file=False, no_record_evidence=False, failure=None, warmup=5, compared=None
) -> tuple:
    """``run --golden PATH --realization working.route --bench`` on a proposal (a row with no schedule and no
    measurement, such as a trace inventory's seed) of a norm into a matmul, the greedy compile cut and split
    (standing in for whatever the prior picks on a fresh target). A pinned row compiled under strict evidence fails
    as it does with no row to schedule it. ``compared`` replaces fields of the comparison's response, given its bench.
    Returns the golden path, the tune DB path and the names of the rows benched
    as pinned comparisons."""
    from emmy.commands import compile as compile_module
    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler import target as target_mod

    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    db_path = tmp_path / "autotune.db"
    monkeypatch.setenv("EMMY_TUNE_DB", str(db_path))
    path = tmp_path / "working.json"
    document = inventory_document(_norm_matmul_graph(), (8, 9))
    [row] = document.rows
    replace(document, rows=[replace(row, name="working.route", pins={"FAST_MATH": False})]).dump(path, overwrite=True)
    args = _run_args(
        path,
        realization="working.route",
        record=False,
        record_greedy=record_greedy,
        strict_correctness=failure == "accuracy",
        no_record_evidence=no_record_evidence,
    )
    args.warmup = warmup
    selection = resolve_golden_arg(args, explicit=not whole_file)
    monkeypatch.setattr(compile_module, "selected_decisions", lambda _args, _selection: {**_cut(), **_split()})

    class FakeBackend(_TimedBackend):
        async def benchmark_compare_async(self, graph, **kwargs):
            result = await super().benchmark_compare_async(graph, **kwargs)
            result["accuracy_error"] = "eager correctness failed" if failure in {"accuracy", "scaled-accuracy"} else None
            result["run_io"] = result["run_io"] if kwargs["want_ref"] else None
            result["greedy_error"] = "greedy timing failed" if failure == "timing" else None
            return result if compared is None else {**result, **compared(result["result"])}

    async def fake_isolated(_backend, compiled, **kwargs):
        assert record_greedy or run_module._records_evidence(args), "ineligible file walks need no isolated evidence job"
        assert failure is None, "a failed greedy comparison is not evidence"
        assert kwargs["ref"] is not None, "recorded kernels must reuse the comparison's inputs"
        return await _fake_isolated(_backend, compiled, **kwargs)

    benched: list[str] = []

    async def fake_pinned(_backend, _source, samples, **_kwargs):
        benched.extend(sample.name for sample in samples)
        refused = "compile failed: strict evidence: no measured row vouches for any offered candidate"
        return [run_module._GoldenBench(sample, None, None, [refused], "bench_fail") for sample in samples]

    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fake_isolated)
    monkeypatch.setattr(run_module, "_bench_golden_variants", fake_pinned)
    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    target_mod.set_target((8, 9))
    try:
        if failure in {None, "scaled-accuracy"}:
            run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection)
        else:
            assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection))
    finally:
        target_mod.set_target(None)
    return path, db_path, benched


def test_run_bench_records_the_greedy_compiles_routing_rows(monkeypatch, tmp_path):
    """A plain ``run --golden PATH --realization NAME --bench`` — no ``--record-greedy``, no strict evidence — files
    the kernel-set decisions its greedy compile took into the tune DB beside the greedy re-bench's perf rows."""
    from emmy.compiler.pipeline.search.db import SearchDB

    assert _exit_code(
        lambda: _bench_fresh_seed(monkeypatch, tmp_path, record_greedy=False)
    )  # the seed, benched as a pinned row, fails; the greedy re-bench is still evidence
    db = SearchDB(tmp_path / "autotune.db")
    try:
        arms = [route.arm for route in db.iter_routing()]
    finally:
        db.close()
    assert len(arms) == 2 and _cut() in arms, "the cut and the split of its piece"


@pytest.mark.parametrize("mode", ["record", "opt-out", "substandard", "accuracy", "scaled-accuracy", "timing"])
def test_whole_file_bench_records_fresh_route_only_after_a_valid_measurement(monkeypatch, tmp_path, mode):
    """A fresh whole-file bench makes its cut/split deployable; excluded regimes and failed checks publish no evidence."""
    from emmy import config
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.policy.greedy import EvidenceError

    ctx = Context.from_target((8, 9), gpu_name="NVIDIA GeForce RTX 4090", precision={}, cold_cache=False)
    monkeypatch.setattr(Context, "probe", classmethod(lambda cls: ctx))
    path, db_path, benched = _bench_fresh_seed(
        monkeypatch,
        tmp_path,
        record_greedy=False,
        whole_file=True,
        no_record_evidence=mode == "opt-out",
        failure=mode if mode in {"accuracy", "scaled-accuracy", "timing"} else None,
        warmup=1 if mode == "substandard" else 5,
    )
    assert not benched, "a file walk does not treat its unmeasured proposal as a pinned comparison"
    document = GoldenFile.load(path)
    assert not document.routing and not any(row.measured for row in document.rows), "the benchmark writes only the DB"
    [target] = document.targets()
    db = SearchDB(db_path)
    try:
        with evidence_scope([]), pinned_knobs({"FAST_MATH": False}), config.strict_evidence_override(True):
            if mode != "record":
                assert not list(db.iter_routing())
                with pytest.raises(EvidenceError):
                    Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=ctx, db=db)
            else:
                arms = [route.arm for route in db.iter_routing()]
                assert len(arms) == 2 and _cut() in arms
                replay = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=ctx, db=db)
                assert len(_cuda_nodes(replay)) == 3, "the measured norm and the matmul's partial/final kernels"
    finally:
        db.close()


def test_record_greedy_benches_no_seed_row_without_a_schedule(monkeypatch, tmp_path):
    """``--record-greedy`` on a proposal (a row with no schedule and no measurement, such as a trace inventory's seed)
    records the greedy pick. Benched beside it, the proposal would compile the arm its route spells (on a whole-target
    row, the fused kernel) with nothing measured to schedule it; strict evidence refuses that compile, and that refusal
    would stop the record."""
    path, _db_path, benched = _bench_fresh_seed(monkeypatch, tmp_path, record_greedy=True)
    assert benched == [], "the proposal is no pinned comparison"
    document = GoldenFile.load(path)
    assert len(document.routing) == 2 and document.routing[0].arm == _cut()
    assert any(row.measured for row in document.rows)


def test_a_side_that_could_not_be_captured_stores_no_time(monkeypatch, tmp_path, capsys):
    """Torch's time was stored with the host's launch of every operation in it, up to four times its GPU time. A side with
    no graph has no time now: the other sides' are stored without it, and the table says why."""
    from emmy.compiler.backend.cuda.compare import BackendFailure

    lost = BackendFailure("no time, its CUDA graph capture failed (64 forwards): OutOfMemoryError: CUDA out of memory")
    results = {"Eager PyTorch": lost, "torch.compile": 20.0, "Emmy": 10.0}
    path, _, _ = _bench_fresh_seed(
        monkeypatch, tmp_path, record_greedy=True, compared=lambda bench: {"results": results, "torch_available": True}
    )
    (latency,) = (timed for row in GoldenFile.load(path).rows for timed in (row.latency or {}).values())
    assert (latency.emmy_us, latency.tcompile_us, latency.eager_us) == (10.0, 20.0, None)
    assert f"Eager PyTorch: {lost}" in capsys.readouterr().out


def test_kernels_launched_from_the_host_are_not_recorded(monkeypatch, tmp_path):
    from emmy.commands.compile import CommandError

    path = tmp_path / "working.json"
    with pytest.raises(CommandError, match="not recording working.route — per-launch CUDA graph capture failed"):
        _bench_fresh_seed(
            monkeypatch,
            tmp_path,
            record_greedy=True,
            compared=lambda bench: {
                "result": replace(bench, captured=False, capture_error="per-launch CUDA graph capture failed: out of memory")
            },
        )
    assert not any(row.measured for row in GoldenFile.load(path).rows)


def test_a_kernel_bench_records_a_pieces_own_decision_for_its_parent(monkeypatch, tmp_path):
    """``run --golden PATH --kernel PIECE --bench`` under a hand pin that splits the piece stores that decision in the
    tune DB beside the perf rows of the kernels it minted, as a realization's bench does. The decision's parent is the
    piece, under the exact identity the parent target's compile reads, so a strict compile of the parent — whose
    golden stores the cut that mints the piece but no row on the piece — prices the piece through that routing row and
    takes the split."""
    from unittest import mock

    from emmy import config
    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler import target as target_mod
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.policy import greedy as policy
    from emmy.compiler.pipeline.search.policy.greedy import EvidenceError

    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    db_path = tmp_path / "autotune.db"
    monkeypatch.setenv("EMMY_TUNE_DB", str(db_path))
    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    path = tmp_path / "working-route.json"
    document = inventory_document(_norm_matmul_graph(), (8, 9))
    [row] = document.rows
    document = replace(document, rows=[replace(row, name="working.route", pins={"FAST_MATH": False})])
    document.dump(path, overwrite=True)
    nested, taken = _compile_pinned(document, {"FAST_MATH": False, **_cut(), **_split()})
    assert len(taken) == 2 and taken[0][1] == _cut(), "the cut, then the split of one of its pieces"
    split_parent, split_arm, _ = taken[1]
    # The golden records the cut alone, and keeps no row on the piece the split is taken on: nothing prices that piece.
    cut, cut_taken = _compile_pinned(document, {"FAST_MATH": False, **_cut()})
    assert len(cut_taken) == 1
    record_greedy_pick(
        path,
        "working.route",
        decisions=cut_taken,
        kernels=[(node.op, 1.0, 2.0, None) for node in _cuda_nodes(cut)],
        reference_backend="torch",
    )
    document = GoldenFile.load(path)
    identity = document.identities()
    piece_identity = split_parent.identity_key(with_io=True)
    [piece] = [ref for ref in document.routing[0].children if identity[ref] == piece_identity]
    replace(document, rows=[row for row in document.rows if row.kernel != piece]).dump(path, overwrite=True)
    document = GoldenFile.load(path)
    [target] = document.targets()

    def strict_compile():
        db = SearchDB(db_path)
        target_mod.set_target((8, 9))
        try:
            with (
                evidence_scope([document]),
                pinned_knobs({"FAST_MATH": False}),
                config.strict_evidence_override(True),
                mock.patch.object(policy, "_load_placement_prior", lambda: None),
            ):
                return Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.probe(), db=db)
        finally:
            target_mod.set_target(None)
            db.close()

    with pytest.raises(EvidenceError):
        strict_compile()

    args = _run_args(
        path, realization=None, kernel=document.kernel(piece).name, record=False, record_greedy=False, strict_correctness=False
    )
    selection = resolve_golden_arg(args)
    assert selection.pinned == [], "a --kernel run has no row to bench beside the greedy pick"

    async def no_pinned(*_args, **_kwargs):
        raise AssertionError("a --kernel run benches no pinned row")

    monkeypatch.setattr(run_module, "_bench_greedy_isolated", _fake_isolated)
    monkeypatch.setattr(run_module, "_bench_golden_variants", no_pinned)
    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    target_mod.set_target((8, 9))
    try:
        with pinned_knobs({"FAST_MATH": False, **split_arm}), mock.patch.object(policy, "_load_placement_prior", lambda: None):
            run_module._handle_run_ir(args, _TimedBackend, _FakeDump, selection)
    finally:
        target_mod.set_target(None)

    db = SearchDB(db_path)
    try:
        assert any(route.parent == piece_identity and route.arm == split_arm for route in db.iter_routing())
    finally:
        db.close()
    assert [kernel for kernel, _ in _picked(strict_compile())] == [kernel for kernel, _ in _picked(nested)]


def test_run_files_a_hung_greedy_kernel_as_bench_fail_evidence(monkeypatch, tmp_path):
    """A greedy pick that hangs the watchdog is evidence too: the kernel the watchdog NAMED earns a ``bench_fail``
    perf row in the tune DB and no other kernel does, so the next compile's evidence pick disqualifies that arm
    instead of electing the identical route and hanging again."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler import target as target_mod
    from emmy.compiler.backend.cuda.program import BenchWorkerJobError
    from emmy.compiler.pipeline.search.db import SearchDB

    db_path = tmp_path / "autotune.db"
    monkeypatch.setenv("EMMY_TUNE_DB", str(db_path))
    path = tmp_path / "working-route.json"
    _working_placement_route(path)
    args = _run_args(path, realization="working.route", record=False, record_greedy=True, pin_route=True, strict_correctness=False)
    selection = resolve_golden_arg(args)
    seen = {}

    class FakeBackend:
        name = "cuda"
        tune_db = None
        bench_compile_timeout_s = 1.0
        bench_run_timeout_s = 2.0

        def __init__(self, **_kwargs):
            pass

        async def benchmark_compare_async(self, graph, **_kwargs):
            seen["nodes"] = _cuda_nodes(graph)
            culprit = seen["nodes"][-1].op.kernel_name
            hang = f"kernel '{culprit} (iter 0)' did not complete within 60000 ms — variant marked bench_fail"
            raise BenchWorkerJobError(f'bench worker error: HungKernelError("{hang}")')

        async def aclose_async_worker(self):
            pass

    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)
    target_mod.set_target((8, 9))
    try:
        assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection))
    finally:
        target_mod.set_target(None)

    nodes = seen["nodes"]
    assert len(nodes) >= 2, "the route must hold an innocent kernel beside the culprit"
    db = SearchDB(db_path)
    try:
        held = {row.kernel: row for row in db.iter_perf_rows()}
        rows = {n.op.kernel_name: held.get(kernel_tile(n.op).identity_key(with_io=True)) for n in nodes}
    finally:
        db.close()
    filed = {name: row.status for name, row in rows.items() if row is not None}
    assert filed == {nodes[-1].op.kernel_name: "bench_fail"}, "only the kernel the watchdog named is evidence"
    assert rows[nodes[-1].op.kernel_name].us == pytest.approx(2.0e6), "priced at the run budget's fail sentinel"


def test_run_skips_pinned_rebench_of_the_same_election_after_a_greedy_hang(monkeypatch, tmp_path):
    """An embedded Loop golden has no Torch twin, so its greedy job can complete the same-input reference and only
    then have its repeated timing cross the watchdog. The bench_fail evidence for the failed election is recorded
    BEFORE any pinned compile begins, and the knob-less automatic pin is not re-benched: with nothing pinning it away
    from the greedy compile's own choices it would re-elect and re-hang the identical program."""
    from emmy.commands import run as run_module
    from emmy.commands.compile import resolve_golden_arg

    path = tmp_path / "working.json"
    _working_loop(path)  # default state: an untuned seed realization with no recorded knobs
    args = _run_args(path, realization="working.relu", record=False, record_greedy=False, strict_correctness=False)
    selection = resolve_golden_arg(args)
    assert selection.pinned and not selection.pinned[0].knobs, "the seed must carry no knobs"

    class FakeBackend:
        name = "cuda"
        tune_db = None
        bench_compile_timeout_s = 1.0
        bench_run_timeout_s = 1.0

        def __init__(self, **_kwargs):
            pass

        async def benchmark_compare_async(self, _graph, **_kwargs):
            return {
                "results": {},
                "result": None,
                "captured": False,
                "torch_available": False,
                "accuracy_error": None,
                "run_io": ({"x": object()}, {"y": object()}),
                "greedy_error": "HungKernelError: repeated timing crossed the watchdog",
                "reference_run_us": 4_000_000.0,
            }

        async def aclose_async_worker(self):
            pass

    calls = []

    def fake_record_failure(*_args, **_kwargs):
        calls.append("record")

    async def fake_bench_golden_variants(_backend, _source, pinned, **_kwargs):
        calls.append(("bench_golden_variants", list(pinned)))
        return []

    async def fail_if_isolated(*_args, **_kwargs):
        raise AssertionError("a failed greedy timing must not be re-benched or made eligible")

    monkeypatch.setattr(run_module, "_record_greedy_failure", fake_record_failure)
    monkeypatch.setattr(run_module, "_bench_golden_variants", fake_bench_golden_variants)
    monkeypatch.setattr(run_module, "_bench_greedy_isolated", fail_if_isolated)
    monkeypatch.setattr(run_module, "_print_kernel_stats", lambda *_args, **_kwargs: None)

    assert _exit_code(lambda: run_module._handle_run_ir(args, FakeBackend, _FakeDump, selection))

    assert calls[0] == "record", "the bench_fail row must be recorded before the pinned walk starts"
    assert calls[1] == ("bench_golden_variants", []), "the knob-less seed pin must not be re-compiled and re-benched"


def test_pin_route_pins_the_decisions_the_named_rows_agree_on(monkeypatch):
    """Under ``--pin-route`` the kernel-set decisions that mint the named rows' kernels are one hand pin for their
    compile — a cut, a cross-CTA split — never a schedule knob; rows whose routes disagree pin nothing; without the
    flag nothing is pinned. It is the hand pin ``EMMY_KNOBS`` publishes, so one already set on a seam with another
    value is refused, and one that agrees is not."""
    from emmy.commands.compile import selected_decisions

    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    seam = "PLACE@s_0123456789ab"
    cut = SimpleNamespace(route={seam: "cut"})
    split = SimpleNamespace(route={seam: "cut", "REDUCE": "g2k"})
    fused = SimpleNamespace(route={seam: "fuse"})
    assert selected_decisions(SimpleNamespace(pin_route=True), GoldenSelection(pinned=[cut, split])) == {seam: "cut", "REDUCE": "g2k"}
    assert selected_decisions(SimpleNamespace(), GoldenSelection(pinned=[cut, split])) == {}
    assert selected_decisions(SimpleNamespace(pin_route=True), GoldenSelection(pinned=[cut, fused])) == {}
    assert selected_decisions(SimpleNamespace(pin_route=True), GoldenSelection(pinned=[SimpleNamespace(route={})])) == {}
    monkeypatch.setenv("EMMY_KNOBS", f"{seam}=cut")
    assert selected_decisions(SimpleNamespace(pin_route=True), GoldenSelection(pinned=[cut])) == {seam: "cut"}
    monkeypatch.setenv("EMMY_KNOBS", f"{seam}=fuse")
    assert _exit_code(lambda: selected_decisions(SimpleNamespace(pin_route=True), GoldenSelection(pinned=[cut])))


@pytest.mark.parametrize("bare", (False, True))
def test_a_recorded_route_pins_each_decision_on_its_parents_name(bare: bool) -> None:
    """Every kernel of a route has a name of its own — each piece a cut leaves, at any depth — so each
    recorded decision is a pin on the kernel it was taken on, a bare cut included: ``PLACE@<name>`` cuts that one
    kernel's root-most seam, never the chain below it."""
    from emmy.commands.compile import _route_pins

    names = {ref: f"k_{n:012x}" for n, ref in enumerate(("root", "second", "producer", "producer_second", "nested", "final"))}
    path = [
        SimpleNamespace(parent="root", arm={"PLACE@s_0123456789ab": "cut"}, children=("second",)),
        SimpleNamespace(parent="second", arm={"PLACE@s_123456789abc": "cut"}, children=("producer",)),
        SimpleNamespace(parent="producer", arm={"PLACE@store.2": "cut"}, children=("producer_second",)),
        SimpleNamespace(parent="producer_second", arm={"PLACE@s_123456789abc": "cut"}, children=("nested",)),
        SimpleNamespace(parent="nested", arm={"PLACE@s_23456789abcd.2": "cut"}, children=("final",)),
    ]
    if bare:
        for decision in path:
            decision.arm = {"PLACE": "cut"}
    document = SimpleNamespace(path_to=lambda ref, preferred=(): path, kernel=lambda ref: SimpleNamespace(name=names[ref]))
    sites = {decision.parent: next(iter(decision.arm)).partition("@")[2] for decision in path}
    expected = {f"PLACE@{names[parent]}" + (f"/{site}" if site else ""): "cut" for parent, site in sites.items()}
    assert _route_pins(document, "final") == expected


def test_recorded_split_route_only_pins_its_parent():
    from emmy.commands.compile import _route_pins

    decision = SimpleNamespace(parent="root", arm={"REDUCE": "g8k"}, children=("partial", "final"))
    document = SimpleNamespace(path_to=lambda _, preferred=(): [decision], kernel=lambda _: SimpleNamespace(name="k_0123456789ab"))
    assert _route_pins(document, "partial") == {"REDUCE@k_0123456789ab": "g8k"}


def test_recorded_layout_route_preserves_each_source_buffer():
    from emmy.commands.compile import _route_pins

    arm = {"LAYOUT@weight": "m16n8", "LAYOUT@other_weight": "plain"}
    decision = SimpleNamespace(parent="root", arm=arm, children=("packed",))
    document = SimpleNamespace(path_to=lambda _, preferred=(): [decision], kernel=lambda _: SimpleNamespace(name="k_root"))
    assert _route_pins(document, "packed") == arm


def test_ab_rows_compile_under_the_pinned_route(monkeypatch):
    """An ``--ab`` row under ``--pin-route`` compiles the same kernel set as the greedy it is compared with: the route
    rides every row, and the row's own knobs win where they name the same key."""
    from emmy.commands.compile import selected_decisions
    from emmy.commands.run import _ab_samples

    monkeypatch.delenv("EMMY_KNOBS", raising=False)
    cut = {"PLACE@s_0123456789ab": "cut"}
    selection = GoldenSelection(pinned=[PinnedRow(name="r", pins={"FAST_MATH": False}, route=cut)])
    args = SimpleNamespace(pin_route=True)
    (ab,) = _ab_samples(["REDUCE=g8k"], route=selected_decisions(args, selection))
    assert ab.replay_knobs() == {**cut, "REDUCE": "g8k"}
    args.pin_route = False
    (ab,) = _ab_samples(["REDUCE=g8k"], route=selected_decisions(args, selection))
    assert ab.replay_knobs() == {"REDUCE": "g8k"}


@pytest.mark.parametrize(
    ("proposed", "realized"),
    [
        ({}, {}),
        ({"UNROLL": "0x0"}, {"UNROLL": "0"}),
        ({"UNROLL": "0x4"}, {"UNROLL": 4}),
        ({"FAST_EXP": "off"}, {"FAST_EXP": False}),
    ],
)
def test_record_replaces_a_proposal_with_explicit_off_defaults(proposed, realized):
    knobs = {"WORK": "t256", "REDUCE": "coop-t/v2", **proposed}
    proposal = Row(name="proposed", kernel=0, pins={"FAST_MATH": False}, knobs=knobs, note="Keep this name.")
    document = GoldenFile(compute_cap=(8, 9), rows=[proposal])
    recorded = replace(
        proposal,
        name="generated",
        knobs={**knobs, "TILE": "", "RASTER": "", "STAGE": "", **realized},
        measurements=Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="same-input-greedy"),
        note=None,
    )

    merged = document.upsert_row(recorded)

    assert document.rows == [merged]
    assert merged.name == proposal.name and merged.note == proposal.note
    assert merged.measurements == recorded.measurements and merged.knobs == recorded.knobs


@pytest.mark.parametrize("decision", [{"UNROLL": "4"}, {"STAGE": "d1/smem"}])
def test_record_does_not_conflate_later_decisions(decision):
    proposal = Row(name="proposed", kernel=0, knobs={"WORK": "t256"})
    document = GoldenFile(compute_cap=(8, 9), rows=[proposal])
    recorded = replace(
        proposal,
        name="different",
        knobs={**proposal.knobs, **decision},
        measurements=Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="same-input-greedy"),
    )

    assert document.upsert_row(recorded) == recorded
    assert document.rows == [proposal, recorded]


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("override", [None, "FAST_EXP", "COLD_CACHE"])
def test_record_matches_effective_precision_and_preserves_stored_pins(fast, override):
    """The regime is read off the pins, never the knobs: a row records it as a pin (``db.schedule_of``)."""
    proposal = Row(name="proposed", kernel=0, pins={"FAST_MATH": fast}, knobs={"WORK": "t256"})
    document = GoldenFile(compute_cap=(8, 9), rows=[proposal])
    recorded = replace(
        proposal,
        name="generated",
        pins=precision_pins(proposal.pins) | ({override: not fast if override == "FAST_EXP" else True} if override else {}),
        measurements=Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="same-input-greedy"),
    )
    merged = document.upsert_row(recorded)
    if override:
        assert document.rows == [proposal, recorded]
    else:
        assert document.rows == [merged] and merged.name == proposal.name and merged.pins == proposal.pins
        assert merged.measurements == recorded.measurements


def test_record_greedy_writes_the_regime_the_compile_measured_when_both_regimes_seed_the_name(tmp_path, monkeypatch):
    """A name seeded in both precision regimes: the recorded row takes the regime the compile ran in, not whichever
    seed comes first in the file."""
    path = tmp_path / "working.json"
    document = _working_loop(path, pins={"FAST_MATH": False})
    with GoldenFile.edit(path) as editing:
        editing.rows.append(replace(editing.rows[0], pins={"FAST_MATH": True}))
    picked, _taken = _compile_pinned(document, {"FAST_MATH": True})
    [node] = _cuda_nodes(picked)
    monkeypatch.setenv("EMMY_FAST_MATH", "1")

    record_greedy_pick(path, "working.relu", decisions=[], kernels=[(node.op, 1.0, 2.0, None)], reference_backend="same-input-greedy")

    assert [row.pins for row in GoldenFile.load(path).rows if row.measured] == [{"FAST_MATH": True}]


def test_the_seed_row_of_a_name_both_regimes_share_is_the_live_regimes(tmp_path, monkeypatch):
    """``--record-greedy`` writes the whole pick's latency onto the seed row of the regime it measured."""
    from emmy.compiler.pipeline.search.golden.working import seed_row

    path = tmp_path / "working.json"
    _working_loop(path, pins={"FAST_MATH": False})
    with GoldenFile.edit(path) as editing:
        editing.rows.append(replace(editing.rows[0], pins={"FAST_MATH": True}))
    for raw, fast in (("1", True), ("0", False)):
        monkeypatch.setenv("EMMY_FAST_MATH", raw)
        assert seed_row(GoldenFile.load(path), "working.relu").pins == {"FAST_MATH": fast}


def test_record_greedy_cold_rows_do_not_replace_hot_measurements(tmp_path):
    path = tmp_path / "working.json"
    document = _working_loop(path, pins={"FAST_MATH": False})
    picked, _ = _compile_pinned(document, {"FAST_MATH": False})
    [node] = _cuda_nodes(picked)
    for cold, latency in ((False, 1.0), (True, 3.0)):
        with pinned_knobs({"FAST_MATH": False, "COLD_CACHE": cold}):
            record_greedy_pick(
                path,
                "working.relu",
                decisions=[],
                kernels=[(node.op, latency, latency, None)],
                reference_backend="same-input-greedy",
            )
    rows = [row for row in GoldenFile.load(path).rows if row.measured]
    assert {(bool(row.pins.get("COLD_CACHE")), row.measurements.emmy_us) for row in rows} == {(False, 1.0), (True, 3.0)}


def test_a_kernel_priced_at_two_sizes_keeps_a_row_and_a_realization_at_each(tmp_path):
    """Two programs that differ only in a symbolic size's hint (native's attention, priced per range of windows) lower
    to one kernel, which keeps a row at each size: a whole-file walk benches each, and a realization's kernel and its
    Torch twin both run at its row's size, whichever program the kernel was stored from."""
    import torch

    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.pipeline.search.golden import write_trace_inventories
    from emmy.compiler.specialize import rehint_program
    from emmy.compiler.trace.torch import trace_module
    from emmy.compiler.wire import symbolic_bindings

    class Relu(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    traced = trace_module(Relu(), (torch.zeros(512, 8),), dynamic_shapes={"x": {0: torch.export.Dim("seq", min=2, max=1 << 20)}})
    path = tmp_path / "priced.json"
    programs = {"relu1": rehint_program(traced, {"seq": 4096}), "relu1-long": rehint_program(traced, {"seq": 131072})}
    write_trace_inventories(programs, path, ctx=Context.from_target((8, 9)))
    document = GoldenFile.load(path)
    assert len(document.kernels) == 1
    assert sorted((row.name.split(".")[0], row.bindings["seq"]) for row in document.rows) == [("relu1", 4096), ("relu1-long", 131072)]
    assert len(document.target_rows()) == 2
    long = next(row for row in document.rows if row.bindings["seq"] == 131072)
    args = _args(path, realization=long.name)
    selection = resolve_golden_arg(args)
    for graph in (selection.graph, selection.reference):
        assert symbolic_bindings(node.output for node in graph.nodes.values()) == {"seq": 131072}


def test_a_piece_whose_buffers_name_no_size_runs_at_each_size_of_its_target(tmp_path):
    """A split's combine step reads the partials and writes the output, buffers of fixed size, yet its row records a
    size, the default hint of a reduce axis its table keeps from its parent: it is no size of the target's, so a
    whole-file walk benches the target at the target's two sizes and never at a third, each run with the piece."""
    import torch

    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.golden import write_trace_inventories
    from emmy.compiler.specialize import rehint_program
    from emmy.compiler.trace.torch import trace_module
    from emmy.compiler.wire import symbolic_vars

    class Relu(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    traced = trace_module(Relu(), (torch.zeros(512, 8),), dynamic_shapes={"x": {0: torch.export.Dim("seq", min=2, max=1 << 20)}})
    programs = {
        "relu1": rehint_program(traced, {"seq": 4096}),
        "relu1-long": rehint_program(traced, {"seq": 131072}),
        "combine": trace_module(Relu(), (torch.zeros(4, 8),)),
    }
    path = tmp_path / "priced.json"
    write_trace_inventories(programs, path, ctx=Context.from_target((8, 9)))
    with GoldenFile.edit(path) as document:
        [target] = [kernel for kernel in document.kernels if symbolic_vars(kernel.loop_ir)]
        [piece] = [kernel for kernel in document.kernels if not symbolic_vars(kernel.loop_ir)]
        [combine] = [row for row in document.rows if row.kernel == piece.ref]
        document.kernels[document.kernels.index(piece)] = replace(piece, traced=None, origins=())
        document.rows[document.rows.index(combine)] = replace(combine, bindings={"seq": 512})
        document.add_routing(RoutingRow(target.ref, {"REDUCE": "g2k"}, (piece.ref,)))

    groups = GoldenFile.load(path).target_rows()
    assert sorted(dict(sizes)["seq"] for _, _, sizes in groups) == [4096, 131072]
    assert all(combine.name in {row.name for row in rows} for rows in groups.values())


def test_a_target_that_a_bigger_target_cuts_out_too_runs_as_itself(tmp_path):
    """One kernel can be a traced program's own target and a piece of a bigger one: its name runs, times and groups its
    own program, never the bigger one it is also cut from. What the file says it took stays: the import still files the
    bigger target's decisions on the way down to the kernel's rows."""
    from emmy.commands.compile import golden_row, resolve_golden_arg
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden.evidence import import_file
    from emmy.compiler.pipeline.search.golden.working import record_latency

    document = _branching_route_document()
    [big] = document.targets()
    minted = {child: route for route in document.routing for child in route.children}
    nested = next(route for route in document.routing if route.parent in minted)
    document.programs.append(_relu_graph().to_wire())  # any second program: the kernel says which one it came from
    document.kernels[:] = [replace(kernel, traced=1) if kernel.ref == nested.parent else kernel for kernel in document.kernels]
    small = document.kernel(nested.parent)
    document.rows[:] = [Row(name="big", kernel=big.ref), Row(name="small", kernel=small.ref), Row(name="part", kernel=nested.children[0])]
    path = tmp_path / "working.json"
    document.dump(path)
    document = GoldenFile.load(path)
    big, small = (document.kernel(document.rows_of(name)[0].kernel) for name in ("big", "small"))

    for name in ("small", "part"):
        selection = resolve_golden_arg(_args(path, realization=name))
        assert selection.graph.outputs == list(small.loop_ir["outputs"]), "the small target's program"
    assert golden_row(document, document.rows_of("small")[0]).route == {}, "no decision of the bigger target"
    assert {key[0]: {row.name for row in rows} for key, rows in document.target_rows().items()} == {
        big.ref: {"big"},
        small.ref: {"small", "part"},
    }

    record_latency(path, "small", hardware_id="card", latency=Latency(emmy_us=1.0))
    timed = GoldenFile.load(path)
    [latency] = (timed.rows_of("small")[0].latency or {}).values()
    assert latency.kernels == timed.kernel_set(timed.rows_of("small")[0].kernel) and big.ref not in latency.kernels

    db = SearchDB()
    import_file(db, path, "golden:test")
    assert {kernel for _, _, kernel, *_ in db.iter_taken()} == {big.exact_identity, small.exact_identity}


def test_a_program_appended_at_two_sizes_replays_at_each(monkeypatch, tmp_path):
    """One symbolic program appended at two sizes lowers to one kernel, with a row at each size under a name of its
    own: a whole-file walk runs the kernel at each size, never one size twice."""
    import torch

    from emmy.commands import run as run_mod
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.pipeline.search.golden import append_trace_inventory, write_trace_inventory
    from emmy.compiler.specialize import rehint_program
    from emmy.compiler.trace.torch import trace_module
    from emmy.compiler.wire import symbolic_bindings

    class Relu(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    traced = trace_module(Relu(), (torch.zeros(512, 8),), dynamic_shapes={"x": {0: torch.export.Dim("seq", min=2, max=1 << 20)}})
    path = tmp_path / "working.json"
    ctx = Context.from_target((8, 9))
    write_trace_inventory(rehint_program(traced, {"seq": 4096}), path, ctx=ctx)
    append_trace_inventory(rehint_program(traced, {"seq": 131072}), path, ctx=ctx)
    sizes = []

    def run_once(args, *, pins, explicit, document, **_walk):
        selection = resolve_golden_arg(args, pins=pins, explicit=explicit, document=document)
        sizes.append(symbolic_bindings(node.output for node in selection.graph.nodes.values())["seq"])

    monkeypatch.setattr(run_mod, "_handle_run_once", run_once)
    run_mod._run_golden_targets(_args(path, realization=None, ir=None, json=None))
    assert sorted(sizes) == [4096, 131072]


def test_a_pinned_decision_is_on_the_benched_kernel_alone():
    """The kernels ahead of a benched one are compiled with none of the decisions pinned for it, which would change one of
    them unseen or be reported as unused. The precision the bench runs under holds for them too."""
    import os
    from types import SimpleNamespace

    from emmy.commands.run import _compiled_ahead
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    def live() -> dict:
        return {
            key: value for key, value in os.environ.items() if key.startswith("EMMY_") and ("PLACE" in key + value or "FAST_MATH" in key)
        }

    seen = []
    backend = SimpleNamespace(compile=lambda program: seen.append(live()) or program)
    with pinned_knobs({"PLACE@v_0123456789ab.1": "cut", "FAST_MATH": False}):
        pinned = live()
        assert _compiled_ahead(backend, (Graph(),)) and live() == pinned
    assert seen == [{key: value for key, value in pinned.items() if "FAST_MATH" in key}] != [pinned]
