"""A folded weight transpose and its source storage produce the same values."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.frontend.ir import MatmulOp, TransposeOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Match, Pipeline, Rule
from emmy.compiler.pipeline.fork import DeferredFork, leaf_knobs, parallel_expand
from emmy.compiler.pipeline.passes.tile._layout import layout_forks, reader_kernel
from emmy.compiler.pipeline.pipeline import ForkPoint, Run, _is_structural_option
from emmy.compiler.pipeline.search.db import SearchDB
from emmy.compiler.pipeline.search.pins import pinned_knobs, spelled_arm, unreproducible_pin_flag
from emmy.compiler.pipeline.search.policy.greedy import _layout_candidates, _route_candidates
from emmy.compiler.wire import kernel_wire
from tests.compiler.helpers import inject_constants
from tests.compiler.pipeline.search.helpers import kernel_row as stored_kernel
from tests.compiler.terms import contraction


def _graph(*, grouped: bool = False) -> Graph:
    n, k = Axis("n", 4), Axis("k", 8)
    # Each load says its buffer's type, as the lift leaves it.
    xv, wv, w2v = parse_body("f32 xv = load x[k]\nf32 wv = load w[k, n]\nf32 w2v = load w2[k, n]")
    channels = [(wv, "acc"), *([(w2v, "acc2")] if grouped else [])]
    tile = TileOp(
        op=contraction(k, xv, *channels),
        place=Placement(free=(n,)),
        axes=(n, k),
        output_specs=(OutputSpec(*parse_body("y[n] = acc")),) + ((OutputSpec(*parse_body("y2[n] = acc2")),) if grouped else ()),
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (8,), "f32"), node_id="x")
    weights = ("w", "w2") if grouped else ("w",)
    for name in weights:
        graph.add_node(
            ConstantOp(name=name, load_ops=(TransposeOp((-2, -1)),), source_path=name, source_shape=(4, 8)),
            [],
            Tensor(name, (8, 4), "f32"),
            node_id=name,
        )
    outputs = (Tensor("y", (4,), "f32"), Tensor("y2", (4,), "f32")) if grouped else (Tensor("y", (4,), "f32"),)
    graph.add_node(tile, ["x", *weights], outputs=outputs, node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y", "y2"] if grouped else ["y"]
    return graph


def _lower(source: bool, *, grouped: bool = False, tile: bool = False, workers: int = 1) -> Graph:
    graph = _graph(grouped=grouped)

    def decide(point):
        keys = {key for option in point.options for key in option.knobs}
        if any(key.startswith("LAYOUT@") for key in keys):
            parallel_expand([option for option in point.options if _is_structural_option(option)], workers=workers)
            want = "source" if source else "folded"
            option = max(
                (option for option in point.options if all(value == want for value in option.knobs.values())),
                key=lambda item: len(item.knobs),
            )
            assert spelled_arm(point, option.knobs)[0] is option
            return option
        return next((option for option in point.options if not _is_structural_option(option)), point.options[0])

    graph, _ = Run(Pipeline.build(["tile/cut"]), Context.from_target((7, 0))).resolve(graph, decide)
    graph.validate()
    if not tile:
        for node in graph.nodes.values():
            if isinstance(node.op, TileOp):
                op = node.op
                node.op = LoopOp(body=op.op.lower(bound=frozenset(), stores=op.output_specs, axes=op.axes))
    return graph


def test_source_layout_matches_folded_layout() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((8,)).astype(np.float32)
    weight = rng.standard_normal((4, 8)).astype(np.float32)

    def run(graph: Graph, inputs: dict):
        assert all(name in inputs for name, _op in graph.constant_ops())
        result, _ = NumpyBackend().run(graph, input_data=inputs)
        return result.outputs["y"]

    folded, source = _lower(False), _lower(True)
    assert any(name.endswith("__source") for name, op in source.loadable_constants())
    assert len(list(source.loadable_constants())) == 1
    source_inputs = inject_constants({"x": x, "w": weight}, source)
    np.testing.assert_allclose(run(source, source_inputs), run(folded, {"x": x, "w": weight.T}), rtol=1e-6, atol=1e-6)


@pytest.mark.usefixtures("room_for_workers")
@pytest.mark.parametrize("workers", [1, 2])
def test_joint_source_layout_matches_folded_layout(workers: int) -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_normal((8,)).astype(np.float32)
    weights = {name: rng.standard_normal((4, 8)).astype(np.float32) for name in ("w", "w2")}

    def run(graph: Graph):
        constants = {
            name: weights[name.removesuffix("__source")] if name.endswith("__source") else weights[name].T
            for name, node in graph.nodes.items()
            if isinstance(node.op, ConstantOp)
        }
        result, _ = NumpyBackend().run(graph, input_data={"x": x, **constants})
        return result.outputs

    folded, source = _lower(False, grouped=True), _lower(True, grouped=True, workers=workers)
    assert {name for name, _ in source.loadable_constants()} == {"w__source", "w2__source"}
    actual = run(source)
    for name, want in run(folded).items():
        np.testing.assert_allclose(actual[name], want, rtol=1e-6, atol=1e-6)


def test_source_layout_golden_body_reads_source_storage() -> None:
    graph = _lower(True, tile=True)
    node = next(node for node in graph.nodes.values() if isinstance(node.op, TileOp))
    wire = Graph.from_wire(kernel_wire(node.op.with_io(graph, node)))
    reads = [load for node in wire.nodes.values() if isinstance(node.op, LoopOp) for load in node.op.written_out().body.loads]
    assert any(load.input == "w__source" for load in reads)
    assert all(load.input != "w" for load in reads)


def test_a_source_layout_piece_of_a_loop_kernel_stores_the_body_it_reads() -> None:
    """A kernel the lift took from a Loop kernel holds that kernel, the body a cut rewrites and a kernel row stores.
    Its source-layout piece reads another buffer, so it holds the body it was formed from: its row reads the source
    storage and lifts again to the piece's own identity."""
    from dataclasses import replace

    from emmy.compiler.pipeline.search.dataset.kernel import KernelDef

    graph = _graph()
    node = graph.nodes["y"]
    node.op = replace(node.op, loop=LoopOp(body=node.op.op.lower(bound=frozenset(), stores=node.op.output_specs, axes=node.op.axes)))

    def decide(point):
        source = [option for option in point.options if set(option.knobs.values()) == {"source"}]
        return source[0] if source else next(option for option in point.options if not _is_structural_option(option))

    graph, _ = Run(Pipeline.build(["tile/cut"]), Context.from_target((7, 0))).resolve(graph, decide)
    node = next(node for node in graph.nodes.values() if isinstance(node.op, TileOp))
    piece = node.op.with_io(graph, node)
    assert [load.input for load in piece.loop.written_out().body.loads if load.input.startswith("w")] == ["w__source"]
    row = KernelDef(loop_ir=kernel_wire(piece), formed=True)
    assert row.exact_identity == piece.identity_key(with_io=True)


def _two_readers() -> Graph:
    """Two kernels of one program reading the same transposed weight."""
    from dataclasses import replace

    graph = _graph()
    first = graph.nodes["y"].op
    second = replace(first, output_specs=(OutputSpec(*parse_body("z[n] = acc")),))
    graph.add_node(second, ["x", "w"], outputs=(Tensor("z", (4,), "f32"),), node_id="z")
    graph.outputs = ["y", "z"]
    return graph


@pytest.mark.parametrize("want", ["folded", "source"])
def test_a_program_reads_a_weight_in_one_layout(want: str) -> None:
    """The first kernel to decide a weight's layout decides it for the program: serving binds one
    device copy per layout, so a second reader taking the other one would hold the weight twice."""
    offered = []

    def decide(point):
        if any(key.startswith("LAYOUT@") for option in point.options for key in option.knobs):
            offered.append(sorted(option.knobs["LAYOUT@w"] for option in point.options))
            parallel_expand([option for option in point.options if _is_structural_option(option)], workers=1)
            return next(option for option in point.options if option.knobs == {"LAYOUT@w": want})
        return next((option for option in point.options if not _is_structural_option(option)), point.options[0])

    graph, _ = Run(Pipeline.build(["tile/cut"]), Context.from_target((7, 0))).resolve(_two_readers(), decide)
    graph.validate()
    # The second reader is offered the first reader's layout only (a lone folded arm still reaches decide).
    assert offered[0] == ["folded", "source"] and all(arms == [want] for arms in offered[1:])
    assert {name for name, _op in graph.loadable_constants()} == {"w" if want == "folded" else "w__source"}


def test_a_weight_another_kernel_reads_folded_stays_folded() -> None:
    from dataclasses import replace

    graph = _two_readers()
    graph.nodes["y"].op = replace(graph.nodes["y"].op, layout_decided=("w",))
    match = Match(graph=graph, root_node_id="z", rule=Rule(name="test", pattern=[]))
    assert [option.knobs for option in layout_forks(match, graph.nodes["z"])] == [{"LAYOUT@w": "folded"}]
    undecided = _two_readers()
    match = Match(graph=undecided, root_node_id="z", rule=Rule(name="test", pattern=[]))
    assert len(layout_forks(match, undecided.nodes["z"])) == 2


def _recorded_layout_after_cut(*, fixed_reader=False, source=None):
    from dataclasses import replace

    from emmy.compiler.ir.stmt import Assign
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from emmy.compiler.pipeline.search.golden.restamp import definition
    from emmy.compiler.pipeline.search.inventory import KernelInventory
    from tests.compiler.terms import projection

    graph = _graph(grouped=True)
    root = graph.nodes["y"]
    x, weight, _ = root.op.op.operands
    # Cutting the sum over the squared operand leaves two readers of w. A flat read cannot change storage layout.
    index = "4 * k + (n + 1) % 4" if fixed_reader else "k, (n + 1) % 4"
    squared = projection(parse_body(f"wv2 = load w[{index}]"), parse_body("square = multiply(wv2, wv2)"))
    root.op = replace(root.op, op=contraction("k", x, (weight, "acc"), (squared, "acc2")))
    root.inputs = ["x", "w"]
    del graph.nodes["w2"]
    root.op = LoopOp(body=root.op.loop_body)
    program = graph.to_wire()
    ctx = Context.from_target((7, 0))
    graph = Pipeline.build(["tile/lift"]).run(graph, ctx=ctx, db=None)
    lifted = graph.nodes["y"].op.with_io(graph, graph.nodes["y"])
    target = definition(lifted, traced=0, origins=("y",), ref=0)
    taken = []
    # Of the kernel's two reductions, the one over the squared operand: it squares before it multiplies.
    (squared_sum,) = [
        seam for seam in cuttable_seams(lifted) if seam.target is not None and len(list(seam.target.body.iter_of_type(Assign))) == 2
    ]
    operand_cut = {squared_sum.spelling: "cut"}

    def decide(point):
        if not taken:
            return next(option for option in point.options if leaf_knobs(option) == operand_cut)
        return next((option for option in point.options if "source" in leaf_knobs(option).values()), point.options[0])

    inventory = KernelInventory(on_routing=lambda parent, arm, pieces, _ids: taken.append((parent, arm, pieces)))
    Run(Pipeline.build(["tile/cut"]).with_strategies(inventory), ctx).resolve(graph, decide)
    _, cut, pieces = taken[0]
    first, second = definition(pieces[0], ref=1), definition(pieces[1], ref=2)
    source = source or definition(taken[-1][2][0], ref=3)
    return GoldenFile(
        compute_cap=(7, 0),
        programs=[program],
        kernels=[target, first, second, source],
        routing=[
            RoutingRow(parent=target.ref, arm=cut, children=(first.ref, second.ref)),
            RoutingRow(parent=second.ref, arm={"LAYOUT@w": "source"}, children=(source.ref,)),
        ],
    )


@pytest.mark.parametrize("fixed_reader", [False, True])
def test_recorded_layout_replay_keeps_undecided_siblings_compatible(fixed_reader):
    from emmy.compiler.pipeline.search.golden.restamp import mint

    document = _recorded_layout_after_cut()
    if fixed_reader:
        reader = document.kernels[2].exact_identity
        document = _recorded_layout_after_cut(fixed_reader=True, source=document.kernels[-1])
        assert document.kernels[2].exact_identity == reader, "only the earlier reader's layout constraint changes"
    taken = mint(document.kernels[0], document.routing, Context.from_target((7, 0)), document=document)
    assert len(taken) == (1 if fixed_reader else 2), "only an undecided sibling may follow the recorded source layout"
    assert [route for route, _, _ in taken] == document.routing[: len(taken)], "explicit cut and layout decisions retain precedence"
    for route, same, children in taken:
        assert same
        assert [child.exact_identity for child in children] == [document.kernel(ref).exact_identity for ref in route.children]


def _recorded(graph: Graph, ctx: Context, decide):
    """``graph`` with the kernel-set decisions ``decide(point, count taken)`` takes on its one kernel, as a file holds
    them, and the arms in the order they were taken."""
    from emmy.compiler.pipeline.search.db import RoutingRow
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from emmy.compiler.pipeline.search.golden.restamp import definition
    from emmy.compiler.pipeline.search.inventory import KernelInventory

    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph.copy(), ctx=ctx, db=None)
    taken = []
    inventory = KernelInventory(on_routing=lambda parent, arm, pieces, _ids: taken.append((parent, arm, pieces)))
    Run(Pipeline.build(["tile/cut"]).with_strategies(inventory), ctx).resolve(lifted, lambda point: decide(point, len(taken)))
    document = GoldenFile(compute_cap=ctx.compute_capability, programs=[graph.to_wire()])
    document.add_kernel(definition(taken[0][0], traced=0, origins=(graph.outputs[0],)))
    for parent, arm, pieces in taken:
        children = tuple(document.add_kernel(definition(piece)).ref for piece in pieces)
        document.add_routing(RoutingRow(document.add_kernel(definition(parent)).ref, arm, children))
    return document, [arm for _, arm, _ in taken]


def _assert_replays(document, ctx: Context) -> None:
    from emmy.compiler.pipeline.search.golden.restamp import mint

    replayed = mint(document.kernels[0], document.routing, ctx, document=document)
    assert [(route, same) for route, same, _ in replayed] == [(route, True) for route in document.routing]
    for route, _, children in replayed:
        assert [child.exact_identity for child in children] == [document.kernel(ref).exact_identity for ref in route.children]


def _transposed(graph: Graph, name: str, shape: tuple[int, int], dtype: str) -> None:
    weight = ConstantOp(name=name, load_ops=(TransposeOp((-2, -1)),), source_path=name, source_shape=shape[::-1])
    graph.add_node(weight, [], Tensor(name, shape, dtype), node_id=name)


def test_a_split_recorded_ahead_of_a_layout_replays_on_the_kernel_that_still_reads_the_weight_folded() -> None:
    """The product is split across blocks first, and only the split's first part reads the weight in its source layout.
    The layout counts for the kernel it was taken on: settled ahead of the split, the product itself would change and no
    longer be the kernel the split was recorded on."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (1, 1024), "f16"), node_id="x")
    _transposed(graph, "w", (1024, 16), "f16")
    graph.add_node(MatmulOp(), ["x", "w"], Tensor("y", (1, 16), "f16"), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]

    def decide(point, count):
        want = {"REDUCE": "g8k"} if any("REDUCE" in leaf_knobs(option) for option in point.options) else {"LAYOUT@w": "source"}
        arm = next((option for option in point.options if leaf_knobs(option) == want), None)
        return arm if arm is not None and (count or "REDUCE" in want) else point.options[0]

    ctx = Context.from_target((12, 0))
    document, arms = _recorded(graph, ctx, decide)
    assert arms == [{"REDUCE": "g8k"}, {"LAYOUT@w": "source"}]
    _assert_replays(document, ctx)


def test_two_layouts_recorded_one_after_the_other_replay_as_two_decisions() -> None:
    """Two weights read alike are offered one joint decision too. Taken one at a time, each is the decision of its own
    kernel: settled together, the first kernel would be offered the joint one alone."""
    graph = _graph(grouped=True)
    graph.nodes["y"].op = LoopOp(body=graph.nodes["y"].op.loop_body)

    def decide(point, count):
        want = {("LAYOUT@w", "LAYOUT@w2")[min(count, 1)]: "source"}
        return next((option for option in point.options if leaf_knobs(option) == want), point.options[0])

    ctx = Context.from_target((7, 0))
    document, arms = _recorded(graph, ctx, decide)
    assert arms == [{"LAYOUT@w": "source"}, {"LAYOUT@w2": "source"}]
    _assert_replays(document, ctx)


def test_layout_prices_its_own_measured_kernel_and_not_its_child_route() -> None:
    graph = _graph()
    root = graph.nodes["y"]
    match = Match(graph=graph, root_node_id="y", rule=Rule(name="test", pattern=[]))
    options = layout_forks(match, root)
    assert options is not None
    bound = root.op.with_io(graph, root)
    point = ForkPoint(match=match, options=options, root_op=bound, ctx=Context.from_target((7, 0)))
    folded = bound.identity_key(with_io=True)
    source = next(option for option in options if option.knobs.get("LAYOUT@w") == "source")
    source_graph = source.materialize()
    source_node = next(node for node in source_graph.nodes.values() if isinstance(node.op, TileOp))
    source_key = source_node.op.with_io(source_graph, source_node).identity_key(with_io=True)
    assert folded != source_key

    db = SimpleNamespace(
        same_as=lambda _op: None,
        priced_arms=lambda _ctx, kernel, **_kw: [({"LAYOUT@w": "source"}, 17.0), ({"REDUCE": "g2k"}, 20.0)] if kernel == folded else [],
        best_per_op_time=lambda *_args, **_kwargs: None,
        has_perf=lambda *_args, **_kwargs: True,
        cells=lambda _ctx: set(),
        measured=lambda _ctx, kernel, **_kw: [({"WORK": "t128"}, 17.0)] if kernel == source_key else [],
    )
    prices = {option.knobs["LAYOUT@w"]: us for option, us in _layout_candidates(point, db)}
    assert prices == {"folded": 20.0, "source": 17.0}
    assert _route_candidates(point, db) == []
    fuse = DeferredFork(lambda: bound, {"PLACE": "fuse"})
    cut = DeferredFork(lambda: graph, {"PLACE": "cut"}, structural=True)
    place_point = ForkPoint(match=match, options=[fuse, cut], root_op=bound, ctx=point.ctx)
    assert _route_candidates(place_point, db) == [(fuse, 17.0), (fuse, 20.0)]
    unsplit = DeferredFork(lambda: bound, {"REDUCE": "coop"})
    split = DeferredFork(lambda: graph, {"REDUCE": "g2k"}, structural=True)
    split_point = ForkPoint(match=match, options=[unsplit, split], root_op=bound, ctx=point.ctx)
    assert _route_candidates(split_point, db) == [(split, 20.0)]


def test_a_settled_group_is_offered_as_its_joint_arm() -> None:
    """Two equal reads a program or a record settled source are one decision, the joint source arm, exactly as they
    were taken: the replay of a recorded joint route finds its arm on offer, and a settled program never splits the
    group into a single arm and a later fork."""
    from emmy.compiler.pipeline.passes.tile._layout import settled_layouts

    graph = _graph(grouped=True)
    match = Match(graph=graph, root_node_id="y", rule=Rule(name="test", pattern=[]))
    with settled_layouts({"w": "source", "w2": "source"}):
        assert [option.knobs for option in layout_forks(match, graph.nodes["y"])] == [{"LAYOUT@w": "source", "LAYOUT@w2": "source"}]
    with settled_layouts({"w": "source"}):
        assert [option.knobs for option in layout_forks(match, graph.nodes["y"])] == [{"LAYOUT@w": "source"}]
    with settled_layouts({"w": "folded", "w2": "folded"}):
        assert [option.knobs for option in layout_forks(match, graph.nodes["y"])] == [{"LAYOUT@w": "folded"}]


def test_a_layout_arm_is_priced_over_every_reader_it_settles() -> None:
    """The first reader's decision fixes the layout for the program, so its price is the program's: each arm sums the
    rows of every reader still offered the fork, in the layout the arm gives it, and an arm a reader has no row for
    is not priced at all."""
    from dataclasses import replace

    from tests.compiler.terms import projection

    graph = _two_readers()
    root = graph.nodes["y"]
    other = graph.nodes["z"]
    operand, weight = other.op.op.operands  # the second reader computes its operand, so it is another kernel
    computed = projection((operand,), parse_body(f"scaled = negative({', '.join(operand.exposes)})"))
    other.op = replace(other.op, op=contraction("k", computed, (weight, "acc")))
    match = Match(graph=graph, root_node_id="y", rule=Rule(name="test", pattern=[]))
    options = layout_forks(match, root)
    bound = root.op.with_io(graph, root)
    point = ForkPoint(match=match, options=options, root_op=bound, ctx=Context.from_target((7, 0)))
    folded = bound.identity_key(with_io=True)
    source = next(option for option in options if option.knobs.get("LAYOUT@w") == "source")
    source_graph = source.materialize()
    source_node = next(node for node in source_graph.nodes.values() if isinstance(node.op, TileOp))
    source_key = source_node.op.with_io(source_graph, source_node).identity_key(with_io=True)
    other_folded = other.op.with_io(graph, other).identity_key(with_io=True)
    other_source = reader_kernel(graph, other, ("w",)).identity_key(with_io=True)
    assert len({folded, source_key, other_folded, other_source}) == 4

    def prices(rows: dict[str, float]) -> dict[str, float]:
        db = SearchDB()
        for kernel, us in rows.items():
            db.record_kernel(stored_kernel(kernel))
            db.record_perf(point.ctx, kernel, bindings={}, knobs={"WORK": "t32"}, status="ok", us=us)
        return {option.knobs["LAYOUT@w"]: us for option, us in _layout_candidates(point, db)}

    # The root alone prefers the source layout; the program does not.
    assert prices({folded: 10.0, source_key: 7.0, other_folded: 5.0, other_source: 20.0}) == {"folded": 15.0, "source": 27.0}
    # A reader with no row in a layout leaves that arm unpriced, whatever the root's own row says.
    assert prices({folded: 10.0, source_key: 7.0, other_folded: 5.0}) == {"folded": 15.0}
    assert prices({folded: 10.0, source_key: 7.0}) == {}


def test_a_reader_still_to_cut_prices_a_layout_arm_by_the_cut_recorded_on_it() -> None:
    """A reader whose placement is still open meets its cut fork before its layout fork, as it stands, so the compile
    never forms it whole in the arm's layout: the cut recorded on it there is what prices the arm for it."""
    from dataclasses import replace

    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden import evidence_scope
    from emmy.compiler.pipeline.search.inventory import KernelInventory, record_routing
    from tests.compiler.terms import projection

    graph = _two_readers()
    other = graph.nodes["z"]
    operand, weight = other.op.op.operands  # the second reader computes its operand, so it has a cut to take
    computed = projection((operand,), parse_body(f"scaled = negative({', '.join(operand.exposes)})"))
    other.op = replace(other.op, op=contraction("k", computed, (weight, "acc")))
    ctx = Context.from_target((7, 0))
    # A cut rewrites the Loop kernel a tile was lifted from, so both readers come from the lift.
    for node in (graph.nodes["y"], other):
        node.op = LoopOp(body=node.op.loop_body)
    graph = Pipeline.build(["tile/lift"]).run(graph, ctx=ctx, db=None)
    # What a recording leaves: the second reader cut, its pieces in the source layout, every kernel measured.
    db = SearchDB()
    inventory = KernelInventory(on_routing=lambda parent, arm, pieces, _ids: record_routing(db, parent, arm, pieces))
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams  # noqa: PLC0415

    reader = graph.nodes["z"]
    seam = next(seam for seam in cuttable_seams(reader.op.with_io(graph, reader)) if seam.target is not None)
    with evidence_scope([]), pinned_knobs({seam.spelling: "cut", "LAYOUT@w": "source"}):
        recorded = Pipeline.build(["tile/cut"]).with_strategies(inventory).run(graph.copy(), ctx=ctx)

    def measure(tile) -> None:
        kernel = kernel_row(tile)
        db.record_kernel(kernel)
        db.record_perf(ctx, kernel.exact_identity, bindings={}, knobs={"WORK": "t32"}, status="ok", us=5.0)

    for node in recorded.nodes.values():
        if isinstance(node.op, TileOp):
            measure(node.op.with_io(recorded, node))
    root = graph.nodes["y"]
    match = Match(graph=graph, root_node_id="y", rule=Rule(name="test", pattern=[]))
    options = layout_forks(match, root)
    point = ForkPoint(match=match, options=options, root_op=root.op.with_io(graph, root), ctx=ctx)
    source = next(option for option in options if option.knobs.get("LAYOUT@w") == "source").materialize()
    node = next(node for node in source.nodes.values() if isinstance(node.op, TileOp))
    root_in_source = node.op.with_io(source, node).identity_key(with_io=True)
    db.record_kernel(stored_kernel(root_in_source))
    db.record_perf(ctx, root_in_source, bindings={}, knobs={"WORK": "t32"}, status="ok", us=5.0)
    # The root in the source layout and the reader's cut are measured; the root folded is not.
    assert [(option.knobs, us) for option, us in _layout_candidates(point, db)] == [({"LAYOUT@w": "source"}, 15.0)]


def test_strict_placement_replays_a_measured_source_layout_continuation() -> None:
    from dataclasses import replace

    from emmy import config
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden import evidence_scope
    from emmy.compiler.pipeline.search.inventory import KernelInventory, record_routing
    from tests.compiler.terms import projection

    graph = _graph()
    root = graph.nodes["y"]
    operand, weight = root.op.op.operands
    computed = projection((operand,), parse_body(f"scaled = negative({', '.join(operand.exposes)})"))
    root.op = replace(root.op, op=contraction("k", computed, (weight, "acc")))
    ctx = Context.from_target((7, 0))
    db = SearchDB()
    inventory = KernelInventory(on_routing=lambda parent, arm, pieces, _ids: record_routing(db, parent, arm, pieces))
    pipeline = Pipeline.build(["tile/cut"])
    with evidence_scope([]), pinned_knobs({"PLACE": "fuse", "LAYOUT@w": "source"}):
        recorded = pipeline.with_strategies(inventory).run(graph.copy(), ctx=ctx)
    node = next(node for node in recorded.nodes.values() if isinstance(node.op, TileOp))
    kernel = kernel_row(node.op.with_io(recorded, node))
    db.record_kernel(kernel)
    db.record_perf(
        ctx,
        kernel.exact_identity,
        bindings={},
        knobs={"WORK": "t32"},
        status="ok",
        us=17.0,
    )
    with evidence_scope([]), config.strict_evidence_override(True):
        replayed = pipeline.run(graph.copy(), ctx=ctx, db=db)
    actual = next(node for node in replayed.nodes.values() if isinstance(node.op, TileOp))
    assert actual.op.with_io(replayed, actual).identity_key(with_io=True) == kernel.exact_identity
    assert {name for name, _op in replayed.loadable_constants()} == {"w__source"}


def test_layout_pin_selects_a_weight_storage_choice() -> None:
    graph = _graph()
    match = Match(graph=graph, root_node_id="y", rule=Rule(name="test", pattern=[]))
    with pinned_knobs({"LAYOUT@w": "source"}):
        assert [option.knobs for option in layout_forks(match, graph.nodes["y"])] == [{"LAYOUT@w": "source"}]
    with pinned_knobs({"LAYOUT@w": "folded"}):
        assert [option.knobs for option in layout_forks(match, graph.nodes["y"])] == [{"LAYOUT@w": "folded"}]
    grouped = _graph(grouped=True)
    group_match = Match(graph=grouped, root_node_id="y", rule=Rule(name="test", pattern=[]))
    with pinned_knobs({"LAYOUT@w": "source", "LAYOUT@w2": "source"}):
        assert [option.knobs for option in layout_forks(group_match, grouped.nodes["y"])] == [{"LAYOUT@w": "source", "LAYOUT@w2": "source"}]
    assert unreproducible_pin_flag({"LAYOUT@w": "source"}, [{}], placement_knobs=[{"LAYOUT@w": "source"}]) is None
    assert unreproducible_pin_flag({"LAYOUT@w": "source"}, [{}], placement_knobs=[{"LAYOUT@w": "folded"}])
