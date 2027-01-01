"""Focused tests for program-backed golden enumeration."""

import textwrap
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.schedule import Placement
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.fork import DeferredFork, Fork
from emmy.compiler.pipeline.pipeline import ForkPoint
from emmy.compiler.pipeline.schedule import ScheduleLeaf
from emmy.compiler.pipeline.search import features
from emmy.compiler.pipeline.search.features import Featurizer, structure_features
from emmy.compiler.pipeline.search.ranking import _place_ballot, enumerate_graph
from emmy.compiler.tensor import Tensor
from tests.compiler.terms import contraction, projection, slab


@dataclass(frozen=True)
class _EmptyBranch(Fork):
    knobs: dict = field(default_factory=dict)
    is_leaf = False

    def expand(self):
        return []


def _ballot(monkeypatch, pieces: dict[int, tuple[tuple[str, str], ...]], rows: list[dict]):
    """Fake leaves whose expansion is the ``(piece, identity)`` kernels each arm leaves, read through
    ``kernel_pieces``."""
    monkeypatch.setattr(
        features, "kernel_pieces", lambda left: [(SimpleNamespace(identity_key=lambda key=key, **_: key), False) for _, key in left]
    )
    return [DeferredFork(lambda i=i: pieces.get(i, ()), knobs=row) for i, row in enumerate(rows)]


@pytest.mark.parametrize("complete_offered", [False, True])
def test_placement_labels_prefer_the_complete_natural_arm(monkeypatch, complete_offered):
    """A golden that left ``left``, ``right`` and the piece ``rest``: each single seam carving one of them is
    positive, and a natural arm leaving exactly that kernel set is positive instead of them. An arm's label is the
    seams it cuts."""
    rows = [{"PLACE": "fuse"}, {"PLACE@left": "cut"}, {"PLACE@right": "cut"}]
    pieces = {1: (("k__place_l", "left"), ("k", "k_left")), 2: (("k__place_r", "right"), ("k", "k_right"))}
    if complete_offered:
        rows.append({"PLACE@left": "cut", "PLACE@right": "cut"})
        pieces[3] = (("k__place_l", "left"), ("k__place_r", "right"), ("k", "rest"))
    leaves = _ballot(monkeypatch, pieces, rows)
    pending = Counter({"left": 1, "right": 1, "rest": 1})

    positives, labels, carved = _place_ballot(leaves, rows, "k", pending, frozenset())

    assert labels == ["fuse", "left", "right", *(["left right"] if complete_offered else [])]
    assert positives == ([3] if complete_offered else [1, 2])
    assert carved[1] == Counter({"left": 1}) and carved[0] is None


def test_placement_labels_require_pending_pieces_with_multiplicity(monkeypatch):
    """An arm is positive only when every piece it carves is still pending, as many times as it carves it — or is
    a kernel the golden cut in its turn, whose own fork carries the chain on; the kernels it leaves outside the set
    carry the walk on. A kernel that is itself a pending piece stays whole."""
    rows = [{"PLACE": "fuse"}, {"PLACE@a": "cut"}, {"PLACE@c": "cut"}, {"PLACE@a": "cut", "PLACE@a2": "cut"}, {"PLACE@p": "cut"}]
    pieces = {
        1: (("k__place_a", "a"), ("k", "k_a")),
        2: (("k__place_c", "c"), ("k", "k_c")),
        3: (("k__place_a", "a"), ("k__place_a2", "a"), ("k", "k_aa")),
        4: (("k__place_p", "parent"), ("k", "k_p")),
    }
    leaves = _ballot(monkeypatch, pieces, rows)
    pending = Counter({"a": 1, "b": 1, "rest": 1})

    positives, _labels, _carved = _place_ballot(leaves, rows, "k", pending, frozenset({"parent"}))
    assert positives == [1, 4]
    assert _place_ballot(leaves, rows, "k", Counter({"a": 2, "rest": 1}), frozenset())[0] == [1, 3]
    assert _place_ballot(leaves, rows, "k", Counter({"c": 1}), frozenset())[0] == [2]
    assert _place_ballot(leaves, rows, "rest", pending, frozenset())[0] == [0], "a pending kernel stays whole"
    assert _place_ballot(leaves, rows, "k", None, frozenset())[0] == [0], "no cut recorded: fuse"
    assert _place_ballot(leaves, rows, "k", Counter({"z": 1}), frozenset())[0] == [], "the recorded set is out of reach"


def test_enumeration_skips_an_empty_pinned_branch(monkeypatch) -> None:
    row = {"WORK": "w1x1", "TILE": "mma"}
    live = ScheduleLeaf(schedule=None, row=row, inherited_knobs={}, materialize=lambda schedule, knobs: None, pool_id="k")

    def resolve(_self, graph, decide):
        assert decide(ForkPoint(match=None, options=[_EmptyBranch(), live], root_op=None, ctx=None)) is live
        return graph, []

    monkeypatch.setattr("emmy.compiler.pipeline.pipeline.Run.resolve", resolve)

    candidates = enumerate_graph(Graph(), Context.from_target((8, 0)))

    assert candidates.rows == [row]


@pytest.mark.parametrize("cells, schedules", [(1, 1), (4, 3), (4096, 4)])
def test_a_kernel_with_one_thread_setting_is_enumerated(cells, schedules) -> None:
    """A row leaves out every knob its kernel has one value for, the threads of a pointwise kernel among them, so what
    makes it a schedule row is the fork that offers it and no knob it names."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (cells,)), node_id="x")
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("y", (cells,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]

    rows = enumerate_graph(graph, Context.from_target((9, 0))).rows

    assert len(rows) == schedules and not any("WORK" in row for row in rows)


def test_a_cut_arm_is_featurized_by_its_work_against_the_whole_kernels() -> None:
    """``P_trips_ratio`` reads the work a candidate's kernels do against the kernel the fork decides: a schedule
    row, or the arm that keeps the kernel whole, sits at 1; an arm whose pieces together do less work, below it."""
    m, n, k = Axis("m", 4), Axis("n", 8), Axis("k", 16)
    product = contraction(k, slab("a", "x", "m", "k"), (slab("b", "w", "k", "n"), "acc"))
    whole = TileOp(op=product, place=Placement(free=(m, n)), axes=(m, n, k))
    short = Axis("k", 4)
    shorter = contraction(short, slab("a", "x", "m", "k"), (slab("b", "w", "k", "n"), "acc"))
    small = TileOp(op=shorter, place=Placement(free=(m, n)), axes=(m, n, short))
    featurizer = Featurizer({})

    assert featurizer.features(whole)["P_trips_ratio"] == 1.0
    assert featurizer.features(whole, pieces=whole)["P_trips_ratio"] == 1.0
    row = featurizer.features(whole, pieces=small)
    assert 0 < row["P_trips_ratio"] < 1 and row["P_sum_ext_trips"] == row["P_max_ext_trips"] > 0

    # Beside the other arms of its fork the kernel kept whole says what the cut would save, and the cut that it leaves least.
    kept, cut = featurizer.arms(whole, [({"PLACE": "fuse"}, whole), ({"PLACE@v_1": "cut"}, small)])
    assert kept["P_trips_over_least"] == 1 / row["P_trips_ratio"] and kept["P_varying_over_least"] > 1
    assert cut["P_trips_over_least"] == cut["P_varying_over_least"] == 1.0
    assert "P_trips_over_least" not in featurizer.arms(whole, [({}, whole), ({"REDUCE": "g2k"}, small)])[0]


def test_work_counts_a_statement_only_as_often_as_its_value_changes() -> None:
    """``S_ext_varying_trips`` charges a statement the loops it depends on: a contraction inside an output loop it
    does not read is a row of work there and a matrix under ``S_ext_trips``, which is what tells a rank-one step
    from a dense one, whose contraction reads both output axes."""
    step = """
        for t in 0..4:
          for i in 0..8:
            for j in 0..8:
              for k in 0..8:
                a = load w[{index}]
                p = load s[t - 1, k, j]
                x = a * p
                acc <- add(acc, x) over k
              s[t, i, j] = acc
        """
    rank_one = structure_features(parse_body(textwrap.dedent(step.format(index="t, k"))))
    dense = structure_features(parse_body(textwrap.dedent(step.format(index="t, i, k"))))

    assert rank_one["S_ext_trips"] == dense["S_ext_trips"] == 4 * 8 * 8 * (4 * 8 + 1)
    # Rank-one: the load runs per (t, k), the product per (t, j, k), the state's write per (t, i, j).
    assert rank_one["S_ext_varying_trips"] == 4 * 8 + 3 * 4 * 8 * 8 + 4 * 8 * 8
    # Dense: the product and its sum run per (t, i, j, k).
    assert dense["S_ext_varying_trips"] == 3 * 4 * 8 * 8 + 2 * 4 * 8 * 8 * 8


def test_placement_separates_contraction_roots_from_equal_loop_histograms() -> None:
    m, n, k = Axis("m", 4), Axis("n", 8), Axis("k", 16)
    b = slab("b", "w", "k", "n")
    product = contraction(k, slab("a", "x", "m", "k"), (b, "acc0"), (b, "acc1"))
    selected = """
        masked = select:
            acc0 when n < 4
            acc1 when 1
        """
    roots = (product, projection((product,), selected, results=("masked", "acc1")))
    tiles = [TileOp(op=root, place=Placement(free=(m, n)), axes=(m, n, k)) for root in roots]
    rows = [Featurizer({}).features(tile, pieces=tile) for tile in tiles]

    assert [row["P_n_whole_contraction_roots"] for row in rows] == [1.0, 0.0]
    # The projection's statements add work; every stamp but the work and the root count agrees.
    varies = ("P_n_whole_contraction_roots", "trips")
    assert {key: value for key, value in rows[0].items() if not any(part in key for part in varies)} == {
        key: value for key, value in rows[1].items() if not any(part in key for part in varies)
    }
