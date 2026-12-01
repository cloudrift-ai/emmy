"""Cut pieces holding a twisted fold are spliced like any other: no carrier is refused or left apart."""

from __future__ import annotations

from dataclasses import replace

import pytest

from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Literal, Var, apply
from emmy.compiler.ir.pure import Lambda
from emmy.compiler.ir.schedule import Placement
from emmy.compiler.ir.stmt import OutputSpec, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Match, Rule
from emmy.compiler.pipeline.passes.tile._cut import _fuse_sibling_producers, cuttable_seams, join_pairs, realize
from tests.compiler.helpers import case_target_tile
from tests.compiler.passes.test_twisted_rewrite import _rewrite, _row_max, _sum_exp_shifted, _twisted_folds
from tests.compiler.terms import projection, reduction, slab

_INPUTS = {"x": Tensor("x", (4, 128), "f32")}


def _statistic() -> tuple:
    """The softmax pair of one row and its kernel's axis table."""
    return _rewrite(_row_max(), _sum_exp_shifted())


def _graph(tile: TileOp, inputs: dict, outputs: list[Tensor]) -> tuple[Graph, object]:
    graph = Graph()
    for name, tensor in inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    graph.add_node(tile, list(inputs), outputs=outputs, node_id=outputs[0].name)
    graph.inputs, graph.outputs = list(inputs), [tensor.name for tensor in outputs]
    node = graph.nodes[outputs[0].name]
    node.op = tile.with_io(graph, node)
    return graph, node


def _kernels(graph: Graph) -> list[TileOp]:
    return [node.op for node in graph.nodes.values() if isinstance(node.op, TileOp)]


def _realized(graph: Graph, node, seams, joins) -> list[TileOp]:
    match = Match(graph=graph, root_node_id=node.id, rule=Rule(name="test", pattern=[]))
    return _kernels(realize(match, node, seams, joins=joins))


def _recipes(tile: TileOp) -> list[str]:
    return sorted(fold.twist.recipe.name for fold in _twisted_folds(tile.op))


def _two_readers() -> tuple[Graph, object]:
    """A statistic two contractions read, the first squared into an output of its own."""
    statistic, axes = _statistic()
    p = reduction("j", (statistic, slab("uval", "u", "a0", "j")), "p__v = multiply(uval, acc1)", ("p",))
    q = reduction("l", (statistic, slab("vval", "v", "a0", "l")), "q__v = multiply(vval, acc1)", ("q",))
    root = projection((projection((p,), "squared = multiply(p, p)"), q), (), ("squared", "q"))
    tile = TileOp(
        op=root,
        axes=(*axes, Axis("j", 8), Axis("l", 16)),
        place=Placement(free=(axes[0],)),
        output_specs=(OutputSpec(*parse_body("out1[a0] = squared")), OutputSpec(*parse_body("out2[a0] = q"))),
    )
    inputs = {**_INPUTS, "u": Tensor("u", (4, 8), "f32"), "v": Tensor("v", (4, 16), "f32")}
    return _graph(tile, inputs, [Tensor("out1", (4,), "f32"), Tensor("out2", (4,), "f32")])


@pytest.mark.parametrize("cut_statistic", [False, True], ids=["inside", "cut"])
def test_readers_of_a_statistic_join(cut_statistic: bool) -> None:
    """Joined, one piece computes both readers and the statistic they share; with the statistic cut too, it is a piece
    of its own and the joined one reads it."""
    graph, node = _two_readers()
    seams = cuttable_seams(node.op)
    (pair,) = join_pairs(seams)
    statistic = [seam for seam in seams if seam.node.twist is not None] if cut_statistic else []
    pieces = _realized(graph, node, (*statistic, *pair), (pair,))
    assert len(pieces) == 2 + cut_statistic
    assert [recipe for piece in pieces for recipe in _recipes(piece)] == ["softmax"], "the statistic is computed once"


def test_a_joined_output_may_be_guarded_by_a_statistic() -> None:
    """The guard's reduction joins the output's piece without being part of the seam that was cut."""
    tile = case_target_tile("fused/softmax-pair-join-sm70.json")
    statistic, _ = _statistic()
    statistic = statistic.rewrite(lambda name: name if name == "a0" else f"w_{name}")
    lift, bound = tile.op.lift, len(tile.op.bindings)
    params = (*lift.params[:bound], *statistic.exposes, *lift.params[bound:])
    guard = apply("greater", Var(statistic.exposes[-1]), Literal(0.0))
    tile = replace(
        tile,
        op=tile.op.replace(operands=(*tile.op.operands, statistic), lift=Lambda(params, lift.body, (*lift.results, *statistic.exposes))),
        axes=(*tile.axes, Axis("w_a1", 128)),
        output_specs=tuple(replace(spec, when=guard) if spec.write.output == "softmax_1" else spec for spec in tile.output_specs),
    )
    inputs = {**tile.inputs, "w_x": Tensor("w_x", (32, 128), "f32")}
    graph, node = _graph(tile, inputs, list(tile.outputs.values()))
    pair = next(pair for pair in join_pairs(cuttable_seams(node.op)) if any(spec.write.output == "softmax_1" for spec in pair[1].owned[1]))
    # The joined output's own pair of softmaxes, and the guard's.
    assert ["softmax"] * 3 in [_recipes(piece) for piece in _realized(graph, node, pair, (pair,))]


def test_sibling_statistics_are_one_piece() -> None:
    statistic, axes = _statistic()
    graph = Graph()
    for name, tensor in _INPUTS.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    for name in ("a", "b"):
        stores = (OutputSpec(*parse_body(f"{name}[a0] = acc1")),)
        piece = TileOp(op=statistic, axes=axes, place=Placement(free=(axes[0],)), output_specs=stores)
        graph.add_node(piece, list(_INPUTS), Tensor(name, (4,), "f32"), node_id=name)
    graph.inputs, graph.outputs = list(_INPUTS), ["a", "b"]
    node = graph.nodes["a"]
    _fuse_sibling_producers(graph, {"a": "PLACE@a", "b": "PLACE@b"}, node.op.with_io(graph, node))
    (piece,) = _kernels(graph)
    assert _recipes(piece) == ["softmax"]
