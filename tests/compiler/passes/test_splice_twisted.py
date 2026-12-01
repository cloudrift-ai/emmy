"""Cut pieces holding a twisted fold are spliced like any other: no carrier is refused or left apart. Welford's is the
hard one — its count and running mean are states the two-pass form never had."""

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
from tests.compiler.passes.test_twisted_rewrite import _mean_of_sum, _rewrite, _sum_sq_dev, _sum_x, _twisted_folds
from tests.compiler.terms import projection, reduction, slab

_INPUTS = {"x": Tensor("x", (4, 128), "f32"), "inv_n": Tensor("inv_n", (), "f32")}


def _variance() -> tuple:
    """The Welford fold of one row and its kernel's axis table."""
    return _rewrite(_sum_x(), _mean_of_sum(), _sum_sq_dev())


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
    """A variance two contractions read, the first squared into an output of its own."""
    variance, axes = _variance()
    p = reduction("j", (variance, slab("uval", "u", "a0", "j")), "p__v = multiply(uval, acc1)", ("p",))
    q = reduction("l", (variance, slab("vval", "v", "a0", "l")), "q__v = multiply(vval, acc1)", ("q",))
    root = projection((projection((p,), "squared = multiply(p, p)"), q), (), ("squared", "q"))
    tile = TileOp(
        op=root,
        axes=(*axes, Axis("j", 8), Axis("l", 16)),
        place=Placement(free=(axes[0],)),
        output_specs=(OutputSpec(*parse_body("out1[a0] = squared")), OutputSpec(*parse_body("out2[a0] = q"))),
    )
    inputs = {**_INPUTS, "u": Tensor("u", (4, 8), "f32"), "v": Tensor("v", (4, 16), "f32")}
    return _graph(tile, inputs, [Tensor("out1", (4,), "f32"), Tensor("out2", (4,), "f32")])


@pytest.mark.parametrize("cut_variance", [False, True], ids=["inside", "cut"])
def test_readers_of_a_variance_join(cut_variance: bool) -> None:
    """Joined, one piece computes both readers and the variance they share; with the variance cut too, it is a piece
    of its own and the joined one reads it."""
    graph, node = _two_readers()
    seams = cuttable_seams(node.op)
    (pair,) = join_pairs(seams)
    variance = [seam for seam in seams if seam.node.twist is not None] if cut_variance else []
    pieces = _realized(graph, node, (*variance, *pair), (pair,))
    assert len(pieces) == 2 + cut_variance
    assert [recipe for piece in pieces for recipe in _recipes(piece)] == ["welford"], "the variance is computed once"


def test_a_joined_output_may_be_guarded_by_a_variance() -> None:
    """The guard's reduction joins the output's piece without being part of the seam that was cut."""
    tile = case_target_tile("fused/softmax-pair-join-sm70.json")
    variance, _ = _variance()
    variance = variance.rewrite(lambda name: name if name == "a0" else f"w_{name}")
    lift, bound = tile.op.lift, len(tile.op.bindings)
    params = (*lift.params[:bound], *variance.exposes, *lift.params[bound:])
    guard = apply("greater", Var(variance.exposes[-1]), Literal(0.0))
    tile = replace(
        tile,
        op=tile.op.replace(operands=(*tile.op.operands, variance), lift=Lambda(params, lift.body, (*lift.results, *variance.exposes))),
        axes=(*tile.axes, Axis("w_a1", 128)),
        output_specs=tuple(replace(spec, when=guard) if spec.write.output == "softmax_1" else spec for spec in tile.output_specs),
    )
    inputs = {**tile.inputs, "w_x": Tensor("w_x", (32, 128), "f32"), "w_inv_n": Tensor("w_inv_n", (), "f32")}
    graph, node = _graph(tile, inputs, list(tile.outputs.values()))
    pair = next(pair for pair in join_pairs(cuttable_seams(node.op)) if any(spec.write.output == "softmax_1" for spec in pair[1].owned[1]))
    assert any("welford" in _recipes(piece) for piece in _realized(graph, node, pair, (pair,)))


def test_sibling_variances_are_one_piece() -> None:
    variance, axes = _variance()
    graph = Graph()
    for name, tensor in _INPUTS.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    for name in ("a", "b"):
        stores = (OutputSpec(*parse_body(f"{name}[a0] = acc1")),)
        piece = TileOp(op=variance, axes=axes, place=Placement(free=(axes[0],)), output_specs=stores)
        graph.add_node(piece, list(_INPUTS), Tensor(name, (4,), "f32"), node_id=name)
    graph.inputs, graph.outputs = list(_INPUTS), ["a", "b"]
    node = graph.nodes["a"]
    _fuse_sibling_producers(graph, {"a": "PLACE@a", "b": "PLACE@b"}, node.op.with_io(graph, node))
    (piece,) = _kernels(graph)
    assert _recipes(piece) == ["welford"]
