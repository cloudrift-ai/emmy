"""Cut pieces that compute a twisted fold's two passes are spliced like any other, and the piece they make holds the
fold: no carrier is refused or left apart. Welford's is the hard one — its count and running mean are states the
two-pass form never had."""

from __future__ import annotations

from textwrap import indent

import numpy as np
import pytest

from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Literal, Var, apply
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Accum, Body, Call, Cond, Loop, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, join_pairs, realize
from tests.compiler.helpers import case_target_tile
from tests.compiler.ir.stmt import listing
from tests.compiler.passes.test_twisted_rewrite import _twisted_folds


def _variance(x: str = "x", tag: str = "", width: int = 128, row: str = "a0") -> str:
    """The two passes of the variance of row ``row`` of ``x``: a sum, its mean, then the sum of squared deviations
    from it, named ``{tag}acc1``. The lift fuses them into one Welford fold."""
    return listing(
        f"""
        for {tag}a1 in 0..{width}:
            {tag}in0 = load {x}[{row}, {tag}a1]
            {tag}acc0 <- add({tag}acc0, {tag}in0)
        {tag}mean = multiply({tag}acc0, {1 / width!r})
        for {tag}a2 in 0..{width}:
            {tag}in1 = load {x}[{row}, {tag}a2]
            {tag}v0 = subtract({tag}in1, {tag}mean)
            {tag}v1 = multiply({tag}v0, {tag}v0)
            {tag}acc1 <- add({tag}acc1, {tag}v1)
        """
    )


def _rows(*parts: str) -> Body:
    """The statements ``parts`` spell under one row ``a0``."""
    return parse_body("for a0 in 0..4:\n" + indent("\n".join(listing(part) for part in parts), "    "))


def _lifted(body: Body, inputs: dict[str, Tensor], outputs: list[Tensor]) -> Node:
    """The kernel ``body`` spells, lifted, on its node."""
    graph = Graph()
    for name, tensor in inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    graph.add_node(LoopOp(body=body), list(inputs), outputs=outputs, node_id=outputs[0].name)
    graph.inputs, graph.outputs = list(inputs), [tensor.name for tensor in outputs]
    graph = Pipeline.build(["tile/lift"]).run(graph)
    node = graph.nodes[outputs[0].name]
    node.op = node.op.with_io(graph, node)
    return node


def _kernels(graph: Graph) -> list[Node]:
    return [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]


def _recipes(tile: TileOp) -> list[str]:
    return sorted(fold.twist.recipe.name for fold in _twisted_folds(tile.op))


def _variances(seams) -> list:
    """The seams that store a variance: the reductions that call the mean they deviate from."""
    reduces = [seam for seam in seams if seam.target is not None and isinstance(seam.target.body.definitions[seam.target.result], Accum)]
    return [seam for seam in reduces if seam.target.body.iter_of_type(Call)]


def _two_readers() -> Node:
    """A variance two reductions read, the first squared into an output of its own."""
    body = _rows(
        _variance(),
        """
        for j in 0..8:
            uval = load u[a0, j]
            pv = multiply(uval, acc1)
            p <- add(p, pv)
        for l in 0..16:
            vval = load v[a0, l]
            qv = multiply(vval, acc1)
            q <- add(q, qv)
        squared = multiply(p, p)
        out1[a0] = squared
        out2[a0] = q
        """,
    )
    inputs = {"x": Tensor("x", (4, 128), "f32"), "u": Tensor("u", (4, 8), "f32"), "v": Tensor("v", (4, 16), "f32")}
    return _lifted(body, inputs, [Tensor("out1", (4,), "f32"), Tensor("out2", (4,), "f32")])


@pytest.mark.known_gap(
    "inside",
    raises=AssertionError,
    reason=(
        "known gap (#1710, welford): the variance written with a quotient by a literal is not taken for the "
        "Welford fold (tile/_twist.py), so it runs two passes over the row where main runs one; the values are "
        "right"
    ),
)
@pytest.mark.parametrize("cut_variance", [False, True], ids=["inside", "cut"])
def test_readers_of_a_variance_join(cut_variance: bool) -> None:
    """Joined, one piece computes both readers and the variance they share; with the variance cut too, it is a piece
    of its own and the joined one reads it."""
    node = _two_readers()
    seams = cuttable_seams(node.op)
    (pair,) = (pair for pair in join_pairs(node.op, seams) if "u" in pair[0].target.buffers)
    assert pair[1].outputs == ("out2",), "the squared reader's reduction joins the other reader's output"
    variance = [seam for seam in _variances(seams) if set(seam.target.buffers) == {"x"}] if cut_variance else []
    pieces = _kernels(realize(node, (*variance, *pair), joins=(pair,)))
    assert len(variance) == cut_variance and len(pieces) == 2 + cut_variance
    assert [recipe for piece in pieces for recipe in _recipes(piece.op)] == ["welford"], "the variance is computed once"


def test_a_joined_piece_does_not_join_again() -> None:
    """The joined piece stores the subroutine beside the region's output. The same pair joined in it would be the
    piece itself beside a kernel that copies the subroutine out, a decision the cut pass would take without end."""
    node = _two_readers()
    (pair,) = (pair for pair in join_pairs(node.op, cuttable_seams(node.op)) if "u" in pair[0].target.buffers)
    joined = next(piece for piece in _kernels(realize(node, pair, joins=(pair,))) if len(piece.op.output_specs) == 2)
    assert not join_pairs(joined.op, cuttable_seams(joined.op))


def test_a_joined_output_may_be_guarded_by_a_variance() -> None:
    """The guard's reduction joins the output's piece without being part of the seam that was cut."""
    tile = case_target_tile("fused/softmax-pair-join-sm70_xfail_realized.json")
    (row,) = tile.loop.body
    guard = apply("greater", Var("w_acc1"), Literal(0.0))
    guarded = Body(row.body).map(lambda stmt: Cond(guard, (stmt,)) if isinstance(stmt, Write) and stmt.output == "softmax_1" else stmt)
    body = Body((Loop(row.axis, (*parse_body(_variance("w_x", "w_", row=row.axis.name)), *guarded)),))
    node = _lifted(body, {**tile.inputs, "w_x": Tensor("w_x", (32, 128), "f32")}, list(tile.outputs.values()))
    assert [spec.when is not None for spec in node.op.output_specs if spec.write.output == "softmax_1"] == [True]
    pair = next(pair for pair in join_pairs(node.op, cuttable_seams(node.op)) if pair[1].outputs == ("softmax_1",))
    assert "w_x" not in pair[0].target.buffers
    assert any("welford" in _recipes(piece.op) for piece in _kernels(realize(node, pair, joins=(pair,))))


@pytest.mark.parametrize(("width", "welford"), [(64, True), (128, False)], ids=["narrower", "same-width"])
def test_sibling_variances_are_one_piece(width: int, welford: bool) -> None:
    """Two variances cut together read no workspace, so their producers are fused into one kernel, which stores both
    workspaces. Variances of different widths are Welford folds in it again. Two of the same width share their loops
    once spliced, and that fused pair is not recognized as Welford folds: the kernel computes them in two passes."""
    body = _rows(
        _variance(),
        _variance("y", "w_", width),
        """
        for j in 0..8:
            uval = load u[a0, j]
            scaled = multiply(uval, acc1)
            shifted = add(scaled, w_acc1)
            out[a0, j] = shifted
        """,
    )
    inputs = {"x": Tensor("x", (4, 128), "f32"), "y": Tensor("y", (4, width), "f32"), "u": Tensor("u", (4, 8), "f32")}
    node = _lifted(body, inputs, [Tensor("out", (4, 8), "f32")])
    variances = _variances(cuttable_seams(node.op))
    assert len(variances) == 2
    fragment = realize(node, tuple(variances))
    (producer,) = (piece for piece in _kernels(fragment) if len(piece.outputs) == 2)
    assert len(_kernels(fragment)) == 2, "the producer of both workspaces, and the kernel that reads them"
    if welford:
        assert _recipes(producer.op) == ["welford", "welford"]

    tile = producer.op.with_io(fragment, producer)
    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(tuple(dim.as_static() for dim in inputs[name].shape)).astype(np.float32) for name in tile.inputs}
    got = LoopOp(body=tile.loop_body, inputs=tile.inputs, outputs=tile.outputs).forward(*data.values())
    want = [((rows - rows.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) for rows in data.values()]
    for stored, deviations in zip(sorted(got, key=np.sum), sorted(want, key=np.sum), strict=True):
        np.testing.assert_allclose(stored.reshape(4), deviations, rtol=1e-4)
