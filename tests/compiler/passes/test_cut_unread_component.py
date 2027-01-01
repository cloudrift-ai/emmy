"""A cut builds no piece nothing reads.

A piece stores one subroutine's value in a workspace, and every call of that subroutine becomes a load of it. Several
seams cut in one decision read each other: a subroutine cut inside another cut subroutine is loaded by that one's
piece, and a piece joined with an output region is spliced into the region's. A workspace none of the pieces loads is
what the CUDA backend's liveness plan refuses: "scratch buffer … has no consuming launch (dead scratch)", which kills
the candidate before it is ever measured.

The oracle is the backend's own precondition, asked of the fragment the cut builds: every buffer a piece writes has a
reader.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Accum, Call, Load, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, join_pairs, realize
from emmy.compiler.tensor import Tensor


def _loaded(tile: TileOp) -> set[str]:
    """The buffers this piece's LAUNCH reads — its lowered body's loads.

    Not the graph node's input list: what reaches the backend's liveness plan is the launch's arguments, which is
    this.
    """
    names: set[str] = set()
    pending = list(tile.op.lower(frozenset(axis.name for axis in tile.place.free), tile.output_specs, tile.axes))
    while pending:
        stmt = pending.pop()
        if isinstance(stmt, Load):
            names.add(stmt.input)
        pending.extend(inner for body in stmt.nested() for inner in body)
    return names


def _unread(fragment: Graph, node: Node) -> list[str]:
    """The buffers a piece of ``fragment`` writes and no piece loads. The kernel's own outputs leave the fragment,
    under their own names or the temporary ones the splice redirects; everything else a piece writes is scratch,
    which the backend plans a live interval for and refuses without a reader."""
    pieces = [piece for piece in fragment.nodes.values() if isinstance(piece.op, TileOp)]
    read = set().union(*(_loaded(piece.op) for piece in pieces))
    written = {tensor.name for piece in pieces for tensor in piece.outputs}
    return sorted(written - read - set(node.buffer_names()) - set(fragment.outputs))


def _normed(at: str, name: str) -> str:
    """One cell of ``x`` over the RMS of its row, in names of ``name``: what three places of the kernel compute."""
    return f"""
        for {name}a in 0..8:
            f32 {name}x = load x[i, {name}a]
            {name}q = {name}x * {name}x
            {name}s <- add({name}s, {name}q) over {name}a
        {name}r = rsqrt({name}s)
        f32 {name}c = load x[i, {at}]
        {name} = {name}c * {name}r"""


def _projected(name: str) -> str:
    """The product of the normalized row ``i`` and column ``j`` of ``w``."""
    inner = _normed(f"{name}k", f"{name}n").replace("\n", "\n    ")
    return f"""
        for {name}k in 0..8:{inner}
            f32 {name}w = load w[{name}k, j]
            {name}p = {name}n * {name}w
            {name} <- add({name}, {name}p) over {name}k"""


#: The front of a Gated DeltaNet layer, cut down: the normalized input is stored, and its projection is read twice, by
#: a kernel's output of its own and under a weight. The projection folds the RMS norm, which folds the row statistic.
_FRONT = f"""
for i in 0..4:
    for k in 0..8:{_normed("k", "n")}
        normed[i, k] = n
for i in 0..4:
    for j in 0..6:{_projected("s")}
        e = exp(s)
        gate[i, j] = e
for i in 0..4:
    for j in 0..6:{_projected("t")}
        f32 h = load history[i, j]
        o = t * h
        out[i, j] = o
"""
_SHAPES = {"x": (4, 8), "w": (8, 6), "history": (4, 6), "normed": (4, 8), "gate": (4, 6), "out": (4, 6)}


def _front() -> TileOp:
    kernel = LoopOp(body=parse_body(_FRONT))
    held = {side: {name: Tensor(name, _SHAPES[name], "f32") for name in getattr(kernel, side)} for side in ("inputs", "outputs")}
    kernel = replace(kernel, **held)
    return replace(lift_kernel(kernel), loop=kernel, inputs=dict(kernel.inputs), outputs=dict(kernel.outputs))


def _called(seam, seams) -> list:
    """The seams among ``seams`` that ``seam``'s subroutine calls, in call order."""
    return [other for call in seam.target.body.iter_of_type(Call) for other in seams if other.target == call.target]


@pytest.mark.parametrize("variant", ["nested", "joined"])
def test_a_seam_inside_a_cut_reduction_leaves_no_unread_piece(variant) -> None:
    """The projection is cut with the norm it folds, and with a third seam: the row statistic the norm calls, or an
    output region joined with the projection. Each workspace is loaded by the piece of the seam that called it, and
    the joined piece stores the region's output beside the projection's workspace."""
    tile = _front()
    seams = cuttable_seams(tile)
    (projection,) = (
        seam
        for seam in seams
        if seam.target is not None
        and isinstance(seam.target.body.definitions[seam.target.result], Accum)
        and "w" in seam.target.buffers
        and "history" not in seam.target.buffers
    )
    (normed,) = _called(projection, seams)
    joins = tuple(pair for pair in join_pairs(tile, seams) if pair[0] is projection)[:1]
    assert joins, "the projection and an output region that reads the norm must be a joined pair"
    if variant == "nested":
        chosen, joins = (projection, normed, _called(normed, seams)[0]), ()
    else:
        chosen = (projection, normed, joins[0][1])
    graph = Graph()
    for name, tensor in tile.inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    outputs = list(tile.outputs.values())
    graph.add_node(tile, list(tile.inputs), outputs=outputs, node_id=outputs[0].name)
    graph.inputs, graph.outputs = list(tile.inputs), [tensor.name for tensor in outputs]
    node = graph.nodes[outputs[0].name]

    fragment = realize(node, chosen, joins=joins)
    pieces = [piece for piece in fragment.nodes.values() if isinstance(piece.op, TileOp)]
    assert len(pieces) == (4 if variant == "nested" else 3), "a piece per seam, the joined two as one, and the rest"
    dead = _unread(fragment, node)
    assert not dead, f"the cut wrote workspaces no launch reads: {dead}"
