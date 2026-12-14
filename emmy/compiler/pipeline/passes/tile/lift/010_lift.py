"""Lift a ``LoopOp`` completely into one unmapped Fold-tree ``TileOp``.

A kernel that holds what the lift cannot (``_subroutine.forced``) is cut there first, by the cut's own rewrite: that
cut has one arm, so it is no decision. Each piece is a Loop kernel this rule then takes like any other."""

from __future__ import annotations

from emmy.compiler.graph import Node
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.pipeline import Match, Pattern
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._split import add_output_piece, input_fragment, redirects, state_ports
from emmy.compiler.pipeline.passes.tile._subroutine import realize_forced

PATTERN = [Pattern("root", LoopOp)]


def rewrite(match: Match, root: Node, ctx=None):
    del ctx
    from dataclasses import replace  # noqa: PLC0415

    loop: LoopOp = root.op
    if (cut := realize_forced(root, match.graph.buffer)) is not None:
        fragment, match.output = cut
        return fragment
    tile = lift_kernel(loop)
    if not tile.carries:
        return replace(tile, loop=loop, outputs={root.output.name: root.output})
    # A carried state: the kernel stores it (``TileOp.states``), and the classic schedule realizes it
    # as a buffer the kernel owns — so the node gains that port here, a splice where every other
    # lift is a rebind — which threads the loop op in as the tile's ``source``, so the splice does the
    # same. Register storage drops the port again.
    ports = tuple(port for port in state_ports(tile, root.id) if port.name not in root.buffer_names())
    lifted = replace(tile, source=loop, loop=loop)
    match.output = redirects(root, "__lifted")
    return add_output_piece(input_fragment(root, match.graph.buffer), root, lifted, list(root.inputs), suffix="__lifted", states=ports)
