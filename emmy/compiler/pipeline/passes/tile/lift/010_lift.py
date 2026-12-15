"""Lift a ``LoopOp`` completely into one unmapped Fold-tree ``TileOp``.

The lift holds every kernel fusion makes, its recurrences included: whether one is cut into the kernel of its own
steps is the placement fork's choice, on the lifted kernel (``030_cut``). Where the kernel would run a recurrence with
no grid, in one block (``_subroutine.one_block``), the lift parts it into its output regions and cuts the recurrences
out of a region that still has none (``_subroutine.gridded``): that cut has one arm."""

from __future__ import annotations

from emmy.compiler.graph import Node
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.pipeline import Match, Pattern
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._split import add_output_piece, input_fragment, redirects, state_ports
from emmy.compiler.pipeline.passes.tile._subroutine import gridded, one_block, output_map

PATTERN = [Pattern("root", LoopOp)]


def rewrite(match: Match, root: Node, ctx=None):
    del ctx
    from dataclasses import replace  # noqa: PLC0415

    loop: LoopOp = root.op
    tile = lift_kernel(loop)
    if not tile.own_buffers:
        return replace(tile, loop=loop, outputs={root.output.name: root.output})
    lifted = replace(tile, source=loop, loop=loop)
    held = replace(root, op=lifted)
    if one_block(lifted) and (parted := gridded(held)) is not None:
        # What the lowering lacks is a grid for the kernel that would hold the recurrence: the cut that gives it one
        # is the one arm.
        match.output = output_map(held)
        return parted
    # A buffer of the kernel's own: a state it carries between launches (``TileOp.states``), which the classic
    # schedule realizes as a buffer the kernel owns, or one it stores and loads in one launch. The node gains that
    # port here, a splice where every other lift is a rebind — which threads the loop op in as the tile's
    # ``source``, so the splice does the same. Register storage drops a carried state's port again.
    ports = tuple(port for port in state_ports(tile, root.id) if port.name not in root.buffer_names())
    match.output = redirects(root, "__lifted")
    return add_output_piece(input_fragment(root, match.graph.buffer), root, lifted, list(root.inputs), suffix="__lifted", states=ports)
