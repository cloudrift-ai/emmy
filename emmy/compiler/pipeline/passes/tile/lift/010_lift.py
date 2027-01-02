"""Lift a ``LoopOp`` completely into one unmapped Fold-tree ``TileOp``.

The lift holds every kernel fusion makes, its recurrences included: whether one is cut into the kernel of its own
steps is the placement fork's choice, on the lifted kernel (``030_cut``).

A kernel is lifted from loads that say their buffers' types (``assembly.typed``), as fusion leaves them: a program that
enters here, a stored kernel or Loop IR text, may leave a type unsaid, and a kernel's identity and the names of its
recurrences read the text of its body."""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import typed
from emmy.compiler.pipeline import Match, Pattern
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._split import add_output_piece, input_fragment, redirects, state_ports

PATTERN = [Pattern("root", LoopOp)]


def rewrite(match: Match, root: Node, ctx=None):
    del ctx
    loop: LoopOp = root.op
    types = {name: tensor.dtype for name in root.inputs if (tensor := match.graph.buffer(name)) is not None}
    if (body := typed(loop.body, types)) != loop.body:
        loop = replace(loop, body=body)
    tile = lift_kernel(loop)
    if not tile.own_buffers:
        return replace(tile, outputs={root.output.name: root.output})
    # A buffer of the kernel's own, which it stores and loads again: the node gains its port here, a splice where
    # every other lift is a rebind — which threads the loop op in as the tile's ``source``, so the splice does the
    # same. Register storage drops a state's port again. A buffer the node holds under its own name, a value a kept
    # kernel stores for its later statements, needs none.
    ports = tuple(port for port in state_ports(tile, root.id, root.buffer_names()) if port.name not in root.buffer_names())
    match.output = redirects(root, "__lifted")
    lifted = replace(tile, source=loop)
    return add_output_piece(input_fragment(root, match.graph.buffer), root, lifted, list(root.inputs), suffix="__lifted", states=ports)
