"""Give every load of a kernel the type of the buffer it reads.

A Loop IR body says what it computes and not, by itself, how wide: the type of a buffer is on the graph's tensor.
Once the loops are fused, what a kernel still loads is storage another kernel or the program wrote, at that
tensor's type. The load says so here, in the kernel's body and in the subroutines it keeps, so the body is the whole
computation: the normal form reads a sum's width off its operands (a typed zero added to a value of its own type
is that value), and a seam's type is read off the seam.

A load fusion turns into a call names no storage, and needs no type. A load that says another type than its
buffer's is an error: the two are one fact, and the kernel's body is where it is read.

The loops of a region are typed where the region is joined (``_region.build_merged_region``), so a merged kernel is
formed once, from loads that say their types. This rule types the loops no region took, and a cut types the loads of
its workspaces (``_subroutine.realize``).
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import typed
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped

PATTERN = [Pattern("root", LoopOp)]


def rewrite(match: Match, root: Node) -> LoopOp:
    op: LoopOp = root.op
    types = {name: tensor.dtype for name in root.inputs if (tensor := match.graph.buffer(name)) is not None}
    body = typed(op.body, types)
    if body == op.body:
        raise RuleSkipped("every load says its type")
    return replace(op, body=body)
