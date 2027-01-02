"""Lower a symbolic ``RangeOp`` to a ``LoopOp`` that writes each element's index.

A static range folds to a constant before this stage; a symbolic one has no value until the launch binds its
length, so it is a loop over that length whose cell stores its own coordinate.
"""

from __future__ import annotations

from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import Write
from emmy.compiler.ir.stmt import Let
from emmy.compiler.ir.tensor.ir import RangeOp
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.loop.lowering._kernel import axes_of, lowered

PATTERN = [Pattern("root", RangeOp)]


def rewrite(match: Match, root: Node) -> Graph:
    if root.op.length is None:
        raise RuleSkipped("a static range folds to a constant")
    body = (Let("v", Var("a0"), dtype=get_dtype(root.op.dtype)), Write(output=f"loop_{root.id}", index=(Var("a0"),), values=("v",)))
    return lowered(match.graph, root, axes_of((root.op.length,)), body)
