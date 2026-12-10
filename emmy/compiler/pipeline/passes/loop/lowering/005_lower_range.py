"""Lower a ``RangeOp`` to a ``LoopOp`` whose cell stores its own coordinate.

A ``RangeOp`` is never a buffer of values: static or symbolic, it is a loop over its length that writes ``start +
step * coordinate``, and fusion carries that expression into every reader. An index or a mask built from one is then
a function of the loop coordinates, which a kernel can reason about where a loaded value says nothing.
"""

from __future__ import annotations

from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import Axis, Loop, LoopOp, Write
from emmy.compiler.ir.stmt import Body, Let
from emmy.compiler.ir.tensor.ir import RangeOp
from emmy.compiler.pipeline import Pattern

PATTERN = [Pattern("root", RangeOp)]


def rewrite(root: Node) -> Graph:
    axis = Axis(name="a0", extent=root.output.shape[0])
    body = (
        Let("v", Var(axis.name) * root.op.step + root.op.start, dtype=get_dtype(root.op.dtype)),
        Write(output=f"loop_{root.id}", index=(Var(axis.name),), values=("v",)),
    )
    kernel = LoopOp(body=Body((Loop(axis=axis, body=Body(body)),)))
    frag = Graph()
    out_id = frag.add_node(kernel, [], Tensor(root.output.name, root.output.shape, root.output.dtype), node_id=f"loop_{root.id}")
    frag.outputs = [out_id]
    return frag
