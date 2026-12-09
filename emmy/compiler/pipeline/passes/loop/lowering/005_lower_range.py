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
    length = root.output.shape[0]
    start, step = root.op.start, root.op.step
    if length.is_static and not -(2**31) <= step * (length.as_static() - 1) < 2**31:
        raise ValueError(f"RangeOp {root.id!r}: step * coordinate is index arithmetic and must fit 32 bits")
    axis = Axis(name="a0", extent=length)
    value = Var(axis.name)
    if step != 1:
        value = value * step
    if start != 0:
        value = value + start
    body = (
        Let("v", value, dtype=get_dtype(root.op.dtype)),
        Write(output=f"loop_{root.id}", index=(Var(axis.name),), values=("v",)),
    )
    kernel = LoopOp(body=Body((Loop(axis=axis, body=Body(body)),)))
    frag = Graph()
    out_id = frag.add_node(kernel, [], Tensor(root.output.name, root.output.shape, root.output.dtype), node_id=f"loop_{root.id}")
    frag.outputs = [out_id]
    return frag
