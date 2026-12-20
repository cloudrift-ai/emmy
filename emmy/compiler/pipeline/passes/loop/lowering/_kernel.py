"""What every lowering rule writes: one loop a dimension, and the fragment that holds the kernel in place of its op."""

from __future__ import annotations

from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import Axis, Loop, LoopOp
from emmy.compiler.ir.stmt import Body


def axes_of(shape) -> tuple[Axis, ...]:
    """One axis a dimension of ``shape``, ``a0`` outermost."""
    return tuple(Axis(name=f"a{i}", extent=dim) for i, dim in enumerate(shape))


def lowered(graph: Graph, root: Node, axes: tuple[Axis, ...], body, *, fragment: Graph | None = None, into: str | None = None) -> Graph:
    """The fragment that replaces ``root``: ``body`` inside one loop an axis of ``axes``, the outermost first, as the
    kernel ``loop_{root.id}`` that writes ``root``'s output, and an input of every buffer it loads. ``fragment`` holds
    what the kernel reads that is no buffer of ``graph``. ``into`` is a buffer the kernel stores into in place: the
    output is its memory."""
    for axis in reversed(axes):
        body = (Loop(axis=axis, body=body),)
    kernel = LoopOp(body=Body(body))
    fragment = Graph() if fragment is None else fragment
    for name in kernel.inputs:
        if name not in fragment.nodes:
            tensor = graph.buffer(name)
            fragment.add_node(InputOp(), [], Tensor(name, tensor.shape, tensor.dtype), node_id=name)
    out = root.output
    output = Tensor(out.name, out.shape, out.dtype, alias=into)
    fragment.outputs = [fragment.add_node(kernel, [*kernel.inputs, *filter(None, (into,))], output, node_id=f"loop_{root.id}")]
    return fragment
