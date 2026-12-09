"""Lower an additive ``ScanOp`` to a ``LoopOp`` that holds a recurrence over the scan axis.

The running sum is a recurrence whose steps are the positions of the scan axis: each step adds its input to the
step before, from zero. That is the one spelling of a value that reads itself, so fusion merges the sum with its
producer and its readers as it merges any recurrence. The lift reads a recurrence of this shape back as one ordered
reduction that stores every step (``running_sums``).
"""

from __future__ import annotations

from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.elementwise import reduce_canon
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.loop import Assign, Axis, Load, Loop, LoopOp, Write
from emmy.compiler.ir.stmt import Body, Call, Recur, Subroutine, canonical_subroutine
from emmy.compiler.ir.tensor.ir import ScanOp
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped

PATTERN = [Pattern("root", ScanOp)]


def rewrite(match: Match, root: Node) -> Graph | None:
    graph = match.graph
    src_id = root.inputs[0]
    src_node = graph.producer(src_id)
    if src_node is None:
        raise RuleSkipped(f"scan input {src_id!r} no longer in graph")
    src_shape = tuple(src_node.output.shape)
    if not src_shape:
        raise RuleSkipped("scan input is scalar")
    if tuple(root.output.shape) != src_shape or root.output.dtype != src_node.output.dtype:
        raise RuleSkipped("scan must preserve input shape and dtype")
    if reduce_canon(root.op.name) != "add":
        raise RuleSkipped(f"only additive scans are supported, got {root.op.name!r}")

    axis_raw = root.op.axis
    if not isinstance(axis_raw, int) or isinstance(axis_raw, bool):
        raise RuleSkipped(f"scan axis must be a static integer, got {axis_raw!r}")
    axis = axis_raw if axis_raw >= 0 else axis_raw + len(src_shape)
    if axis < 0 or axis >= len(src_shape):
        raise RuleSkipped(f"scan axis {axis_raw} out of range for rank {len(src_shape)}")

    axes = tuple(Axis(name=f"a{i}", extent=dim) for i, dim in enumerate(src_shape))
    scan_axis = axes[axis]
    cells = tuple(item for item in axes if item != scan_axis)
    index = tuple(Var(item.name) for item in axes)
    at = (Var(scan_axis.name), *(Var(item.name) for item in cells))
    step = Body(
        (
            Recur("before", (BinaryExpression("-", at[0], Literal(1, "int")), *at[1:])),
            Load(names=("in0",), input=src_id, index=index),
            Assign("sum", BinaryExpression("+", Var("before"), Var("in0"))),
        )
    )
    seed = Subroutine("seed", cells, Body((Assign("seed", Literal(0.0)),)), "seed")
    running = canonical_subroutine(Subroutine(f"loop_{root.id}", (scan_axis, *cells), step, "sum", seed))
    body: Body = (Call("sum", running, at), Write(output=f"loop_{root.id}", index=index, values=("sum",)))
    for item in reversed(axes):
        body = (Loop(axis=item, body=body),)
    kernel = LoopOp(body=body)

    frag = Graph()
    frag.add_node(InputOp(), [], Tensor(src_id, src_shape, src_node.output.dtype), node_id=src_id)
    out_id = frag.add_node(
        kernel,
        list(kernel.inputs),
        Tensor(root.output.name, root.output.shape, root.output.dtype),
        node_id=f"loop_{root.id}",
    )
    frag.outputs = [out_id]
    return frag
