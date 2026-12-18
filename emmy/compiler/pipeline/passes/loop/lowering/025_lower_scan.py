"""Lower a ``ScanOp`` to a ``LoopOp`` that holds a recurrence over the scan axis.

The running fold is a recurrence whose steps are the positions of the scan axis: each step combines its input with
the step before, from the combine's identity, held at the type the fold holds (``folded_dtype``: an integer sum is
exact). That is the one spelling of a value that reads itself, so fusion merges the scan with its producer and its
readers as it merges any recurrence. The lift reads a running sum back as one ordered reduction that stores every step
(``running_sums``).
"""

from __future__ import annotations

import numpy as np

from emmy.compiler.dtype import INTEGER_NAMES
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.elementwise import ElementwiseImpl, reduce_canon
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var, apply
from emmy.compiler.ir.loop import Assign, Load, Write
from emmy.compiler.ir.stmt import Body, Call, Recur, Subroutine, canonical_subroutine
from emmy.compiler.ir.tensor.ir import ScanOp
from emmy.compiler.ir.types import folded_dtype
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.loop.lowering._kernel import axes_of, lowered

PATTERN = [Pattern("root", ScanOp)]


def rewrite(match: Match, root: Node) -> Graph | None:
    graph = match.graph
    src_id = root.inputs[0]
    source = graph.buffer(src_id)
    if source is None:
        raise RuleSkipped(f"scan input {src_id!r} no longer in graph")
    src_shape = tuple(source.shape)
    if not src_shape:
        raise RuleSkipped("scan input is scalar")
    if tuple(root.output.shape) != src_shape or root.output.dtype != source.dtype:
        raise RuleSkipped("scan must preserve input shape and dtype")
    combine = ElementwiseImpl(reduce_canon(root.op.name))
    if combine.identity is None:
        raise RuleSkipped(f"a scan by {root.op.name!r} has no identity to start from")

    axis_raw = root.op.axis
    if not isinstance(axis_raw, int) or isinstance(axis_raw, bool):
        raise RuleSkipped(f"scan axis must be a static integer, got {axis_raw!r}")
    axis = axis_raw if axis_raw >= 0 else axis_raw + len(src_shape)
    if axis < 0 or axis >= len(src_shape):
        raise RuleSkipped(f"scan axis {axis_raw} out of range for rank {len(src_shape)}")

    axes = axes_of(src_shape)
    scan_axis = axes[axis]
    cells = tuple(item for item in axes if item != scan_axis)
    index = tuple(Var(item.name) for item in axes)
    at = (Var(scan_axis.name), *(Var(item.name) for item in cells))
    step = Body(
        (
            Recur("before", (BinaryExpression("-", at[0], Literal(1, "int")), *at[1:])),
            Load(names=("in0",), input=src_id, index=index),
            Assign("sum", apply(combine, Var("before"), Var("in0"))),
        )
    )
    held = folded_dtype(combine, source.dtype)
    if held.name in INTEGER_NAMES:
        # An integer type holds no infinity: a max's identity is its lowest value, a min's its highest.
        bounds = np.iinfo(held.np)
        identity = Literal(int(min(max(combine.identity, bounds.min), bounds.max)), "int")
    else:
        identity = Literal(combine.identity)
    seed = Subroutine("seed", cells, Body((Assign("seed", identity, dtype=held),)), "seed")
    running = canonical_subroutine(Subroutine(f"loop_{root.id}", (scan_axis, *cells), step, "sum", seed))
    return lowered(graph, root, axes, (Call("sum", running, at), Write(output=f"loop_{root.id}", index=index, values=("sum",))))
