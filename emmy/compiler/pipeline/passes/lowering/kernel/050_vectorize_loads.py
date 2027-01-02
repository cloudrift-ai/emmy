"""Widen runs of consecutive scalar ``Load`` Stmts into one vector ``Load``.

Until this pass, the body of every materialized kernel carries scalar
``Load`` Stmts. Some sequences of those Loads have a "vector" shape: N
consecutive Loads from the same source buffer whose last-dim indices differ
by 0, 1, ..., N-1. The PTX compiler emits those as one vector load of N
registers. Folding the run into one ``Load(names=(n0, n1, ...), input, index)``
makes the optimization visible in the IR (``--ir kernel`` shows one Load with
multiple LHS names).

## What the pass does

For each ``Body`` (every nested Tile / Loop / Cond body,
post-order):

1. Take the scalar ``Load``s of each buffer and their complete flat addresses.
2. Try widths 16 then 8 then 4 then 2 (16 only for 1-byte dtypes): ``n`` loads whose addresses form ``anchor,
   anchor+1, ..., anchor+n-1`` with an aligned anchor for every free coordinate, which the scope's ordering
   constraints let stand together (``Siblings``: nothing that must run between two of them, such as a write of the
   buffer). Where they stand says nothing: an unrolled pointwise body interleaves each element's load with its
   arithmetic. If the target also supports
   ``vector_type(elem_dtype, n)`` for the source-buffer dtype, the loads become one widened ``Load``.

Before grouping, a Load index ``(Y + r) / d`` whose ``Y`` is a non-negative multiple of ``g`` (variable coefficients
times the strided-loop alignment), with ``g`` dividing ``d`` and ``0 < r < g``, reads ``Y / d``: every element of a
lane's run then reads a block-scaled weight's scale at the run's own index, which is loaded once. On the V100 the
width-1 fp8 down projection read 8 scales per 8-byte run and ran 181 us; read once per run it runs 127 us.

## Why this needs the source-buffer dtype

The decision needs the source-buffer dtype, read off the stamped
``Load.dtype`` (``030_stamp_types``).

## Observed impact

ptxas coalesces scalar ``ld.shared`` runs once alignment is known, so for
shared memory the two source forms compile alike. Global f16 loads are
different: ptxas cannot prove their alignment and keeps them 2 bytes wide,
so an unrolled pointwise kernel reads a quarter of its bandwidth per
instruction until this pass widens them. The pass stops where it widens nothing: a widened load is no scalar run
any more, so it reaches its fixpoint in one application.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.pipeline import Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.lowering.kernel._vector import vectorize_loads

PATTERN = [Pattern("root", KernelOp)]


def rewrite(root: Node) -> KernelOp | None:
    top: KernelOp = root.op
    new_body = vectorize_loads(top, top.body)
    if new_body == top.body:
        raise RuleSkipped("no run of loads to widen")
    return replace(top, body=new_body)
