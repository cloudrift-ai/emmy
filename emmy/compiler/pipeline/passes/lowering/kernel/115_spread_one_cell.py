"""Spread a single-cell kernel's free loops over its CTA's threads.

A kernel whose tile has no grid axis is one cell: its launch is one CTA, and the scalar tier
runs the whole body on thread 0 while the rest of the block idles. A term it lowers over a
coordinate no grid binds — a store over every slot beside a count, a list built from a rank —
is a free loop (``Loop`` with no carrier), whose iterations are independent. Here each such
loop at the top of the body strides over the block (``threadIdx.x`` by ``blockDim.x``), every
thread runs the rest of the body — a scalar the loops read is computed by each, a scalar store
writes the same value from each — and a barrier precedes a statement reading a buffer an
earlier spread loop wrote, since another thread may have written it (``with_barriers``).

A loop whose rounds run in order (``in_order``: a state stored at one round and loaded at the
next) is no free loop. Every thread runs every round of it, and the free loops of a round are
spread the same way, behind a barrier at the round's end.

It decides nothing: the kernel computes the same values, and only the threads that share the
work change, so it answers to no knob. The kernel's identity is its Loop IR, untouched.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.expression import Builtin
from emmy.compiler.ir.kernel import KernelOp, Tile
from emmy.compiler.ir.stmt import Body, Loop, Statement
from emmy.compiler.pipeline import Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.lowering.kernel._siblings import in_order, over_rounds, own_buffers, with_barriers

PATTERN = [Pattern("root", KernelOp)]


def _free(stmt: Statement) -> bool:
    """Whether ``stmt`` is a loop this pass spreads: one that folds nothing, walks its whole axis by one, and runs
    its rounds in any order."""
    return isinstance(stmt, Loop) and not stmt.is_reduce and stmt.range is None and stmt.step is None and not in_order(stmt)


def _shared(stmt: Statement) -> bool:
    """Whether the threads of the block share ``stmt`` out: a free loop, or rounds in order that hold one."""
    return _free(stmt) or (in_order(stmt) and any(_shared(inner) for inner in stmt.body))


def _strided(stmt: Statement) -> Statement:
    if not _free(stmt):
        return stmt
    return Loop.strided(axis=stmt.axis, start=Builtin("thread_idx.x"), step=Builtin("block_dim.x"), body=stmt.body, seed=stmt.seed)


def rewrite(root: Node) -> KernelOp:
    op: KernelOp = root.op
    tiles = [stmt for stmt in op.body if isinstance(stmt, Tile)]
    if len(tiles) != 1 or tiles[0].axes or tiles[0].block_threads is not None or tiles[0].spread:
        raise RuleSkipped("not a single-cell scalar tile")
    (tile,) = tiles
    if not any(_shared(stmt) for stmt in tile.body):
        raise RuleSkipped("no free loop to spread")
    body = over_rounds(with_barriers(tile.body, _shared, own_buffers(tile.body, (tensor.name for tensor in root.outputs))), _strided)
    spread = tile.replace(body=Body(tuple(body)), spread=True)
    return replace(op, body=Body(tuple(spread if stmt is tile else stmt for stmt in op.body)))
