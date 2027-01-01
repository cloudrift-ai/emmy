"""Fence the shared memory a ``wgmma`` reads: every slab the block's threads fill themselves.

A ``wgmma.mma_async`` reads its slabs through the asynchronous proxy. A ``cp.async`` copy and a store reach the same
memory through the generic one, and a CTA barrier orders accesses of one proxy alone: past it a product may still read
what a slab held before the fill. An H100 bf16 product on a ``cp.async`` slab was wrong by half of its largest value
that way, and passed under the next schedule. ``fence.proxy.async`` orders the two (:class:`ProxyFence`).

The fence stands ahead of the barrier that publishes a fill, past the wait for its copies, so each thread orders what
it wrote before it meets the readers: one fence a round for all slabs filled in it. A slab TMA fills needs none, since
the copy engine writes through the reader's proxy, and its ``mbarrier`` publishes it.

The pass reads the statements and no schedule, so a fill in any loop shape is covered. It refuses a product that reads
a slab filled with no barrier past the fill, or copied into with no wait past the copy. A wait may leave the newest
copies running, which is how a ring fetches a chunk ahead: they go into another slot of the slab the product reads. The
slot is an index and its wait a count, so that the count covers the product's own slot is the ring's to keep.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.kernel.ir import CpAsyncCopy, CpAsyncWait, ProxyFence, Sync, WgmmaDescriptor, WgmmaMma
from emmy.compiler.ir.stmt import Body, Loop, Statement, Write
from emmy.compiler.pipeline import Pattern, RuleSkipped

PATTERN = [Pattern("root", KernelOp)]


@dataclass(frozen=True)
class _Fills:
    """What the threads wrote into the slabs since the last fence: whether a store or an awaited copy ``landed``, the
    slabs with copies ``started`` and no wait past them, and those a wait may have ``left`` running, which a fence does
    not order before the next wait."""

    landed: bool = False
    started: frozenset[str] = frozenset()
    left: frozenset[str] = frozenset()

    def __or__(self, other: _Fills) -> _Fills:
        return _Fills(self.landed or other.landed, self.started | other.started, self.left | other.left)


def _fenced(body, slabs: dict[str, str], fills: _Fills) -> tuple[list[Statement], _Fills]:
    """``body`` entered with ``fills`` behind it, a fence ahead of each barrier that publishes one, and what is unfenced
    past its end. ``slabs`` gives the slab of each descriptor a ``wgmma`` reads through."""
    out: list[Statement] = []
    for stmt in body:
        if isinstance(stmt, Sync) and not stmt.warp and fills.landed:
            out.append(ProxyFence())
            fills = replace(fills, landed=False)
        elif isinstance(stmt, WgmmaMma):
            read = {slabs[name] for name in (stmt.a_desc, stmt.b_desc) if name is not None}
            if fills.landed or read & fills.started:
                raise ValueError("a wgmma reads a slab its block filled, and no barrier or no wait stands between the fill and the read")
        elif isinstance(stmt, CpAsyncCopy) and stmt.smem in slabs.values():
            fills = replace(fills, started=fills.started | {stmt.smem})
        elif isinstance(stmt, CpAsyncWait):
            running = fills.started | fills.left
            fills = _Fills(fills.landed or bool(running), left=running if stmt.group else frozenset())
        elif isinstance(stmt, Write) and stmt.output in slabs.values():
            fills = replace(fills, landed=True)
        elif nested := stmt.nested():
            if isinstance(stmt, Loop):  # a round begins behind what the last one left, too
                while (entered := fills | _fenced(stmt.body, slabs, fills)[1]) != fills:
                    fills = entered
            bodies, ends = zip(*(_fenced(inner, slabs, fills) for inner in nested), strict=True)
            stmt = stmt.with_bodies(tuple(Body(inner) for inner in bodies))
            for end in ends:
                fills |= end
        out.append(stmt)
    return out, fills


def rewrite(root: Node) -> KernelOp:
    op: KernelOp = root.op
    slabs = {stmt.name: stmt.smem for stmt in op.body.iter() if isinstance(stmt, WgmmaDescriptor)}
    copied = {stmt.smem for stmt in op.body.iter() if isinstance(stmt, CpAsyncCopy)}
    if not (copied | {stmt.output for stmt in op.body.iter() if isinstance(stmt, Write)}) & set(slabs.values()):
        raise RuleSkipped("no wgmma reads a slab the block's threads fill")
    return replace(op, body=Body(_fenced(op.body, slabs, _Fills())[0]), knobs=dict(op.knobs))
