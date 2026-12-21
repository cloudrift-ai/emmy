"""Realize the buffers of a kernel's own that the schedule keeps in shared memory (``STAGE=d1/smem`` at a
buffer's route): a block holds each at the cells its block coordinates fill, and the steps of a state run inside one
launch."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module

from emmy.compiler.graph import Node
from emmy.compiler.ir.kernel import KernelOp, Smem, Tile
from emmy.compiler.ir.stmt import Body, Load, Write
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.lowering.kernel._siblings import own_buffers
from emmy.compiler.pipeline.passes.tile._fromloop import block_positions

PATTERN = [Pattern("root", KernelOp)]
_materialize = import_module("emmy.compiler.pipeline.passes.lowering.materialize.010_materialize")


def _held(op, outputs, own, retained=frozenset()):
    """A kernel that runs its states itself with the buffers ``own`` of its own (each one of ``outputs`` its body stores
    and loads again) in shared memory: a block holds the cells its block coordinates fill (:func:`block_positions`), each
    row padded by one column, and its loads and stores of the buffer are of those. The barriers that stand between
    a store of a buffer of the kernel's own and its loads stand as they are. A buffer another kernel reads
    (``retained``) is stored to global memory too."""
    if op.serial or len(op.body) != 1 or not isinstance(op.body[0], Tile):
        return None
    tile = op.body[0]
    if tile.block_threads is None or any(not a.extent.is_static for a in tile.axes):
        return None
    threads, split = 1, len(tile.axes)
    while threads < tile.block_threads and split:
        split -= 1
        threads *= tile.axes[split].extent.as_static()
    block = {axis.name: axis.extent.as_static() for axis in tile.axes[:split]}
    # Only a plain load or store of a buffer of its own is moved into shared memory.
    accesses = [s for s in tile.body.iter() if {*s.external_reads(), *s.external_writes()} & set(own)]
    plain = all(isinstance(s, Load) or isinstance(s, Write) and not s.atomic for s in accesses)
    if threads != tile.block_threads or not plain or not set(own) <= set(own_buffers(tile.body, outputs)):
        return None
    held = {}
    for name in own:
        positions = block_positions([s.index for s in accesses if name in (getattr(s, "input", None), getattr(s, "output", None))], block)
        if positions is None or any(not dim.is_static for dim in outputs[name].shape):
            return None
        # One more column keeps the rows apart on the banks: threads a row apart load without a conflict.
        *rows, columns = (dim.as_static() for at, dim in enumerate(outputs[name].shape) if at not in positions)
        held[name] = (f"{name}__held", positions, (*rows, columns + 1))

    def cells(index, positions):
        return tuple(entry for at, entry in enumerate(index) if at not in positions)

    def rewrite(body):
        out = []
        for stmt in body:
            if isinstance(stmt, Load) and stmt.input in held:
                smem, positions, _ = held[stmt.input]
                stmt = stmt.replace(input=smem, index=cells(stmt.index, positions))
            elif isinstance(stmt, Write) and stmt.output in held:
                smem, positions, _ = held[stmt.output]
                if stmt.output in retained:
                    out.append(stmt)
                stmt = stmt.replace(output=smem, index=cells(stmt.index, positions))
            elif stmt.nested():
                stmt = stmt.with_bodies(tuple(rewrite(child) for child in stmt.nested()))
            out.append(stmt)
        return Body(out)

    buffers = tuple(Smem(smem, shape, outputs[name].dtype, align=16) for name, (smem, _, shape) in held.items())
    return replace(op, body=Body((tile.replace(body=Body((*buffers, *rewrite(tile.body)))),)))


def rewrite(match: Match, root: Node, ctx=None):
    op = root.op
    scheduled = next((s for s in op.source_chain() if isinstance(s, TileOp) and s.schedule is not None), None)
    state = getattr(getattr(scheduled.schedule, "kernel", None), "state", None) if scheduled is not None else None
    if state is None or state.transport != "smem":
        raise RuleSkipped("the schedule keeps this kernel's state out of shared memory, or it carries none")
    retained = frozenset(t.name for t in root.outputs if t.name in match.graph.outputs or match.graph.buffer_users(t.name))
    routes = zip(scheduled.own_buffers, scheduled.state_routes, strict=True)
    held = tuple(name for name, route in routes if route in scheduled.schedule.kernel.held)
    if any(f"{name}__held" in op.smem_buffers for name in held):
        raise RuleSkipped("the buffers the schedule keeps in shared memory stand there")
    selected = _held(op, {t.name: t for t in root.outputs}, held, retained)
    # The schedule offers shared storage on what it can prove before lowering; what only the lowered kernel
    # shows (its stores, the room beside the schedule's own scratch) declines the row here, and the pick moves on.
    if selected is None:
        raise RuleSkipped("this kernel has no CTA-owned state the row's shared storage can hold", reject=True)
    if selected.smem_bytes() > ctx.max_dynamic_smem:
        raise RuleSkipped("the carried state and the schedule's scratch exceed shared memory", reject=True)
    return _materialize._drop_private_ports(match, root, replace(selected, source=op, knobs=op.knobs), "shared")
