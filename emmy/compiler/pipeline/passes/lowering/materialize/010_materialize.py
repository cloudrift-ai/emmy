"""Materialize a ``TileOp``'s schedule into a ``KernelOp``.

Binds the schedule's grid axes to GPU threads and realizes the reduce partition through the **one**
node-kind dispatcher, ``_factor.factorize`` — every ``TileOp`` root (a tiled contraction, a
cooperative / ILP reduce, or a pointwise / scalar cell) lowers through that single emitter, which
reads the node kind + role + reduce plan off ``tile.op`` and picks the tier:

- **Tiled ``CONTRACTION``** (warp / register tile) — ``factorize`` synthesizes its bare
  grid-``Write`` (needs ``root.output``, so it can't ride the node) and expands it (mma → the
  ``RegFragment`` / fragment load / ``MmaSyncPtx`` / ``RegStore`` fragment soup; scalar → the
  per-thread register cell tile) through the shared four-level tiling layer (in ``_factor``).
- **Reduce tier** — a ``PLANAR`` / ``TWISTED`` reduce (or a non-output-tiled ``CONTRACTION``) whose
  ``Reduce`` carries a BLOCK ``coop`` and/or a REG ``reg`` stage: the reduce axis is partitioned
  ``coop`` ways across the CTA's threads (cooperation) and ``reg`` ways across per-thread register
  accumulators (ILP), then a REG-tree fold, the cross-thread combine, and the projection.
- **Scalar tier** — one thread per output cell (``op.lower()`` + an output-store glue).

The op tree + ``lower`` are shared across kinds; only the schedule's partition changes — the
article's "schedule separate from combine" thesis. The tier machinery all lives in ``_factor``.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.kernel import KernelOp, Smem
from emmy.compiler.ir.kernel.ir import ELEM_COL, ELEM_ROW, FRAG_COL, FRAG_ROW, THREAD_COORDS
from emmy.compiler.ir.loop.shared import loops_shared
from emmy.compiler.ir.pure.fold import EXTENTS
from emmy.compiler.ir.schedule.packing import copied_reading, pair_tables
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Body, Load, Loop, Write, exposed_defines, free_names, optimize_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import UnbindableProjection, reduce_plan, sched_of
from emmy.compiler.loader.binder import is_f4_pair_table
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.lowering.kernel._factor import factorize
from emmy.compiler.pipeline.passes.lowering.kernel._siblings import own_buffers, with_barriers

PATTERN = [Pattern("root", TileOp)]


def rewrite(match: Match, root: Node, ctx=None) -> KernelOp | None:
    tile: TileOp = root.op
    # By the kernel pass no schedule slice can carry a cross-CTA ``GRID`` stage: the split is the
    # structural ``tile/030_cut`` fork's, decided BEFORE scheduling (the walk's catalog
    # offers no ``g`` row, and its pin path strips the consumed ``g`` half). A surviving split
    # request is a bug — the materializer only lowers single-launch kernels.
    if tile.schedule is not None and tile.schedule.kernel.state.transport == "reg":
        return _in_registers(match, root, tile)
    from emmy.compiler.pipeline.passes.tile._fromloop import in_fewest_slots, in_one_slot, own_ports, ported  # noqa: PLC0415

    tile, in_place = in_fewest_slots(ported(tile, own_ports(tile, root.id)))
    node, root = root, replace(root, outputs=tuple(tile.outputs.get(tensor.name, tensor) for tensor in root.outputs))
    # The schedule addressed the kernel with each range left on its term (``TileOp.scheduled``), and every tier
    # reads a range itself: as the bounds of its loop, or as the chunks it walks and the mask of the block a bound cuts.
    tile = tile.scheduled()
    _check_pair_tables(match.graph, tile)
    rplan = reduce_plan(tile) if tile.op is not None else None
    assert rplan is None or not rplan.needs_split, "materialize: a GRID split stage reached the kernel pass past 030_cut"
    try:
        materialized = _pointwise_strip(tile, factorize(tile, root, sm_count=getattr(ctx, "sm_count", 0)))
        if materialized.block_threads is not None:
            # The threads of a block share out the kernel's statements. One that reads a buffer of the kernel's own
            # an earlier one wrote reads cells other threads wrote, so a barrier stands ahead of it: a kept value.
            own = own_buffers(materialized.body, (tensor.name for tensor in root.outputs))
            materialized = materialized.with_bodies((Body(with_barriers(materialized.body, lambda _: True, own)),))
        else:
            materialized = materialized.with_bodies((_loading_once(materialized.body),))
        if (body := in_one_slot(Body((materialized,)), in_place)) is None:
            raise RuleSkipped("the schedule reads a state updated in place through an address of its slots", reject=True)
        unbound = _unbound_names(tile, root, body)
        assert not unbound, f"materialize: kernel {tile.name!r} reads names it never binds: {sorted(unbound)}"
        kernel = KernelOp(body=body, serial=tuple(tile.place.serial))
        # An output no statement writes is a store the emission lost: the kernel would compile and
        # leave the buffer unwritten. Decline the row, so the retry moves on or the compile fails loudly.
        written = {name for stmt in body.iter() for name in stmt.external_writes()}
        if unwritten := [t.name for t in root.outputs if t.name not in written]:
            raise RuleSkipped(f"kernel {tile.name!r} declares outputs no statement writes: {unwritten}", reject=True)
        if node.op.schedule is not None and node.op.schedule.kernel.held:
            kernel, root = _in_shared_memory(match, root, kernel, tile, node.op, ctx)
        if node.outputs == root.outputs:
            return kernel
        return _with_outputs(match, node, replace(kernel, source=node.op, knobs=node.op.knobs), root.outputs, "own")
    except UnbindableProjection as exc:
        # The offered row has no multi-root binding (e.g. it tiles two contraction operands of a
        # projection whose outputs do not partition by root). The row stays OFFERED — the
        # realization corpus pins that — and the compile declines it here: the skip is recorded,
        # the node stays a TileOp, and the greedy blocklist retry resolves onto the next row.
        raise RuleSkipped(f"kernel binder refuses this row's projection ownership: {exc}", reject=True) from exc


def _check_pair_tables(graph: Graph, tile: TileOp) -> None:
    """Refuse a schedule that decodes packed bytes itself, in place of a lookup the kernel writes, unless the program
    binds the format's own table there: with any other content the kernel would compute another value."""
    if tile.schedule is None:
        return
    sched = sched_of(tile)
    for site in tile.node_sites:
        node = tile.sites[site].node
        if (plan := sched.tile_of(node)) is None:
            continue
        reading = copied_reading(tile.packed_reading(node), plan.atom, sched.get("STAGE", node))
        if unproven := sorted(name for name in pair_tables(*reading) if not is_f4_pair_table(graph.producer(name))):
            raise RuleSkipped(
                f"kernel {tile.name!r}: the schedule decodes the packed bytes without reading {', '.join(unproven)}, "
                "which the program does not bind to the e2m1 pair table",
                reject=True,
            )


def _loading_once(body: Body) -> Body:
    """``body``, the statements of a cell one thread computes, with the loops that walk one range joined where that
    saves a load. The lift stands a store of a fold's round in a loop beside the fold, so that both spellings are
    offered one schedule; a schedule that shares neither loop out leaves both to the thread, which would load the row
    twice. Each value is computed once first: the copies a tile makes of a loop walk one range only when its end, loaded
    by each copy, is one value. A loop the schedule does share out steps, and that body stays as the schedule wrote it."""
    if any(isinstance(stmt, Loop) and stmt.step is not None for stmt in body.iter()):
        return body

    def loads(body: Body) -> int:
        return len(list(body.iter_of_type(Load)))

    once = optimize_body(body)
    joined = loops_shared(once)
    return joined if loads(optimize_body(joined)) < loads(once) else body


def _in_shared_memory(match: Match, root: Node, kernel: KernelOp, tile: TileOp, scheduled: TileOp, ctx) -> tuple[KernelOp, Node]:
    """``kernel`` with the buffers of its own that ``scheduled``'s row keeps in shared memory (``STAGE=d1/smem`` at a
    buffer's route) there, and ``root`` without the ports nothing stores any more. The schedule offers shared memory
    on what it can prove before lowering; what only the lowered kernel shows (its stores, the room beside its staged
    operands) declines the row here, where the node stays a ``TileOp`` and the pick moves on."""
    routes = zip(tile.own_buffers, scheduled.state_routes, strict=True)
    own = tuple(name for name, route in routes if route in scheduled.schedule.kernel.held)
    retained = {t.name for t in root.outputs if t.name in match.graph.outputs or match.graph.buffer_users(t.name)}
    held = _held(kernel, {t.name: t for t in root.outputs}, own, retained)
    if held is None:
        raise RuleSkipped("a block of this kernel does not own the buffers the row keeps in shared memory", reject=True)
    if held.smem_bytes() > ctx.max_dynamic_smem:
        raise RuleSkipped("the kernel's own buffers and the schedule's scratch exceed shared memory", reject=True)
    return held, replace(root, outputs=tuple(t for t in root.outputs if t.name not in own or t.name in retained))


def _held(op: KernelOp, outputs, own, retained) -> KernelOp | None:
    """A kernel that runs its states itself with the buffers ``own`` of its own (each one of ``outputs`` its body stores
    and loads again) in shared memory: a block holds the cells its block coordinates fill (:func:`block_positions`), each
    row padded by one column, and its loads and stores of the buffer are of those. The barriers that stand between
    a store of a buffer of the kernel's own and its loads stand as they are. A buffer another kernel reads
    (``retained``) is stored to global memory too."""
    (tile,) = op.body
    if op.serial or tile.block_threads is None or any(not a.extent.is_static for a in tile.axes):
        return None
    threads, split = 1, len(tile.axes)
    while threads < tile.block_threads and split:
        split -= 1
        threads *= tile.axes[split].extent.as_static()
    block = {axis.name: axis.extent.as_static() for axis in tile.axes[:split]}
    # Only a plain load or store of a buffer of its own is moved into shared memory. A copy into a slab is none: it loads
    # several cells at once, which the padded rows do not align.
    accesses = [s for s in tile.body.iter() if {*s.external_reads(), *s.external_writes()} & set(own)]
    plain = all(
        len(s.names) == 1 if isinstance(s, Load) else isinstance(s, Write) and not s.atomic and len(s.values) == 1 for s in accesses
    )
    if threads != tile.block_threads or not plain or not set(own) <= set(own_buffers(tile.body, outputs)):
        return None
    from emmy.compiler.pipeline.passes.tile._fromloop import block_positions  # noqa: PLC0415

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


def _in_registers(match: Match, root: Node, tile: TileOp):
    """The kernel of a row that keeps the state in registers: the term of one step of the kernel launched once a
    step (``_row.launched``) in fragments, and the port of the state gone from the node where nothing reads it."""
    from emmy.compiler.pipeline.passes.lowering.kernel._registers import Unresident, resident_walk  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import one_step  # noqa: PLC0415
    from emmy.compiler.wire import kernel_tile  # noqa: PLC0415

    choice = tile.schedule.kernel
    try:
        # The schedule took the term of one step, which the kernel it realizes gives (``wire.kernel_tile``).
        body = resident_walk(one_step(kernel_tile(tile), used=True), choice.state_tile.atom, choice.work.units[0], choice.state_tile.bk)
    except Unresident as exc:
        raise RuleSkipped(f"registers do not hold this kernel's state: {exc}", reject=True) from exc
    return _drop_private_ports(match, root, KernelOp(body=Body((body,)), source=tile, knobs=tile.knobs), "resident")


def _drop_private_ports(match: Match, root: Node, kernel: KernelOp, suffix: str):
    """Remove unused global state allocations after a resident materialization."""
    written = {name for stmt in kernel.body.iter() for name in stmt.external_writes()}
    ports = {t.name for t in root.outputs if t.name not in written and t.name not in match.graph.outputs}
    ports = {name for name in ports if not match.graph.buffer_users(name)}
    if not ports:
        return kernel
    return _with_outputs(match, root, kernel, tuple(t for t in root.outputs if t.name not in ports), suffix)


def _with_outputs(match: Match, root: Node, kernel: KernelOp, outputs: tuple, suffix: str):
    """The splice of ``kernel`` in the place of ``root``, the node's buffers ``outputs``."""
    from emmy.compiler.pipeline.passes.tile._split import input_fragment  # noqa: PLC0415

    names = {t.name: t.name + "__" + suffix for t in outputs}
    fragment = input_fragment(root, match.graph.buffer)
    fragment.add_node(
        replace(kernel, body=kernel.body.rename_buffers(names), outputs={}),
        list(root.inputs),
        outputs=(outputs[0], *(replace(t, name=names[t.name]) for t in outputs[1:])),
        node_id=names[outputs[0].name],
    )
    fragment.outputs = list(names.values())
    match.output = names
    return fragment


#: Names a statement may read with no binding in the tile's body: a thread's lane and warp, which the grid decode
#: binds (``THREAD_COORDS``), and names the PTX compiler supplies — the reserved coordinates a
#: :class:`~emmy.compiler.ir.kernel.ir.FragmentApply` COORD / GMEM template is written over, which it
#: substitutes per element (tile origin + layout offset), and the in-fragment offsets a
#: :class:`~emmy.compiler.ir.kernel.ir.RegStore` epilogue reads.
_RENDERED_HELPERS = frozenset({*THREAD_COORDS, FRAG_ROW, FRAG_COL, ELEM_ROW, ELEM_COL})


def _unbound_names(tile: TileOp, root: Node, body: Body) -> set[str]:
    """Names the emitted kernel body reads that its launch never supplies — always a compiler bug.

    A well-formed kernel reads its own buffers, the symbolic extents its launch passes beside them
    (the free vars of the axis table's extents — a ``Dim('seq_len')`` reduce bound, a ceil-div block
    count — and of its buffers' shapes, which a scatter's guard compares an index with) and the
    thread coordinates and the names the PTX compiler supplies, and nothing else: every other name is bound by a
    statement or by an enclosing axis, which is exactly what :func:`free_names` subtracts. What survives is a value
    some emission referred to under a spelling nothing defines — a per-cell rename whose shared coordinates missed
    an axis, a staged fill whose σ left a tile axis free, a workspace read the boundary store was not re-spelled
    for. Each of those used to surface as an undefined identifier deep in a generated kernel, attributed to
    whichever candidate the tuner happened to be benching. Asking it here names the kernel and the value instead, in
    the pass that built them."""
    serial = (axis.name for axis in tile.place.serial)
    bound = {*root.inputs, *root.buffer_names(), *_RENDERED_HELPERS, *serial, *tile.extents, *EXTENTS.get()}
    for axis in (*tile.axes, *tile.place.free):
        bound |= set(axis.extent_expression().free_vars())
    return set().union(*(free_names(stmt) for stmt in body)) - bound


def _pointwise_strip(tile: TileOp, materialized):
    """Realize a root projection's register strip after its stable schedule sites were consumed."""
    if tile.op is None or tile.op.axis is not None or tile.schedule is None:
        return materialized
    plan = sched_of(tile).get("TILE", tile.op)
    if plan is None:
        return materialized
    inner = tile.place.free[-1]
    width = plan.reg_n
    if not inner.extent.is_static or inner.extent.as_static() % width:
        raise ValueError("pointwise TILE must divide the static inner free extent")
    definitions = {name for stmt in materialized.body for name in exposed_defines(stmt)}
    # The loads stand together ahead of the rest, but one at an address the kernel computes stands behind that.
    computed = {name for stmt in materialized.body if not isinstance(stmt, Load) for name in exposed_defines(stmt)}
    loads = []
    computes = []
    writes = []
    for offset in range(width):

        def rename(name: str, offset: int = offset) -> str:
            return f"{name}__u{offset}" if name in definitions else name

        sigma = Sigma(
            {
                inner.name: BinaryExpression(
                    "+",
                    BinaryExpression("*", Var(inner.name), Literal(width, "int")),
                    Literal(offset, "int"),
                )
            }
        )
        for stmt in materialized.body:
            rewritten = stmt.rewrite(rename, sigma)
            ahead = isinstance(stmt, Load) and computed.isdisjoint(stmt.deps())
            if not ahead:
                computed.update(stmt.defines())
            target = loads if ahead else writes if isinstance(rewritten, Write) else computes
            target.append(rewritten)
    axes = tuple(
        replace(axis, extent=Dim(axis.extent.as_static() // width)) if axis.name == inner.name else axis for axis in materialized.axes
    )
    return materialized.replace(axes=axes, body=Body((*loads, *computes, *writes)))
