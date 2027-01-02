"""The factorizer — the recursive ``TileOp`` emitter and the ONE root-binding pipeline every
scheduled Fold seals through. Compatible independent roots each use that pipeline, then share one
physical grid. The per-atom codegen **strategies** it drives live in ``_atom.py``, and the
axis-realization layer it seals through in ``_tiling.py``.

:func:`factorize` is the entry ``010_materialize`` calls once per kernel: it builds the ambient
:class:`Ctx` and dispatches ``tile.op`` through the recursion :func:`_factorize`, which walks the
``Fold`` node node tree. A :class:`~...ir.Fold` with a ``source``
**recurses** (its projection walked into the ``tail``); each leaf binds to the grid via the single
:func:`_bind` pipeline, whose form is read off the node's SCHEDULE — which axes are tiled — never a
kernel kind: a tiled :class:`~...ir.bilinear fold` tiles its OUTPUT ``(m, n)`` axes (register / warp
cells), a cooperating :class:`~...ir.Fold` tiles its REDUCE axis (:func:`_tile_reduce_axis` —
``coop`` lanes + ``reg`` ILP chains), and everything else tiles nothing (the degenerate
one-thread-per-cell fold). All three seal through the one :func:`grid_tile` finalizer; the per-cell
body is the term's own lowering (``Fold.lower``), never a second walk.

The output tiling reads its **geometry straight off the** contraction **node** (``tile_m`` /
``mask_m`` / ``m_b`` / ``block_threads`` / …, derived there from the ``tile`` schedule + the output
axes), expands both atoms through the *same* four-level tiling pipeline (``atomize →
register_tile → unit_tile → grid_tile``, in **``_tiling.py``** — the algebra-free layer that turns
the schedule's plan into bound ``Axis`` objects), and splices in two codegen halves from
the per-atom strategies in **``_atom.py``**: :func:`~...kernel._atom.reduce_codegen` — the reusable,
**sink-agnostic** ``(state_decls, reduce_region)`` (accumulator/operand decls + the contraction
K-loop) — and a per-cell **sink** ``store(i, j, offset, mn)`` (default
:func:`~...kernel._atom.store_sink`, the matmul sink). A caller may replace the sink while reusing
the same ``reduce_codegen``.

The reduce-axis tiling (:func:`_tile_reduce_axis` + the shared-row staging apply) folds the reduce
axis ``coop`` ways across threads and ``reg`` ways across per-thread accumulators, then the
REG-tree fold, the cross-thread combine (:func:`emit_combine`), and the projection — algebra-
generic through the term's ``ReductionView`` and :meth:`Fold.merge` (a contraction is the
degenerate algebra of its additive fold).

The smem operand-staging pipeline lives in ``_stage.py`` (the :class:`~...kernel._stage.Transport`
strategy + the one :func:`~...kernel._stage.staged_kloop`); the ONE atom-agnostic driver
(``_atom._staged``) builds the transport, the atom strategy supplying only the slab drain leaf.
It is driven off the node's ``STAGE`` codec →
:class:`~...schedule.Stage` (``d<depth>`` gmem→smem ring · ``smem``/``smem-async``/``smem-tma`` transport ·
``p<n>`` smem→register double-buffer). The **scalar** contraction tier shares the operand staging driver. The fused
norm→linear **shared-row** prologue is Stage-driven too: the schedule detects the reused input row
and stamps an ``smem`` :class:`~...schedule.Stage` whose slab list names it; :func:`_tile_reduce_axis` only
applies it (the 1-D ``sync_row_fill`` + the load rewrite). Leading ``_`` so the pass loader skips this
module."""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module

from emmy.compiler.dtype import F32, I32
from emmy.compiler.ir.address import clamp_to
from emmy.compiler.ir.axis import Axis, Window
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import BinaryExpression, Expression, Interval, Literal, SimplifyCtx, TernaryExpression, Var
from emmy.compiler.ir.kernel import Tile
from emmy.compiler.ir.kernel.ir import CpAsyncCommit, CpAsyncWait, Smem, Sync, TreeHalve, WarpBroadcast, WarpShuffle
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.schedule import Raster, Work
from emmy.compiler.ir.schedule.classic.schedule import binds_root
from emmy.compiler.ir.schedule.views import cone_seam
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Accum, Assign, Body, Cond, Init, Let, Load, Loop, Select, SelectBranch, Statement, Write
from emmy.compiler.ir.tile import FoldMove, Level, Reduce, ReduceStage
from emmy.compiler.ir.tile.boundary import apply_output_specs
from emmy.compiler.ir.tile.ir import observed_result_names
from emmy.compiler.ir.tile.ops import (
    UnbindableProjection,
    chain_members,
    projection_regions,
    root_operand,
    sched_of,
    swept_projection,
    tiled_edges,
)
from emmy.compiler.ir.types import stamp_types
from emmy.compiler.pipeline.passes.lowering.kernel._atom import (
    copy_cell,
    reduce_codegen,
    store_sink,
    unroll_ok_n,
)
from emmy.compiler.pipeline.passes.lowering.kernel._siblings import over_rounds
from emmy.compiler.pipeline.passes.lowering.kernel._stage import sync_row_fill
from emmy.compiler.pipeline.passes.lowering.kernel._tiling import atomize, grid_tile, register_tile, unit_tile
from emmy.compiler.pipeline.passes.lowering.kernel._unroll import side_by_side
from emmy.compiler.pipeline.passes.tile._fromloop import in_order
from emmy.gpu import WARP_SIZE

_guard_reductions = import_module("emmy.compiler.pipeline.passes.lowering.kernel.090_guard_reductions")

# ---- the ambient cell environment and the wire a node produces ---------------------------------- #


@dataclass(frozen=True)
class Handle:
    """A produced tensor a parent wires up — "a value that needs wiring." ``name`` is the SSA name
    holding it; ``residence`` is HOW a consumer reads it (``reg`` = a scalar register value today;
    the tensor-core rebuild adds ``reg_frag`` — an mma fragment — plus a fragment descriptor
    ``(mma_role, shape, dtype)`` and the accumulator→operand recast at a node boundary)."""

    name: str
    residence: str = "reg"


@dataclass(frozen=True)
class Ctx:
    """The ambient cell environment threaded DOWN the recursion — established once for the whole
    kernel and passed unchanged so every node reads/writes at the same output cell. ``grid`` is the
    kernel's grid axes; ``inputs`` the operand buffer table (dtype/shape); ``output`` the root
    output buffer name. The operand smem pipeline is NOT here — it rides the node it decorates
    (the ``STAGE`` slice)."""

    grid: tuple
    #: The placement's serial axes — runtime coordinates shared by every cell, like a lead axis.
    serial: tuple = ()
    inputs: dict | None = None
    output: str = ""
    workers: object = None  # the resolved WarpSpec worker split (None = uniform SIMT)
    raster: object = None  # the parsed RASTER codec (ir.schedule.Raster; None = flat launch order)
    # The accepted classic schedule bound to its Fold sites (read through ``ops.Sched``): all
    # per-node tile/reduce and per-edge stage reads go through here; the term stores no choices.
    sched: object = None
    # The placement's FREE axes — the un-shrunk originals. A split partial may prefix its block axis;
    # contraction views derive their output axes from the trailing pair.
    free: tuple = ()
    # Threads per output cell for a kernel whose ONLY work is a free output sweep — the ``WORK``
    # thread width, 1 when the inventory is absent or a warp spec. A contraction reads its worker
    # split off ``workers`` and a cooperating reduce off its own ``coop``; this is the third case,
    # where nothing else claims the inventory (see the degenerate arm of :func:`_factorize`).
    sweep_workers: int = 1
    # Cells of a cooperative reduce one CTA holds — the ``WORK`` inventory's second unit
    # (``t<coop>x<cells>``, offered only where the combine stays inside a warp).
    packed_cells: int = 1
    # The device's SM count (0 = unknown) — the one-wave test behind the chunk tier's causal early stop.
    sm_count: int = 0


def launch_ctas(lead: tuple, mn: tuple) -> int | None:
    """The CTA count of a launch over the ``lead`` grid axes and the ``(m, n)`` block sides — the
    lead extents times each side's block count — or ``None`` when an extent is symbolic."""
    count = 1
    for axis in lead:
        if not axis.extent.is_static:
            return None
        count *= axis.extent.as_static()
    for side in mn:
        if side is None:
            continue
        if not side.axis.extent.is_static:
            return None
        count *= -(-side.axis.extent.as_static() // side.tile)
    return count


def _wire(op: Fold) -> Handle:
    """The produced-value :class:`Handle` of a node — its primary exposed name: the carrier state's
    first component, a contraction's primary accumulator, a projection's result. A wrapper that
    exposes nothing surfaces its first operand's."""
    if op.exposes:
        return Handle(op.exposes[0])
    return _wire(op.operands[0]) if op.operands else Handle("")


def factorize(tile, root, store=None, sm_count: int = 0) -> Tile:
    """The entry to the recursive emitter — build the ambient :class:`Ctx` from the ``TileOp`` and its
    root graph node, then dispatch its ``op`` into a bound ``Tile`` via :func:`_factorize`. ``out_val``
    (the kernel's finalized output SSA name — the root node's produced :class:`Handle`) is resolved
    once here and threaded down for the store glue."""
    # Stored trees are already resolved — a computed operand is an inline node on its edge, so the
    # emitter below walks the tree as stored and every reader (``cone_seam``) reads the node
    # boundary straight off ``Fold.a``.
    # An empty schedule fork deliberately leaves the term unmapped. Materialization is the
    # guardrail's scalar fallback: bind one thread to every free-axis cell instead of carrying an
    # empty grid into loop lowering while the body still references those coordinates.
    if not tile.place.is_mapped:
        tile = replace(tile, place=tile.place.on_grid())

    op = tile.op
    # The kernel's ``WORK`` inventory and launch order, as the accepted schedule holds them.
    work, raster = (tile.schedule.kernel.work, tile.schedule.kernel.raster) if tile.schedule is not None else (Work(), Raster())
    ctx = Ctx(
        grid=tuple(tile.place.grid),
        serial=tuple(tile.place.serial),
        inputs=tile.loaded,
        output=(root.output.name if root is not None else ""),
        workers=tile.workers,
        free=tuple(tile.place.free),
        sched=sched_of(tile),
        # ``grid_tile`` applies the launch order where the 2-D (m, n) block grid makes it meaningful.
        raster=raster,
        # A warp inventory shares the sweeps out over its threads, as a thread inventory does: a tile over a sweep
        # takes its warps, and the scalar sweeps beside it the same threads.
        sweep_workers=work.count * (WARP_SIZE if work.kind == "warp" else 1) if work.kind != "direct" else 1,
        packed_cells=work.units[1] if work.kind == "thread" else 1,
        sm_count=sm_count,
    )
    out_val = _wire(op).name if op is not None else ""
    # A serial tree needs no projection peel: lower it whole so shared carriers keep one scope.
    schedule = ctx.sched.schedule
    swept = {ctx.sched.tile.node_id(node) for node in _swept_tiled(op, ctx)}
    bind = (
        _factorize
        if schedule is not None and any(binds_root(choice) for site, choice in schedule.nodes.items() if site not in swept)
        else _bind
    )
    return bind(op, ctx, tail=(), out_val=out_val, store=store, output_specs=tuple(tile.output_specs))


def _root_is_scheduled(root: Fold, ctx: Ctx) -> bool:
    """Whether a contraction root carries a choice the binder builds around (:func:`binds_root`)."""
    sched = ctx.sched
    return sched.schedule is not None and binds_root(sched.schedule.nodes[sched.tile.node_id(root)])


def _folded(loop: Loop) -> set[str]:
    """The names ``loop`` folds its rounds into."""
    return {stmt.name for stmt in loop.body if isinstance(stmt, Accum)}


def _factorize(op, ctx: Ctx, tail: tuple, out_val: str, store=None, output_specs: tuple = ()) -> Tile:
    """The recursive root walk — peel the projecting zero-axis ``Fold``\\ s, then bind each leaf to the grid via
    the ONE binding pipeline. A zero-axis :class:`Fold` with an operand recurses: its ``body`` (the projection /
    epilogue) is emitted as the term's own lowering, the kernel-boundary
    output specifications reconstituted into it (``apply_output_specs``), and the result prepended to ``tail``;
    everything else is a leaf, bound by :func:`_bind` — the single pipeline, whose form is read off
    the node's SCHEDULE (which axes are tiled), never a kernel kind. Nested scheduled contractions
    and their enclosing carrier factorize through this same walk."""
    if (isinstance(op, Fold) and op.axis is None) and op.operands:
        # A scheduled root may sit under its sweep's epilogue projection (``projection_root``).
        # TILE and REDUCE both select the root the binder builds around; ignoring the latter stamps
        # a cooperative row while lowering that root serially in a sibling projection tail.
        scheduled = tiled_edges(op.operands, lambda root: _root_is_scheduled(root, ctx))
        if len(scheduled) > 1:
            return _bind_roots(op, ctx, output_specs)
        # The peel stops at a projection whose operands are slabs alone: a slab is no site — it
        # carries no schedule to bind — so the pointwise cell itself is the leaf.
        root = scheduled[0] if scheduled else root_operand(op.operands)
        if root is None:
            return _bind(op, ctx, tail, out_val, store, output_specs=output_specs)
        # A sibling that holds the peeled root among its operands (the ``1/l`` epilogue over the fused
        # carrier) lowers the root again inside itself; a root the reduce arms bind ONCE at the kernel's
        # top level drops its statements from the sibling's lowering here. A TILED root replicates its
        # cone per register row inside its K loop, where the sibling's read could not reach, so the
        # sibling keeps its own copy of what they share (a norm statistic over the root's columns,
        # recomputed serially per cell) — under its OWN names: the tiled root's cell accumulators are
        # spelled ``acc__t{i}_{j}`` off the same ``acc``, and a per-cell copy of the sibling's ``acc``
        # would land on that name and overwrite the cell's own column with the sibling's last.
        axes = ctx.sched.tile.axes
        step = list(op.step())
        reducing = _peeled_root(root, ctx)
        # A CHUNKED twisted carrier is the exception the aside copy does not serve: the chunk tier
        # produces every carried state — the pivot and the denominator as per-row registers, the
        # expectation as the accumulator fragment — so the sibling reads them by name like the
        # serial arm does, and a second copy of the whole fold beside the tier's is dead code that
        # redeclares the carrier.
        if reducing is None or reducing.as_contraction() is None or ctx.sched.tile_of(reducing) is None or reducing.chunked():
            placed = list(root.lower(axes=axes))
            siblings = [stmt for edge in op.operands if edge is not root for stmt in edge.lower(axes=axes) if stmt not in placed]
            siblings = _one_value_per_name([*placed, *siblings])[len(placed) :]
            own = frozenset()
        else:
            # The root's results keep their names (the cell's own accumulators, the values its step
            # defines per cell), so a sibling that reads one (a second output stored at another type) reads the
            # cell's and folds nothing again; everything else its lowering defines — the cone's statistic a
            # sibling shares — is read through the sibling's copy, by the step too, and by the tail an outer
            # level left, which reads any value this projection passes through (an expert's selected index).
            results = set(root.exposes)
            siblings = [stmt for edge in op.operands if edge is not root for stmt in edge.lower(axes=axes)]
            siblings = [stmt for stmt in siblings if not (isinstance(stmt, Loop) and _folded(stmt) and _folded(stmt) <= results)]
            own = {name for stmt in root.lower(axes=axes) for name in stmt.defines()} - set(root.exposes)
            # A value only the tiled root defines lives inside its cells' K loop, where no copy reaches: a statement
            # around the root reading one has nothing to read, so the row is declined and the greedy retries the next.
            outside = (*siblings, *step, *tail)
            private = own - {name for stmt in outside for name in stmt.defines()}
            if read := private & {name for stmt in outside for name in stmt.deps()}:
                raise UnbindableProjection(f"the projection reads {sorted(read)}, which only the tiled root defines")
        proj = list(dict.fromkeys([*siblings, *step]))
        # A STREAMED store (values = an observer's results) rides the recursion down to the leaf
        # so the scalar arm can splice it into the observed fold's reduce loop — applying it here
        # would land it in the projection tail, after a loop that is not yet emitted. One a sibling's
        # fold observes stands in the sibling's loop, which is emitted here.
        observed = observed_result_names(root)
        streamed = tuple(spec for spec in output_specs if set(spec.write.values) <= observed)
        streamed_ids = {id(spec) for spec in streamed}
        plain = tuple(spec for spec in output_specs if id(spec) not in streamed_ids)
        # An output sweep whose axis the peeled root's cone reads cannot wrap here: the peel binds
        # the root OUTSIDE the projection, so no wrap position inside ``proj`` encloses the reduce
        # and the sweep coordinate is a name nothing defines (DeepSeek-V4's fused
        # ``k_div_36_reduce``, whose per-column mean read the store sweep's column). The serial
        # fold realizes the shape whole — bind the UNPEELED projection so ``apply_output_specs``
        # wraps operand and projection together.
        if (swept := _swept_axis(root, plain)) is not None:
            _refuse_partitioned_sweep(root, ctx, swept)
            return _bind(op, ctx, tail, out_val, store, output_specs=output_specs)
        if plain:
            proj = apply_output_specs(proj, plain, observed=observed_result_names(op))
        # Two peel levels may each carry a sibling's copy of one shared cone; a statement is one value.
        around = [stmt.rename(lambda name: f"{name}__aside" if name in own else name) for stmt in (*proj, *tail)]
        joined = tuple(_one_value_per_name(dict.fromkeys(around)))
        return _factorize(root, ctx, tail=joined, out_val=out_val, store=store, output_specs=streamed)
    if output_specs and isinstance(op, Fold) and op.axis is None:
        # A zero-axis root with no operand edge still owns a real projection body. Reconstitute
        # its output specifications only after that body is emitted so an output sweep wraps every stmt
        # that reads the sweep coordinate.
        return _bind(op, ctx, tail, out_val, store, output_specs=output_specs)
    if output_specs:
        # A non-projection flat root. A STREAMED store (its values an observer's results) stays a
        # spec so the scalar arm splices it into the observed fold's reduce loop; a sweep the
        # root's own reduce reads wraps that loop, which only the serial fold realizes (the
        # degenerate arm's reconstitution); the rest reconstitute as the kernel tail.
        observed = observed_result_names(op)
        streamed = tuple(st for st in output_specs if set(st.write.values) <= observed)
        plain = tuple(st for st in output_specs if not set(st.write.values) <= observed)
        if (swept := _swept_axis(op, plain)) is not None:
            _refuse_partitioned_sweep(op, ctx, swept)
            return _bind(op, ctx, tail, out_val, store, output_specs=output_specs)
        return _bind(op, ctx, (*tail, *apply_output_specs((), plain)), out_val, store, output_specs=streamed)
    return _bind(op, ctx, tail, out_val, store)


def _peeled_root(edge, ctx: Ctx):
    """The node :func:`_factorize`'s peel binds for ``edge`` — through each zero-axis projection to
    the contraction root of a scheduled edge, else its :func:`root_operand` — or ``None`` when the
    peel reaches a slab alone."""
    node = edge
    while isinstance(node, Fold) and node.axis is None and node.operands:
        scheduled = tiled_edges(node.operands, lambda root: _root_is_scheduled(root, ctx))
        node = scheduled[0] if scheduled else root_operand(node.operands)
    return node


def _swept_axis(root, specs: tuple) -> str | None:
    """The output sweep axis ``root``'s cone reads, or ``None``."""
    return next((axis.name for spec in specs for axis in spec.sweep if axis.name in root.free_axes), None)


def _refuse_partitioned_sweep(root, ctx: Ctx, axis: str) -> None:
    """A sweep the reduce itself is evaluated over has to wrap the reduce loop, which only the
    serial fold can spell: a cooperative / ILP partition distributes the reduce across lanes it
    would have to re-run per swept cell, so the row is declined and the greedy retries the next
    one. A tile there is walked by the sweep's loop instead (:func:`_swept_tiles`). The schedule
    at stake is the ITERATING node's, which a chain of zero-axis projections may sit above —
    descend to it, or the decline reads an absent plan off the wrapper and binds a partitioned row
    as the serial fold, silently dropping the partition the row was priced on."""
    node = root
    while isinstance(node, Fold) and node.axis is None and node.operands:
        node = root_operand(node.operands)
    plan = ctx.sched.get("REDUCE", node) if isinstance(node, Fold) and node.axis is not None else None
    if plan is not None and (plan.coop > 1 or plan.reg > 1):
        raise UnbindableProjection(
            f"the bound reduce's cone reads output sweep axis {axis!r} — a cooperative / ILP partition cannot re-run the "
            "reduce per swept cell"
        )


def _merge_root_tiles(tiles: tuple[Tile, ...]) -> Tile:
    """Merge independently bound regions that use one physical grid and worker inventory.

    Roots that do not agree are a legality fact about the OFFERED row, not a malformed tree, so the
    refusal is typed for the materializer to decline and the greedy to try the next row. Raised
    plain it killed the compile outright — which is how a Gated DeltaNet chunk kernel came to have
    no compilable row at all once its grid stopped being promoted out from under one of its stores.
    """
    first = tiles[0]
    axes = {axis.name: axis for axis in first.axes}
    for tile in tiles[1:]:
        current = {axis.name: axis for axis in tile.axes}
        if current != axes:
            raise UnbindableProjection("output-tiled roots disagree on their physical grid")
        if (tile.block_threads, tile.aux_threads) != (first.block_threads, first.aux_threads):
            raise UnbindableProjection("output-tiled roots disagree on their worker inventory")

    local = {}
    body = []
    top_defs = set()
    for tile in tiles:
        for stmt in tile.body:
            declarations = stmt.local_decls()
            if declarations:
                prior = tuple(local.get(name) for name in declarations)
                if any(previous is not None and previous != stmt for previous in prior):
                    conflict = next(name for name, previous in zip(declarations, prior, strict=True) if previous not in (None, stmt))
                    raise UnbindableProjection(f"output-tiled roots require incompatible local buffer {conflict!r}")
                if all(previous is not None for previous in prior):
                    continue
                for name in declarations:
                    local[name] = stmt
            overlap = top_defs & set(stmt.defines())
            if overlap:
                raise UnbindableProjection(f"output-tiled roots reuse top-level SSA names: {sorted(overlap)}")
            top_defs.update(stmt.defines())
            body.append(stmt)
    return first.replace(body=Body(body))


def _scope_bindings(stmt: Statement) -> set[str]:
    """The names ``stmt`` binds in the scope it sits in: its own defines, plus the accumulators a
    loop exports (each ``Accum`` of its immediate body), which the code after the loop reads. Every
    other name bound inside exists only in that nested scope."""
    return set(stmt.defines()) | {child.name for body in stmt.nested() for child in body if isinstance(child, Accum)}


def _one_value_per_name(stmts) -> list:
    """Re-spell a name a later statement binds to a DIFFERENT value than the one already in scope.

    Sibling cones lower under ONE ``__aside`` tag: it keeps them off the root's names, not off each
    other's. Two peel levels that carry the same cone bind the same names to the same statements and
    the dedup above collapses them, which is what the tag is for. A placement cut breaks the tie — it
    replaces one level's cone with a workspace read and leaves the other computing in place — so the
    two bind one name to two values, an SSA fault (DeepSeek-V4's
    ``post1.k_div_64_reduce`` under a cut, where one ``in0`` is a broadcast constant and the other is
    the workspace the cut materialized, and both derive ``v73`` from it).

    The sweep is positional, which is what makes it right in one scope: a use before the second
    binding means the first value and a use after it means the second, exactly as the second binding
    would have read. Exported accumulators count as bindings too: a partial copy of
    a reduction is a different loop even when some outputs retain their original names.
    Nothing moves while the two agree.

    A different value is a statement not equal to the one already bound to the name. Each nested
    body is a C scope of its own and starts from the bindings around it. A binding inside it that
    equals the bound statement is an identical recomputation: it keeps the name, and C shadowing
    declares it again in the inner scope (the Qwen3.8 NVFP4 decode conv/in-proj kernel recomputes
    its gate inside a nested loop after reading the outer gate). The pass re-spells a different
    statement ``<name>__s<N>`` at its own binding, so the loop's reads ahead of it keep the outer
    name. Re-spelling the whole loop at the enclosing scope instead would rename those reads too,
    to a name declared only later or in a sibling scope.
    """

    def sweep(stmts, bound: dict[str, object], rename: dict[str, str]) -> list:
        out: list = []
        for stmt in stmts:
            spelled = stmt.rename(lambda name: rename.get(name, name)) if rename else stmt
            if spelled.nested():
                # Each nested body is a C scope of its own: it sees the bindings around it except the
                # statement's own accumulators, and the spellings; it re-spells a second value of a
                # name INSIDE it, and what it binds stays inside (a projection distributed over a
                # reduce's lanes is one sweep loop holding a sibling's copy of the root's cell beside
                # the projection's own). The code below compares the accumulators the statement exports
                # at its own scope, with the earlier loop that bound the same accumulator there. Inside,
                # an identical copy of a reduce loop would see its ``Accum`` clash with that loop.
                exported = _scope_bindings(spelled)
                around = {name: value for name, value in bound.items() if name not in exported}
                spelled = spelled.with_bodies(tuple(Body(sweep(list(body), dict(around), dict(rename))) for body in spelled.nested()))
            for original in sorted(_scope_bindings(spelled)):
                name = rename.get(original, original)
                if bound.get(name, spelled) != spelled:
                    rename[original] = f"{original}__s{len(rename)}"
                    spelled = spelled.rename(lambda name: rename.get(name, name))
            for name in _scope_bindings(spelled):
                bound[name] = spelled
            out.append(spelled)
        return out

    return sweep(stmts, {}, {})


def _bind_roots(op: Fold, ctx: Ctx, output_specs: tuple) -> Tile:
    """Bind compatible independent contraction roots separately, then share their physical grid.
    A root's tail is its region's projection: the epilogue term over it (its other operands
    emitted ahead of its step) and the root-body statements its outputs read."""
    tiles = []
    for index, (root, region, body, owned_specs) in enumerate(projection_regions(op, output_specs)):
        # The sweep its stores ride wraps the root's tail alone, outside the reduce, so a root whose cone reads it
        # binds only where nothing partitions the reduce, as on the single-root peel.
        if (swept := _swept_axis(root, owned_specs)) is not None:
            _refuse_partitioned_sweep(root, ctx, swept)
        epilogue: list[Statement] = []
        if region is not root:
            epilogue = [*(s for edge in region.operands if edge is not root for s in edge.lower(axes=ctx.sched.tile.axes)), *region.step()]
        tail = tuple(apply_output_specs([*epilogue, *body], owned_specs))
        tiles.append(_bind(root, ctx, tail, root.exposes[0], frag_ns=f"_r{index}"))
    return _merge_root_tiles(tuple(tiles))


def _swept_tiled(op, ctx: Ctx) -> tuple:
    """The contractions of ``op`` whose ``TILE`` is walked by a loop of the block: their output rides a store's
    sweep (:meth:`Sched.swept`), so their cells are the block's threads and no root of the launch."""
    sched = ctx.sched
    if sched.schedule is None or not isinstance(op, Fold):
        return ()
    swept = sched.tile.swept_sites
    return tuple(site.node for site in sched.tile.sites if sched.tile.node_id(site.node) in swept and sched.tile_of(site.node) is not None)


def _tiled_cell(
    c, tile, ctx: Ctx, epi: list, lead: tuple, frag_ns: str, *, store=None, inner=None, one_wave=False, workers=None, site=None, axes=None
):
    """A contraction's tile below its grid level: the unit tile, its state, its reduce region and its store sink.
    The tiled arm of :func:`_bind` seals it over the launch and :func:`_swept_tiles` walks it over the sweep. ``site``
    is the node the schedule holds, where ``c`` is it rewritten, over ``axes`` beside the kernel's."""
    site = c if site is None else site
    root_site = ctx.sched.site_of(site)
    # A tensor-core tile folds a rectangle of every position, so of the warp tiers the chunk tier alone reads a
    # range, and only its carrier's: the key bounds and the mask of the block a bound cuts. A scalar tile's thread
    # walks the range of its own cell, so it holds one register cell along each axis the range reads. The schedule
    # offers no other tile on a term that walks one (``TileOp.contracts``, ``_chunk_refusal``,
    # ``_plan_node_refusal``).
    if c.range is not None:
        reads = {name for bound in c.range for name in bound.free_vars()}
        one_cell = all(side is None or side.reg == 1 or side.axis.name not in reads for side in tile.mn)
        if not (c.chunked() and (tile.is_warp or one_cell)):
            raise UnbindableProjection(f"the tiled lowering of {root_site.path} folds every position of an axis that walks a range")
    if inner is not None and inner[0].range is not None:
        raise UnbindableProjection(f"the chunk of {root_site.path} covers a score that walks a range")
    stage = ctx.sched.get("STAGE", site)
    # The cone's K seam, read straight off the inline operand node (``None`` for a gmem-``Load``
    # A — its whole body is the per-cell fill). The node's K with its extent: the term names it, the kernel's axis
    # table holds it.
    k_axis = ctx.sched.axis_of(c.axis)
    axes = (*ctx.sched.tile.axes, *(axes or ()))
    seam = cone_seam(c.operands[0], k_axis.name, axes) if c.operands[0].as_slab() is None else None
    state_decls, reduce_region = reduce_codegen(
        c, tile, stage, ctx.inputs, workers, seam, lead, frag_ns, k_axis=k_axis, axes=axes, inner=inner, one_wave=one_wave
    )
    if store is None:
        store = store_sink(
            c, tile, Body(tuple(epi)), lead, frag_ns, stage=stage, k_axis=k_axis, axes=axes, inner=inner, outputs=ctx.sched.tile.outputs
        )
    return unit_tile(register_tile(atomize(tile.atom.shape[:2]), tile.mn), tile.mn), state_decls, reduce_region, store


def _swept_tiles(op, ctx: Ctx, body: list[Statement], output_specs: tuple, lane: Axis) -> list[Statement]:
    """``body`` with each region whose contraction takes a tile over the block's sweep bound by that tile.

    The tile is the grid tile, its block level walked by a loop of the block where the grid does not bind the axis:
    the threads ``lane`` counts are its units and lanes, every thread past them idle while it runs. It stands where
    the scalar lowering placed the region's sweep, inside the rounds of a loop that runs in order, so the barriers
    the block places between its statements fence it as they fence that loop."""
    for index, root in enumerate(_swept_tiled(op, ctx)):
        found = swept_projection(op, output_specs, root, ctx.sched.tile.axes)
        if found is None:
            raise UnbindableProjection(f"the tile over the sweep at {ctx.sched.site_of(root).path} is no region's contraction")
        epi, owned = found
        tile = ctx.sched.tile_of(root)
        # A side whose sweep axes are the digits of one coordinate tiles that coordinate: its cell reads each digit
        # off it, which the bounds fold back to the coordinate wherever the operand reads all of them.
        coordinates, digits = [], {}
        for side, placed in zip(ctx.sched.swept_sides(root), tile.mn, strict=True):
            if len(side) > 1:
                coordinates.append(placed.axis)
                digits.update(_digits_read(side, placed.axis))
        names = {side.axis.name for side in tile.mn} | set(digits)
        # The coordinates around the tile — the grid's, and the sweeps outside its own two — are shared by its cells.
        outer = tuple(dict.fromkeys(axis for spec in owned for axis in spec.sweep if axis.name not in names))
        frag_ns = f"_s{index}"
        cell = root
        if digits:
            known = (*ctx.sched.tile.axes, *coordinates)
            ranges = {axis.name: Interval(0, axis.extent.as_static() - 1) for axis in known if axis.extent.is_static}
            sigma = Sigma(digits, folding=SimplifyCtx(ranges=ranges))
            cell, epi = root.rewrite({}, sigma), [stmt.substitute(sigma) for stmt in epi]
        t, state_decls, reduce_region, sink = _tiled_cell(
            cell, tile, ctx, epi, (*ctx.grid, *ctx.serial, *outer), frag_ns, site=root, axes=tuple(coordinates)
        )
        sealed = grid_tile(
            t,
            mn=tile.mn,
            block_threads=tile.launch_threads,
            lanes=tile.atom.lanes,
            state_decls=state_decls,
            reduce_region=reduce_region,
            store=sink,
        )
        stmt = _respelled(_walked(sealed, {side.block for side in tile.mn}, lane), frag_ns)
        body = _spliced(body, owned, names, stmt, lane)
    return body


def _digits_read(digits: tuple[Axis, ...], coordinate: Axis) -> dict[str, Expression]:
    """Each of ``digits``, the highest first, read off the one ``coordinate`` they are the digits of."""
    reads, below = {}, 1
    for axis in reversed(digits):
        position = BinaryExpression("/", Var(coordinate.name), Literal(below, "int")) if below > 1 else Var(coordinate.name)
        last = axis is digits[0]
        reads[axis.name] = position if last else BinaryExpression("%", position, Literal(axis.extent.as_static(), "int"))
        below *= axis.extent.as_static()
    return reads


def _respelled(stmt: Statement, prefix: str) -> Statement:
    """``stmt`` with each shared-memory buffer it declares spelled under ``prefix``: the slabs of two tiles in one
    kernel take two names. The loads and stores of a buffer rename with it (``rename_buffers``), and so does the
    barrier a TMA fill names (``mbar``), which is a buffer of its own."""
    names = {inner.name: f"{prefix}{inner.name}" for inner in Body((stmt,)).iter() if isinstance(inner, Smem)}

    def walk(inner: Statement) -> Statement:
        if isinstance(inner, Smem):
            return inner.replace(name=names[inner.name])
        if getattr(inner, "mbar", None) in names:
            inner = inner.replace(mbar=names[inner.mbar])
        if inner.nested():
            return inner.with_bodies(tuple(Body(tuple(walk(child) for child in body)) for body in inner.nested()))
        return inner

    (renamed,) = Body((walk(stmt),)).rename_buffers(names)
    return renamed


def _walked(sealed: Tile, blocks: set[str], lane: Axis) -> Statement:
    """``sealed``'s body run by the threads ``lane`` counts: its block axes walked by loops, its thread axes read off
    the thread's position, the last fastest, and the threads past them idle."""
    threads = tuple(axis for axis in sealed.axes if axis.name not in blocks)
    decode, stride = [], 1
    for axis in reversed(threads):
        extent = axis.extent.as_static()
        position = BinaryExpression("/", Var(lane.name), Literal(stride, "int")) if stride > 1 else Var(lane.name)
        decode.insert(0, Let(name=axis.name, value=BinaryExpression("%", position, Literal(extent, "int")), dtype=I32))
        stride *= extent
    # The schedule offers a tile over the sweep only under a WORK that holds its cells, all of them where it stages
    # its operands, since every thread of the block meets its barriers (``ClassicScheduleContext._sweep_refusal``).
    assert stride <= lane.extent.as_static(), f"a tile over the sweep of {stride} threads in a block of {lane.extent.as_static()}"
    assert stride == lane.extent.as_static() or not any(isinstance(stmt, Sync) for stmt in sealed.body.iter()), (
        f"a tile over the sweep of {stride} threads with barriers in a block of {lane.extent.as_static()}"
    )
    # A slab is the block's, declared once ahead of the loops that walk the tile.
    declared = tuple(stmt for stmt in sealed.body if isinstance(stmt, Smem))
    stmts: tuple = tuple(stmt for stmt in sealed.body if not isinstance(stmt, Smem))
    if any(isinstance(stmt, CpAsyncCommit) for stmt in Body(stmts).iter()):
        # A ring's last chunk prefetches a copy nothing reads, and a grid tile's K loop runs once, so nothing waits for
        # it. Here the next round fills the same slots again at once: the copy left in flight must land first.
        stmts = (*stmts, CpAsyncWait(group=0))
    for axis in reversed(tuple(axis for axis in sealed.axes if axis.name in blocks)):
        stmts = (Loop(axis=axis, body=Body(stmts)),)
    # The guard scopes the thread coordinates too: each tile reads its own under the names its atom spells.
    return Cond(cond=BinaryExpression("<", Var(lane.name), Literal(stride, "int")), body=Body((*decode, *declared, *stmts)))


def _spliced(body: list[Statement], owned: tuple, names: set[str], stmt: Statement, lane: Axis) -> list[Statement]:
    """``body`` with the loop over a tile's axes that holds its region's stores replaced by ``stmt``: the outermost
    such loop, below the loops whose rounds run in order. A sweep loop inside it that is none of the tile's axes
    stands around ``stmt`` (:func:`_around`).

    A sweep loop the region shares with another output's loop is split around it. Its iterations are independent,
    since the block's threads take them in any order, so each part keeps the order its statements had in each
    iteration. A sweep beside the tile's own two that ``lane`` shares out over the threads is walked in order for
    the tile, since the tile's cells are those threads."""
    writes = {(spec.write.output, tuple(spec.write.index)) for spec in owned}
    found = False

    def walk(stmts) -> list[Statement]:
        nonlocal found
        out: list[Statement] = []
        for candidate in stmts:
            if not _writes(candidate) & writes:
                out.append(candidate)
            elif isinstance(candidate, Loop) and candidate.axis.name in names:
                if found:
                    raise UnbindableProjection("the stores of a tile over the sweep stand in two loops over its axes")
                found = True
                out.extend(_split(candidate, writes, _around(candidate, writes, names, stmt, lane)))
            elif isinstance(candidate, Loop) and lane.name in candidate.walk()[0].free_vars():
                first, end, _ = candidate.walk()
                if first != Var(lane.name):
                    raise UnbindableProjection(f"a tile over the sweep inside the sweep {candidate.axis.name} that starts past 0")
                mine = walk(_restricted([*candidate.body], writes))
                stepped = Loop.strided(
                    axis=candidate.axis, start=Literal(0, "int"), step=Literal(1, "int"), body=Body(tuple(mine)), end=end
                )
                out.extend(_split(candidate, writes, stepped))
            else:
                out.append(candidate.with_bodies(tuple(Body(walk(inner)) for inner in candidate.nested())))
        return out

    spliced = walk(body)
    if not found:
        raise UnbindableProjection("no loop over the tile's axes holds its region's stores")
    return spliced


def _around(loop: Loop, writes: set, names: set[str], stmt: Statement, lane: Axis) -> Statement:
    """``stmt`` inside each loop that ``loop`` holds the stores ``writes`` names under and that walks none of the tile's
    axes ``names``, the outermost outside: a batch both operands index, or any sweep beside the tile's two. The tile's
    cells read its coordinate as one they share, and the iterations of a sweep are independent, so its loop may stand
    around the tile. One the threads ``lane`` counts share out is walked in order, since the tile's cells are those
    threads."""
    around, inner = [], loop
    while len(holding := [child for child in inner.body if _writes(child) & writes]) == 1 and isinstance(holding[0], Loop):
        inner = holding[0]
        if inner.axis.name not in names:
            around.append(inner)
    loops = (inner for inner in Body((loop,)).iter() if isinstance(inner, Loop) and inner.axis.name not in names)
    beside = {inner.axis.name for inner in loops if _writes(inner) & writes}
    if beside != {inner.axis.name for inner in around}:
        raise UnbindableProjection(f"a sweep beside a tile over the sweep stands apart from its stores: {sorted(beside)}")
    for outer in reversed(around):
        first, end, _ = outer.walk()
        if lane.name not in first.free_vars():
            stmt = outer.with_bodies((Body((stmt,)),))
            continue
        if first != Var(lane.name):
            raise UnbindableProjection(f"a tile over the sweep inside the sweep {outer.axis.name} that starts past 0")
        stmt = Loop.strided(axis=outer.axis, start=Literal(0, "int"), step=Literal(1, "int"), body=Body((stmt,)), end=end)
    return stmt


def _writes(stmt: Statement) -> set:
    """The stores ``stmt`` holds, at any depth, as ``(output, index)``."""
    return {(inner.output, tuple(inner.index)) for inner in Body((stmt,)).iter() if isinstance(inner, Write)}


def _split(loop: Loop, writes: set, stmt: Statement) -> list[Statement]:
    """``loop`` split into runs of its body in order, the run of the stores ``writes`` names as ``stmt`` and each run
    of the others as the loop nest restricted to its stores: the iterations are independent, so the runs keep the
    order the statements had in each. A statement that holds stores of both goes ahead of or after the tile by the
    buffers one part stores and the other loads (:func:`_ordered`)."""
    runs: list[tuple[bool, set]] = []
    for inner in loop.body:
        held = _writes(inner)
        mine, theirs = held & writes, held - writes
        parts = [(True, mine), (False, theirs)] if _ordered(inner, writes) else [(False, theirs), (True, mine)]
        for part, keep in parts:
            if not keep:
                continue
            if runs and runs[-1][0] == part:
                runs[-1][1].update(keep)
            else:
                runs.append((part, set(keep)))
    if sum(part for part, _ in runs) != 1:
        raise UnbindableProjection("the stores of a tile over the sweep stand apart in its loop")
    return [stmt if part else _restricted([loop], keep)[0] for part, keep in runs]


def _ordered(loop: Statement, writes: set) -> bool:
    """Whether the stores ``writes`` names go ahead of the others of ``loop``: where one part stores a buffer the
    other loads, the part that touched it first in an iteration; with no such buffer, the part whose store comes
    first. A load is a part's by its place in ``loop``, since two loads may be the same statement. Two parts that share
    such a buffer inside a loop whose rounds run in order, the steps of a state, are not split: run after every step, a
    part would read what the last one left."""
    parts = (_restricting([loop], writes), _restricting([loop], _writes(loop) - writes))
    if not parts[0] or not parts[1]:
        return True
    # Each part is ``loop`` restricted: one statement, with where it took its statements from.
    stored = [{inner.output for inner in Body((part[0][0],)).iter() if isinstance(inner, Write)} for part in parts]
    loads = [{at for at, inner in _kept(loop, part[0][1][1], ()) if isinstance(inner, Load)} for part in parts]
    bound = {name for inner in Body((loop,)).iter() for name in ({inner.axis.name} if isinstance(inner, Loop) else inner.defines())}
    order = set()
    for writer in (0, 1):
        for buffer in stored[writer]:
            # Where the other part reads the buffer, against the first store the writer makes in it: a load after it
            # reads the store, a load ahead of it reads what was there before. The other part's own stores are other
            # cells, the steps of the state this part seeds: a cell is stored once an iteration. A load of a slot no
            # iteration stores, the one an earlier step left, reads the same on either side of the stores.
            stores = [index for output, index in _writes(loop) if output == buffer and ((output, index) in writes) == (writer == 0)]
            touches = [
                isinstance(inner, Write)
                for at, inner in _placed(loop, ())
                if (isinstance(inner, Write) and inner.output == buffer and tuple(inner.index) in stores)
                or (
                    isinstance(inner, Load)
                    and inner.input == buffer
                    and at in loads[1 - writer]
                    and not all(_apart(index, inner.index, bound) for index in stores)
                )
            ]
            if False not in touches:
                continue
            if any(in_order(inner) and _writes(inner) & writes and _writes(inner) - writes for inner in Body((loop,)).iter()):
                raise UnbindableProjection(f"a tile over the sweep reads {buffer} in the steps of another output of its loop")
            at = touches.index(True)
            if False in touches[:at] and False in touches[at + 1 :]:
                raise UnbindableProjection(f"a tile over the sweep and another output of its loop both touch {buffer} out of order")
            order.add(writer == 0 if False not in touches[:at] else writer == 1)
    if not order:
        order = {next((inner.output, tuple(inner.index)) in writes for inner in Body((loop,)).iter() if isinstance(inner, Write))}
    if len(order) > 1:
        raise UnbindableProjection("a tile over the sweep and another output of its loop each read what the other stores")
    return order.pop()


def _apart(stored: tuple, loaded: tuple, bound: set[str]) -> bool:
    """Whether no iteration of a loop loads at ``loaded`` a cell that one stores at ``stored``: an entry of the two
    indices reads none of the names ``bound`` inside the loop, and differs at every value of the coordinates around it."""
    for to, at in zip(stored, loaded, strict=True):
        names = to.free_vars() | at.free_vars()
        coordinates = SimplifyCtx({name: Interval(0, 1 << 30) for name in names})
        if not names & bound and BinaryExpression("==", to, at).simplify(coordinates) == Literal(0, "int"):
            return True
    return False


def _placed(stmt: Statement, at: tuple):
    """``stmt`` and every statement inside it, in order, each with its place: the body and the index in it of each
    statement on the way down from ``stmt``."""
    yield at, stmt
    for which, body in enumerate(stmt.nested()):
        for index, inner in enumerate(body):
            yield from _placed(inner, (*at, which, index))


def _kept(stmt: Statement, source, at: tuple):
    """The statements of ``stmt`` a restriction keeps, with their places (:func:`_placed`): ``source`` is where it
    took its statements from (:func:`_restricting`), ``None`` where it kept ``stmt`` whole."""
    if source is None:
        yield from _placed(stmt, at)
        return
    yield at, stmt
    for which, (body, part) in enumerate(zip(stmt.nested(), source, strict=True)):
        for index, inner in part:
            yield from _kept(body[index], inner, (*at, which, index))


def _restricted(stmts, keep: set) -> list[Statement]:
    """``stmts`` with only the stores ``keep`` names: a loop or condition left with no store and nothing read goes,
    and so does a statement whose names nothing left reads."""
    return [stmt for stmt, _ in _restricting(stmts, keep)]


def _restricting(stmts, keep: set) -> list[tuple[Statement, tuple]]:
    """:func:`_restricted`, each statement with where it came from: its index in ``stmts`` and, for each of its bodies,
    the same of the statements it kept there, or ``None`` where it is the statement of ``stmts`` whole."""
    out: list[tuple[Statement, tuple]] = []
    for index, candidate in enumerate(stmts):
        if isinstance(candidate, Write):
            if (candidate.output, tuple(candidate.index)) in keep:
                out.append((candidate, (index, None)))
        elif not _writes(candidate):
            out.append((candidate, (index, None)))
        else:
            parts = [_restricting(inner, keep) for inner in candidate.nested()]
            bodies = tuple(Body(tuple(stmt for stmt, _ in part)) for part in parts)
            out.append((candidate.with_bodies(bodies), (index, tuple(tuple(source for _, source in part) for part in parts))))
    while dead := [
        at
        for at, (c, _) in enumerate(out)
        if not _writes(c)
        and not _scope_bindings(c) & {n for other, (o, _) in enumerate(out) if other != at for i in Body((o,)).iter() for n in i.deps()}
    ]:
        out = [pair for at, pair in enumerate(out) if at not in dead]
    return out


def has_write(stmts: list[Statement]) -> bool:
    """Any ``Write`` reachable in ``stmts`` (deep — a projection's output sweep nests its
    ``Write`` inside a per-cell ``Loop``)."""
    for s in stmts:
        if isinstance(s, Write):
            return True
        if any(has_write(list(b)) for b in s.nested()):
            return True
    return False


def with_store(stmts: list[Statement], output: str, grid, value: str) -> list[Statement]:
    """Append the output-store glue when the body has none — a bare reduction / contraction produces
    its finalized value as the SSA name ``value`` (the carrier state / accumulator, or a projection's
    last def) that must be written to the output buffer at the grid cell. A body that already carries
    a ``Write`` needs no glue (``value`` is left unread). The caller resolves ``value`` off the node
    (the root's primary exposed name / the recursion's produced ``Handle``) so this helper stays node-agnostic."""
    if has_write(stmts):
        return stmts
    index = tuple(Var(ax.name) for ax in grid)
    return [*stmts, Write(output=output, index=index, values=(value,))]


def _inner_site(c, ctx: Ctx) -> tuple | None:
    """The nested contraction a CHUNKED twisted carrier folds against, as ``(node, placed tile)``.

    ``None`` for every other node — a planar contraction folds its own operands and has no second
    site inside its step. The producer is the one the schedule already keyed the fragment seam on
    (``ContractionFacts.producer``), so this reads it rather than re-deriving it."""
    if not (isinstance(c, Fold) and c.chunked()):
        return None
    facts = ctx.sched.tile.contractions.get(ctx.sched.tile.node_id(c))
    producer = facts.producer if facts is not None else None
    return None if producer is None else (producer, ctx.sched.tile_of(producer))


def _bind(op, ctx: Ctx, tail: tuple, out_val: str, store=None, *, output_specs: tuple = (), frag_ns: str = "") -> Tile:
    """The ONE root binder — every kernel binds through the same pipeline: read WHICH AXES the
    schedule tiles off the node, build the fold region, and seal through the one :func:`grid_tile`
    finalizer. The cases are points of one ``(output-tiling) × (reduce-folding)`` space, selected by
    the schedule — never separate emitters:

    - a contraction tiles its OUTPUT ``(m, n)`` axes — register / warp cells through
      ``atomize → register_tile → unit_tile``, the reduce (K) serial per cell from the atom's
      :func:`reduce_codegen`, and ``store`` the per-cell sink (default :func:`store_sink`). Its projection
      arrives as ``tail`` — peeled off the wrapping zero-axis fold, the ONE home for a projection; the bare
      grid-``Write`` glue is synthesized here (it needs ``ctx.output``, so it can't ride the node).
    - a :class:`Fold` whose :class:`Reduce` cooperates tiles its REDUCE axis instead
      (:func:`_tile_reduce_axis` — ``coop`` lanes at the unit level, ``reg`` ILP chains at the
      register level, the carrier merge closing the fold). The output stays one cell per thread:
      the 1×1 ``atomize`` with the whole grid riding ``lead_axes`` untiled.
    - anything else (a pure pointwise zero-axis fold, a trivial plan) tiles NOTHING — the degenerate
      one-thread-per-cell fold: the per-cell body (``op.lower()``; a serial reduce ``Loop`` sits
      inside it) + ``tail`` + the ``out_val`` store glue is the whole fold region."""
    grid = tuple(ctx.grid)
    # The OUTPUT-tiled dispatch: contraction whose schedule holds a TILE slice, over a
    # grid with an ``(m, n)`` pair to place it on. The node is pure algebra; the tiled reading comes
    # off the slice, which arrives ALREADY PLACED from ``Sched.tile_of`` (the ``(m, n)`` pair is a
    # function of the site, so the binding lives on the scheduling structure, not here) — the
    # geometry the atom reads is the slice's own, not a separate view object's. A stored node
    # WITHOUT a TILE slice takes the reduce tiers instead (the per-cell / coop-K forms), where the
    # whole grid rides untiled.
    c = op
    tile = ctx.sched.tile_of(op) if isinstance(op, Fold) and op.as_contraction() is not None else None
    tiled = tile is not None and tile.axes is not None and len(grid) >= 2
    # The NESTED site this node folds a chunk of at a time — the twisted carrier's score, whose
    # own ``TILE`` the schedule decided beside this one; only the tensor-core tier folds it. The
    # fragment seam already made the two agree (one warp column on the score, its N tile the chunk);
    # the emission needs the node and its placed geometry to build the chunk's score tile.
    inner = _inner_site(c, ctx) if tiled and tile.is_warp else None
    # Any other tile at or below this node, and any transport below it, would be dropped: the serial
    # arm lowers the whole subtree per cell, and the tiled arm evaluates its cone per cell in the fill.
    # A tile over the block's sweep binds its own operands' transport (:func:`_swept_tiles`).
    # Only the sweep arm walks them, so every other arm refuses them with the rest.
    swept = {id(node) for node in _swept_tiled(op, ctx)}
    kept = {id(node) for node in (op if tiled else None, inner[0] if inner is not None else None) if node is not None}
    root_site = ctx.sched.site_of(op)

    def refuse_dropped(realized: set) -> None:
        for site in ctx.sched.tile.sites:
            below = site.under(root_site)
            if (below or site.node is op) and id(site.node) not in realized and ctx.sched.tile_of(site.node) is not None:
                arm = "tiled" if tiled else "serial"
                raise UnbindableProjection(f"{arm} lowering of {root_site.path} cannot realize TILE at {site.path}")
            if below and id(site.node) not in realized - kept and ctx.sched.get("STAGE", site.node) is not None:
                raise UnbindableProjection(f"lowering of {root_site.path} cannot realize STAGE at {site.path}")

    if tiled:
        refuse_dropped(kept)
        epi = list(tail)
        if not has_write(epi):
            epi = with_store(epi, ctx.output, grid, c.exposes[0])
        # The leading (batch / ksplit) grid axes ride untiled below the ``(m, n)`` cell — the GRID's
        # fact, not the tiled cell's, so they are threaded to the emission that needs them (the
        # per-cell rename's shared coordinates) from here, where the kernel grid is in hand. Every
        # grid axis the pair does NOT bind rides, which is the grid's trailing two only when the
        # placement orients onto them: merged sibling linears put two distinct output widths on one
        # grid (N 32 beside N 64), the pair binds one of them, and a positional ``grid[:-2]`` then
        # dropped the other — leaving an axis no block, unit or lead var defines.
        lead = tuple(axis for axis in grid if axis.name not in {bound.name for bound in tile.axes})
        # A launch that fits the card in one wave at one CTA per SM takes as long as its longest
        # CTA, so a per-CTA early stop cannot shorten it and only costs the static trip count;
        # the chunk tier keeps the whole stream there. The CTA-per-SM half is not known here
        # (registers are ptxas's), so the test is the conservative one: fewer CTAs than SMs.
        ctas = launch_ctas(lead, tile.mn)
        one_wave = ctas is not None and 0 < ctx.sm_count and ctas <= ctx.sm_count
        t, state_decls, reduce_region, sink = _tiled_cell(
            c, tile, ctx, epi, (*lead, *ctx.serial), frag_ns, store=store, inner=inner, one_wave=one_wave, workers=ctx.workers
        )
        mn, bt, lanes = tile.mn, tile.launch_threads, tile.atom.lanes
    else:
        # The reduce partition rides the :class:`Fold` node; ``None`` for a pure pointwise /
        # scalar per-cell zero-axis ``Fold`` (no partition). Every partitioned reduction is a
        # ``Fold`` node (a projecting zero-axis
        # ``Fold`` was already peeled off by :func:`_factorize`).
        plan = (ctx.sched.get("REDUCE", op) or Reduce()) if isinstance(op, Fold) else None
        t, mn, lead, lanes = atomize((1, 1)), (None, None), grid, 1
        # The root and the members of its chain carry their own partitions; every partitioned one
        # strides around ONE lane axis, in body order (:func:`_tile_reduce_axis`).
        members = chain_members(op) if isinstance(op, Fold) and op.axis is not None else ()
        parts = tuple(
            (member, p)
            for member in (*members, op)
            if (p := ctx.sched.get("REDUCE", member)) is not None and (p.coop > 1 or p.reg > 1) and not p.coop_transposed
        )
        if parts:
            refuse_dropped(kept)
            state, fold, close, lane = _tile_reduce_axis(op, parts, ctx, tail, out_val, output_specs)
            t = replace(t, axes=(lane,)) if lane is not None else t
            bt = lane.extent.as_static() * ctx.packed_cells if lane is not None else None
        elif plan is None or (plan.coop <= 1 and plan.reg <= 1):
            # The TERM places its own stores (``Fold.lower``): a sweep store's loop opens around
            # exactly the terms evaluated over that sweep, so sibling sweeps stay siblings, and a
            # streamed store rides its observed fold's reduce loop — the one placement rule the
            # kernel's identity (``TileOp.loop_body``) already reads.
            axes = ctx.sched.tile.axes
            bound = frozenset(axis.name for axis in (*ctx.grid, *ctx.sched.tile.place.serial))
            placed = op.lower(bound, output_specs, axes) if output_specs else op.lower(axes=axes)
            body = _one_value_per_name(dict.fromkeys([*placed, *tail]))
            # A kernel whose only work is a FREE output sweep — the elementwise half a placement
            # cut leaves behind a reduction — distributes that sweep across threads exactly as a
            # cooperating reduce distributes its projection (:func:`_lane_close`). Each lane owns a
            # strided slice of the sweep and writes its own cells, so there is nothing to combine
            # and no store to guard. Without a width the arm stays the one-thread-per-cell fold.
            width = ctx.sweep_workers
            if width > 1 and any(isinstance(s, Loop) and not s.is_reduce for s in body):
                refuse_dropped(kept | swept)
                lane = Axis(name="sweep_co", extent=width)
                shared = _swept_tiles(op, ctx, _lane_close(body, lane, width, ctx, out_val), output_specs, lane)
                state, fold, close, bt = [], shared, [], width
                t = replace(t, axes=(lane,))
            else:
                refuse_dropped(kept)
                state, fold, close, bt = [], with_store(body, ctx.output, grid, out_val), [], None
        else:
            refuse_dropped(kept)
            # The ``coop-t`` k-major matvec partition: the output axis splits into a shrunk
            # ``<out>_blk`` grid axis and ``n_lane`` output threads, with ``k_co`` between them.
            # B loads coalesce across lanes; a partial last block clamps reads and guards stores.
            state, fold, close, lanes_axes, out_ax = _tile_reduce_axis_transposed(op, plan, ctx, tail, out_val)
            blk = Axis(
                name=f"{out_ax.name}_blk",
                extent=out_ax.extent.ceil_div(plan.coop_output_lanes * plan.coop_columns),
                window=Window(parent=out_ax),
            )
            lead = tuple(blk if a.name == out_ax.name else a for a in grid)
            t = replace(t, axes=lanes_axes)
            bt = plan.coop

        def state_decls(_cells):
            return state

        def reduce_region(_cells, _offset, _mn):
            return [], fold

        def sink(_i, _j, _offset, _mn):
            return close

    return grid_tile(
        t,
        mn=mn,
        lead_axes=lead,
        block_threads=bt,
        lanes=lanes,
        state_decls=state_decls,
        reduce_region=reduce_region,
        store=sink,
        # The scheduler stamps ``workers`` on scheduled contractions; every other arm arrives with
        # ``None`` — safe to thread unconditionally.
        workers=ctx.workers,
        raster=ctx.raster,
    )


# ---- the tiled REDUCE axis (cooperative / ILP) -------------------------------------------------- #
# A PLANAR / TWISTED monoid reduce (sum / max / mean / RMSNorm / softmax / the coop-KV TWISTED flash
# reduce) partitions the reduce axis ``coop`` ways across the CTA's threads (cooperation) and ``reg``
# ways across per-thread register accumulators (ILP). The serial reduce ``Loop`` becomes a
# loop of step ``coop·reg``; for ``reg > 1`` its body is replicated ``reg`` times
# (each copy offset by ``r·coop`` and folding its own accumulator). After the loop: the REG tree
# folds the ``reg`` accumulators into one (:meth:`Fold.merge`), then — if ``coop > 1`` — the
# cross-thread combine (:func:`emit_combine`), then the projection. The op tree + ``lower`` are
# shared with the other tiers; only the partition changes.


def _mask_streamed(body: list[Statement], axis: str, offset: int, end, stream_identity: tuple[str, float] | None = None) -> list[Statement]:
    """Clamp-to-identity a masked tail copy's contribution: one that reads ``offset`` positions on, at or past ``end``,
    where the fold's walk stops. Two forms, selected by the CARRIER:

    **Plain (``id``) carrier** (``stream_identity is None``): mask each ``Accum``'s folded
    ``value`` — a ``Select`` of the value when ``axis + offset < end`` else the fold's own
    identity (``op.identity`` — ``sum`` → 0, ``max`` → −inf), so an out-of-range copy folds a
    no-op. Masking the FOLD (not the load) is what makes a **prologue** correct — ``sum(x·x)``
    past the extent needs the *additive* identity 0, which masking the load to the *multiply*
    identity (1) would not give.

    **Twisted carrier** (``stream_identity`` = ``(pivot term name in this copy, pivot fold
    identity)`` — −inf for the ``exp`` family): mask the PIVOT TERM — the per-element score value
    the whole merge chain derives from — which the twisted monoid absorbs by law (``max(m, −inf)
    = m``, the rescale ``exp(m − m) = 1``, the weight ``exp(−inf − m) = 0``, a lifted value
    channel folding ``0·V``). Per-``Accum`` masking is NOT sufficient there: the merge's shared
    intermediates (``t0 = max(m, s_raw)`` feeding the ``l·exp(m − t0)`` rescale) read the raw
    wrapped value, so a duplicate read larger than the running max silently down-scales the
    denominator while the masked pivot stays put (the 2026-07-09 symbolic-softmax r4
    miscompare). The clamp lands on the TERM, not the streamed loads: a flash score is computed
    by a nested Q@K contraction whose INPUT loads must stay raw (a dot of clamped −inf inputs is
    not the fold identity).

    Either way the streamed ``Load`` index is already wrapped in-bounds (``% extent`` via the
    caller's σ), so the read itself is safe."""
    cond = BinaryExpression("<", BinaryExpression("+", Var(axis), Literal(offset, "int")), end)
    out: list[Statement] = []
    if stream_identity is not None:
        term, identity = stream_identity
        renames: dict[str, str] = {}
        clamped = False
        for s in body:
            if renames:
                s = s.rewrite(lambda n: renames.get(n, n))
            out.append(s)
            if not clamped:
                defs = set(s.defines()) | {nm for b in s.nested() for st in b.iter() for nm in st.defines()}
                if term in defs:
                    ident, masked = f"{term}__id", f"{term}__mv"
                    out.append(Init(name=ident, identity=identity, dtype=F32))
                    out.append(Select(name=masked, branches=(SelectBranch(term, cond), SelectBranch(ident, Literal(1, "int")))))
                    renames[term] = masked
                    clamped = True
        assert clamped, f"masked twisted ILP copy: pivot term {term!r} not defined in the reduce body"
        return out
    for s in body:
        if isinstance(s, Accum):
            ident, masked = f"{s.name}__id", f"{s.name}__m"
            out.append(Init(name=ident, identity=s.op.identity, dtype=F32))
            out.extend(_named(s, f"{s.name}__v"))
            kept = SelectBranch(_named_value(s, f"{s.name}__v"), cond)
            out.append(Select(name=masked, branches=(kept, SelectBranch(ident, Literal(1, "int")))))
            out.append(s.replace(value=masked))
        else:
            out.append(s)
    return out


def _named(accum: Accum, name: str) -> list[Statement]:
    """The statement binding an accumulation's operand to ``name`` where a select branch needs a name: none when
    the operand is a name already."""
    return [] if isinstance(accum.value, Var) else [Assign(name, accum.value, dtype=F32)]


def _named_value(accum: Accum, name: str) -> str:
    """The name an accumulation's operand goes by after :func:`_named`."""
    return accum.value.name if isinstance(accum.value, Var) else name


def _replicate(
    body: Body, r: int, coop: int, axis: Axis, end, protected: frozenset[str], stream_identity: tuple[str, float] | None = None
) -> list[Statement]:
    """Copy ``r`` of the reduce body for the REG (ILP) fold. Copy 0 is the body verbatim.
    Copy ``r > 0`` suffixes every per-copy SSA name with ``__r{r}`` (its accumulator + temps
    are an independent chain) — EXCEPT the shared iteration coordinates in ``protected`` (the
    grid / reduce / lane axis vars, common to all copies) — and offsets its streamed reads by
    ``r·coop`` (σ on the reduce axis). With ``end``, where the walk stops short of a whole stride, a copy is masked:
    it wraps the read in-bounds (``% extent``) and clamps a contribution at or past ``end`` to a no-op
    (:func:`_mask_streamed`; ``stream_identity`` selects the twisted-carrier form)."""
    if r == 0:
        return list(body)
    offset = r * coop
    shifted = BinaryExpression("+", Var(axis.name), Literal(offset, "int"))
    index_expression = BinaryExpression("%", shifted, axis.extent_expression()) if end is not None else shifted
    sigma = Sigma({axis.name: index_expression})
    out = copy_cell(body, sigma, f"__r{r}", protected)
    if end is None:
        return out
    if stream_identity is not None:
        term, identity = stream_identity
        # The pivot term is body-defined, so this copy's spelling carries the copy suffix.
        stream_identity = (term if term in protected else f"{term}__r{r}", identity)
    return _mask_streamed(out, axis.name, offset, end, stream_identity)


def _restage_loads(stmts: list[Statement], buf: str, smem: str, n_grid: int, grid_vars: tuple) -> list[Statement]:
    """Rewrite every ``(grid…, k)`` scalar ``Load`` of ``buf`` to read ``smem[k]`` (the staged
    row), recursing into nested bodies. Other loads (and ``buf`` loads with a different index
    shape) pass through untouched."""
    out: list[Statement] = []
    for s in stmts:
        if isinstance(s, Load) and s.is_scalar and s.input == buf and len(s.index) == n_grid + 1 and tuple(s.index[:n_grid]) == grid_vars:
            out.append(Load(names=(s.name,), input=smem, index=(s.index[-1],)))
            continue
        bodies = s.nested()
        if bodies:
            s = s.with_bodies(tuple(Body(tuple(_restage_loads(list(b), buf, smem, n_grid, grid_vars))) for b in bodies))
        out.append(s)
    return out


def emit_combine(
    fold: Fold, t: str, n_threads: int, *, warp_size: int = WARP_SIZE, segmented: bool = False, inner: tuple[str, int] | None = None
) -> list[Statement]:
    """Build the cross-thread combine of a cooperative reduce — the algebra read off the
    ``red`` fold NODE's stored ``combine`` — over ``n_threads`` cooperating threads,
    reassigning the carried state in place.

    The mechanism per level is derived by :meth:`ReduceStage.combine`:

    - a ``SHFL`` fold → one ``WarpShuffle`` register butterfly. The XOR butterfly never
      crosses an aligned ``width``-lane group, so a lone ``SHFL`` is also the SEGMENTED
      per-row combine for strided-cooperative rows (caller passes ``segmented=True``).
    - a ``SMEM`` fold **after** a ``SHFL`` → the hierarchical cross-warp slab: lane-0 of each
      warp stages its broadcast state to a ``smem[n_warps]`` slab per component; one ``Sync``
      + ``TreeHalve(tid_var=warp, lane=lane)`` collapses across warps and broadcasts.
    - a standalone ``SMEM`` → the block slab: every thread stages its partial, one ``Sync``,
      a single ``TreeHalve`` reduces + broadcasts in place.

    The stored combine's surface (its results / second-operand params / its body, the state⊕state
    program) drives the nodes; the
    combine renders at the accumulator dtype (fp32 for a reduction, with the fold's own dtype
    honored when set)."""
    state = fold.combine.results
    state_b = fold.combine.params[len(state) :]
    prog = tuple(fold.combine.body)
    dtype = next((a.dtype for a in prog if a.dtype is not None), None) or F32

    bufs = tuple(f"{st}_smem" for st in state)
    if inner is not None:
        # The transposed (``coop-t``) combine: threads sharing an output lane sit ``scale``
        # apart in tid, so a shuffle would fold DIFFERENT outputs — always the segment-indexed
        # smem tree: ``n_threads`` k-slices × ``scale`` lanes per slab, each lane's tree
        # halving its own segment (``TreeHalve.inner``).
        iv, scale = inner
        slot = Var(t)
        if n_threads > warp_size:
            # The flat tree's high bits fold first. Rotate the warp bits to keep the same
            # within-warp, then cross-warp order as the ordinary cooperative combine.
            slot = BinaryExpression(
                "+",
                BinaryExpression("*", slot % warp_size, Literal(n_threads // warp_size, "int")),
                BinaryExpression("/", slot, Literal(warp_size, "int")),
            )
        idx = BinaryExpression("+", BinaryExpression("*", slot, Literal(scale, "int")), Var(iv))
        out: list[Statement] = [Smem(name=b, extents=(n_threads * scale,), dtype=dtype) for b in bufs]
        out += [Write(output=b, index=(idx,), values=(st,)) for b, st in zip(bufs, state, strict=True)]
        out.append(Sync())
        out.append(
            TreeHalve(
                bufs=bufs,
                state=state,
                state_b=state_b,
                combine_states=prog,
                length=n_threads,
                tid_var=Var(t),
                dtype=dtype,
                inner=(Var(iv), scale),
            )
        )
        return out
    folds = ReduceStage(Level.BLOCK, n_threads).combine(warp_size=warp_size, segmented=segmented)
    out = []
    for i, fold in enumerate(folds):
        if fold is FoldMove.SHFL:
            # The lane-level butterfly: warp-wide when followed by a cross-warp SMEM stage
            # (hierarchical), else the full ``n_threads`` (one warp / segment).
            width = warp_size if (len(folds) == 2 and folds[1] is FoldMove.SMEM) else n_threads
            out.append(WarpShuffle(state=state, state_b=state_b, combine_states=prog, length=width, dtype=dtype))
        elif fold is FoldMove.SMEM:
            hierarchical = i > 0 and folds[i - 1] is FoldMove.SHFL
            width = n_threads // warp_size if hierarchical else n_threads
            tid_var = "warp" if hierarchical else t
            out += [Smem(name=b, extents=(width,), dtype=dtype) for b in bufs]
            if hierarchical:
                # Lane-0 of each warp stages that warp's broadcast state, indexed by ``warp``.
                out.append(
                    Cond(
                        cond=BinaryExpression("==", Var("lane"), Literal(0, "int")),
                        body=tuple(Write(output=b, index=(Var("warp"),), values=(st,)) for b, st in zip(bufs, state, strict=True)),
                    )
                )
            else:
                out += [Write(output=b, index=(Var(tid_var),), values=(st,)) for b, st in zip(bufs, state, strict=True)]
            out.append(Sync())
            lane = Var("lane") if hierarchical else None
            out.append(
                TreeHalve(
                    bufs=bufs, state=state, state_b=state_b, combine_states=prog, length=width, tid_var=Var(tid_var), dtype=dtype, lane=lane
                )
            )
        else:  # FoldMove.ATOMIC / FoldMove.REG — cross-CTA / register tiers, not emitted by the intra-CTA walk.
            raise NotImplementedError(f"intra-CTA combine cannot emit {fold} (cta/reg tiers are future work)")
    return out


def combine_tail(fold: Fold, *, reg: int, coop: int, lane, inner: tuple[str, int] | None = None, columns: int = 1) -> list[Statement]:
    """The algebra-driven **partial merge** that follows a partitioned reduce loop — the one place the
    two partial-fold geometries are assembled: the REG-tree fold of the ``reg`` ILP register copies
    into copy 0 (:meth:`Fold.merge`), then — when threads cooperate (``lane`` is a lane :class:`Axis`,
    not ``None``) — the cross-thread :func:`emit_combine`. Both reassign the carried state **in place**
    (the survivor SSA names hold the full reduction), so the post-reduce projection reads them directly.

    Algebra-generic (the ⊕ read off ``fold``'s stored combine): a monoid reduce and a
    contraction's degenerate additive fold identically, so a cooperative reduce and a (future)
    cooperative-K contraction share this tail. ``Fold.merge`` keys a twisted combine's temps on
    the copy name, so each fold's internals are already unique."""
    merge: list[Statement] = [st for r in range(1, reg) for st in fold.merge(tuple(f"{n}__r{r}" for n in fold.combine.results))]
    if lane is not None:
        merge += emit_combine(_column_states(fold, columns), t=lane.name, n_threads=coop, inner=inner)
    return merge


def _tile_reduce_axis_transposed(
    op: Fold, plan, ctx: Ctx, tail: tuple, out_val: str
) -> tuple[list[Statement], list[Statement], list[Statement], tuple[Axis, ...], Axis]:
    """The ``coop-t`` (transposed) cooperative reduce — the k-major-B matvec partition:
    ``n_lane`` threads (innermost) sweep the OUTPUT axis so B loads coalesce across lanes at
    every k step, and ``coop/output_lanes`` ``k_co`` slices ride the upper thread bits. The emitted body
    keeps referencing the original output axis var — one σ substitutes it with
    ``blk·output_lanes + n_lane`` (the caller rebinds the shrunk output ``<out>_blk`` grid axis; an
    overhanging last block clamp-reads and guards its store). The combine is
    the segment-indexed smem tree (``emit_combine(inner=…)`` — never a shuffle: adjacent lanes
    hold different outputs); the projection stores guard on ``k_co == 0``, each lane writing its
    own cell. Unsupported here (the enumeration must not offer ``t`` on them): shared-row
    ``smem`` shared-row staging, distributed full-row projections (a ``Loop`` in the tail).

    With ``columns > 1`` (``coop-t/v<n>``) each lane owns ``n`` adjacent cells
    ``blk·output_lanes·n + n_lane·n + j``: the loop body, its prologue and the projection are copied once
    per column (SSA suffix ``__v<j>``, column 0 verbatim), so at each k step a lane's reads of B
    are one contiguous run the load vectorizer merges, and every column's state rides the one
    combine as extra components."""
    grid = ctx.grid
    coop, reg, columns = plan.coop, plan.reg, plan.coop_columns
    assert columns == 1 or reg == 1, "a coop-t band splits its lane over columns or over ILP chains, not both"
    lanes_n = plan.coop_output_lanes
    k_ways = coop // lanes_n
    assert coop % lanes_n == 0 and k_ways >= 1, f"b{coop}t needs a multiple of {lanes_n}"
    stage = ctx.sched.get("STAGE", op)
    assert not (stage is not None and stage.smem), "transposed coop cannot ride shared-row staging"
    *hoisted, rloop = op.lower(axes=ctx.sched.tile.axes)
    out_ax = _coalescing_axis(rloop, grid, ctx.inputs)
    guarded = _guard_reductions._guard(Body((*hoisted, rloop, *tail)), frozenset(ax.name for ax in (*grid, *ctx.serial)))
    stops = guarded[len(hoisted)].walk()[1]
    predicate = stops.cond if isinstance(stops, TernaryExpression) else None

    def uniform_parts(expression):
        if isinstance(expression, BinaryExpression) and expression.op == "&&":
            return (*uniform_parts(expression.left), *uniform_parts(expression.right))
        return (expression,) if out_ax.name not in expression.free_vars() else ()

    uniform = uniform_parts(predicate) if predicate is not None else ()
    axis = rloop.axis
    stride = k_ways * reg
    # One loop folds every column a lane owns, and a range that reads an output axis may differ between them: the
    # schedule offers a fold that walks one a single column (``refusals._reduction_domain``).
    if columns > 1 and any(a.name in bound.free_vars() for a in ctx.free for bound in rloop.range or ()):
        raise UnbindableProjection(f"a coop-t band folds its {columns} columns in one loop, and {axis.name!r} walks a range over its cell")

    n_lane = Axis(name=f"{out_ax.name}_ln", extent=lanes_n)
    k_co = Axis(name=f"{axis.name}_co", extent=k_ways) if k_ways > 1 else None
    start = Var(k_co.name) if k_co is not None else Literal(0, "int")
    blk_name = f"{out_ax.name}_blk"
    # The swept cell this lane owns. An extent not divisible by the output span leaves
    # the last block's upper lanes OVERHANGING: they clamp-read the last valid
    # column (a duplicate sweep, in-bounds) and their store is discarded by the guard below — the
    # same masked-overhang contract the tiled contraction's ``clamp_to`` / ``Cond`` pair states.
    span = lanes_n * columns
    base = BinaryExpression(
        "+", BinaryExpression("*", Var(blk_name), Literal(span, "int")), BinaryExpression("*", Var(n_lane.name), Literal(columns, "int"))
    )
    cells = (
        [BinaryExpression("+", base, Literal(j, "int")) for j in range(columns)]
        if columns > 1
        else [BinaryExpression("+", BinaryExpression("*", Var(blk_name), Literal(lanes_n, "int")), Var(n_lane.name))]
    )
    out_ext = out_ax.extent_expression()
    overhang = not (out_ax.extent.is_static and out_ax.extent.as_static() % span == 0)

    protected = _shared_names(rloop, grid, blk_name, n_lane.name, *out_ext.free_vars(), *((k_co.name,) if k_co is not None else ()))
    copies = _register_copies(op, rloop, reg, k_ways, stride, protected)
    tail_stmts = with_store(list(tail), ctx.output, grid, out_val)

    # One copy of the prologue, the body and the projection per column. The prologue's names are
    # renamed with its column, so they come off ``protected``; everything shared (grid, reduce and
    # lane coordinates) passes through. A name the prologue defines inside a loop (a hoisted fold's
    # carrier) is one of them: two columns folding one carrier would seed it twice in one scope.
    hoisted_defs = Body(tuple(hoisted)).defined
    per_column = protected - hoisted_defs if columns > 1 else protected
    sweep: list[list[Statement]] = []
    body: list[list[Statement]] = []
    stores: list[Statement] = []
    for j, cell in enumerate(cells):
        suffix = f"__v{j}" if j else ""
        read = Sigma({out_ax.name: clamp_to(cell, out_ext) if overhang else cell})  # the sweep's reads
        sweep.append(copy_cell(hoisted, read, suffix, per_column))
        body.append(copy_cell(copies, read, suffix, per_column))
        # The guarded projection: in range by the guard, so no clamp.
        store = copy_cell(tail_stmts, Sigma({out_ax.name: cell}), suffix, per_column)
        stores += [Cond(cond=BinaryExpression("<", cell, out_ext), body=tuple(store))] if overhang else store
    # The lane's loop walks the fold's range at the cell the lane owns.
    owned = Sigma({out_ax.name: clamp_to(cells[0], out_ext) if overhang else cells[0]})
    walked = None if rloop.range is None else tuple(owned.apply(bound) for bound in rloop.range)
    strided = _interleaved(rloop.replace(range=walked), start, stride, side_by_side(body))
    merge = combine_tail(op, reg=reg, coop=k_ways, lane=k_co, inner=(n_lane.name, lanes_n), columns=columns)
    if k_co is not None:
        stores = [Cond(cond=BinaryExpression("==", Var(k_co.name), Literal(0, "int")), body=tuple(stores))]

    lanes_axes = ((k_co,) if k_co is not None else ()) + (n_lane,)
    if uniform:
        condition = uniform[0]
        for part in uniform[1:]:
            condition = BinaryExpression("&&", condition, part)
        # Output-axis predicates can differ between lanes. Only their independent conjuncts
        # guard the collective; every thread reaches its barriers together. Seeds stay visible
        # to the projection even when the whole block skips the reduction.
        accums = {stmt.name: stmt for stmt in strided.body if isinstance(stmt, Accum)}
        seeds = [Init(name=stmt.name, identity=stmt.op.identity, dtype=stmt.dtype or F32) for stmt in accums.values()]
        strided = strided.replace(seed=False)
        return seeds, [*side_by_side(sweep), Cond(cond=condition, body=(strided, *merge))], stores, lanes_axes, out_ax
    return [], [*side_by_side(sweep), strided, *merge], stores, lanes_axes, out_ax


@dataclass(frozen=True)
class _Columns:
    """A fold's combine widened over ``coop-t`` columns: column ``j``'s state components carry the
    suffix ``__v<j>`` (column 0 verbatim), so one combine reduces every column's state at once."""

    combine: object


def _column_states(op: Fold, columns: int):
    """``op`` itself for one column, else the stand-in :func:`emit_combine` reads for ``columns``."""
    if columns == 1:
        return op
    from emmy.compiler.ir.pure import Lambda  # noqa: PLC0415

    base = op.combine
    n = len(base.results)
    lams = [base.rename(lambda name, j=j: f"{name}__v{j}" if j else name) for j in range(columns)]
    return _Columns(
        combine=Lambda(
            params=tuple(p for lam in lams for p in lam.params[:n]) + tuple(p for lam in lams for p in lam.params[n:]),
            body=Body(tuple(stmt for lam in lams for stmt in lam.body)),
            results=tuple(r for lam in lams for r in lam.results),
        )
    )


def _coalescing_axis(rloop, grid: tuple, inputs) -> Axis:
    """The output axis a ``coop-t`` band lays its 32 lanes on: the non-unit grid axis that the
    most global loads of the reduce loop step along contiguously (one element per lane), so the
    lanes read one run. A tile's declared free order need not put that axis last: a q/k twin whose
    free axes are ``(head_dim, head)`` stores ``head_dim`` contiguously, and laying the lanes on
    the 16 heads idled half of them and strided every weight read by 128 elements. Ties, and a
    loop no address walk can read, keep the last non-unit axis."""
    from emmy.compiler.ir.address import gmem_axis_step  # noqa: PLC0415 — the operand loaders' address read

    candidates = [a for a in grid if not (a.extent.is_static and a.extent.as_static() == 1)]
    loads = [stmt for stmt in rloop.body.iter() if isinstance(stmt, Load)]

    def contiguous(axis: Axis) -> int:
        return sum(1 for load in loads if (step := gmem_axis_step(load, axis.name, inputs)) is not None and step[0] == 1)

    return max(reversed(candidates), key=contiguous)


def _lane_unroll(axis: Axis, stride: int) -> bool:
    """Whether a loop that strides a static ``axis`` by ``stride`` lanes unrolls: each lane runs only
    ``ceil(extent / stride)`` trips, so a short one unrolls and its loads are all in flight at once."""
    return axis.extent.is_static and unroll_ok_n(-(-axis.extent.as_static() // stride), 16)


def _shared_names(rloop, grid, *coordinates: str) -> frozenset[str]:
    """The names every copy of a reduce body shares, which a per-copy rename leaves alone: the reduce, grid and
    lane coordinates, the extent's runtime sizes, and every name the body reads without defining. That last set
    holds a symbolic size reaching the body through a buffer's strides, and a value defined ahead of the loop (a
    hoisted load, a provider chain a cut left before the reduce): an ``Assign`` names such a value in ``deps()``,
    an index in ``expressions()``, so both are read."""
    stmts = tuple(rloop.body.iter())
    defined = {name for s in stmts for name in s.defines()}
    read = {v for s in stmts for e in s.expressions() for v in e.free_vars()} | {name for s in stmts for name in s.deps()}
    axis = rloop.axis
    return frozenset({axis.name, *(a.name for a in grid), *axis.extent_expression().free_vars(), *coordinates} | (read - defined))


def _register_copies(op: Fold, rloop, count: int, unit: int, stride: int, protected: frozenset[str]) -> list[Statement]:
    """``count`` copies of the reduce body, copy ``r`` reading ``r * unit`` positions on (:func:`_replicate`), for a
    loop that steps ``stride`` positions a trip. The copies are masked at the walk's end unless the walk is the whole
    of a static axis the stride divides; a twisted fold's masked tail clamps its pivot term to the pivot fold's
    identity (:func:`_mask_streamed`) where its monoid absorbs that score, which a maximum pivot's does (softmax).
    Welford's counts every element it reads, so its tail is masked as a plain fold's: each state's own
    accumulation folds its identity."""
    view = op.as_reduction()
    absorbed = view.twisted and op.twist.recipe.pivot == "maximum"
    stream_identity = (str(view.terms[0]), ElementwiseImpl("maximum").identity) if absorbed else None
    axis = rloop.axis
    whole = rloop.range is None and axis.extent.is_static and axis.extent.as_static() % stride == 0
    end = None if count == 1 or whole else rloop.walk()[1]
    return side_by_side([_replicate(rloop.body, r, unit, axis, end, protected, stream_identity) for r in range(count)])


def _interleaved(loop: Loop, lane, stride: int, body) -> Loop:
    """Every ``stride``-th position of the walk of ``loop``, from ``lane`` positions past its start: one lane's share
    of an interleaved split, over the range the loop walks."""
    first, end, _ = loop.walk()
    start = lane if first == Literal(0, "int") else BinaryExpression("+", first, lane)
    unroll = loop.range is None and _lane_unroll(loop.axis, stride)
    return Loop.strided(axis=loop.axis, start=start, step=Literal(stride, "int"), body=Body(tuple(body)), end=end, unroll=unroll)


def _strided_fold(op: Fold, rloop, plan, ctx: Ctx, lane: Axis | None) -> list[Statement]:
    """The partitioned reduce loop for ONE fold — ``reg`` ILP chains striding ``coop·reg`` from the
    lane's start, then the REG-tree merge and (when threads cooperate) the cross-thread combine.
    ``rloop`` is the fold's already-emitted serial reduce ``Loop``; the caller owns any prologue
    ``lower`` hoisted ahead of it and any smem row-staging rewrite."""
    # ``coop/v<n>`` gives each lane ``run`` adjacent elements per step, so its reads are one
    # contiguous run a single vector load covers; ``reg`` chains instead interleave by ``coop``.
    coop, run = plan.coop, plan.coop_columns
    assert run == 1 or plan.reg == 1, "a coop band splits its lane over a contiguous run or over ILP chains, not both"
    reg = max(plan.reg, run)
    stride = coop * reg
    start = Literal(0, "int") if lane is None else Var(lane.name)
    if run > 1 and lane is not None:
        start = BinaryExpression("*", start, Literal(run, "int"))

    protected = _shared_names(rloop, ctx.grid, *((lane.name,) if lane is not None else ()))
    # A run starts at a multiple of ``run`` and the loop guard keeps that start in bounds, so the whole run is in
    # bounds whenever ``run`` divides the extent; interleaved chains need ``stride`` to divide it.
    copies = _register_copies(op, rloop, reg, 1 if run > 1 else coop, run if run > 1 else stride, protected)
    return [_interleaved(rloop, start, stride, copies), *combine_tail(op, reg=reg, coop=coop, lane=lane)]


def _lane_close(tail: list[Statement], lane: Axis | None, coop: int, ctx: Ctx, out_val: str) -> list[Statement]:
    """The post-reduce projection close. A full-row output (softmax / RMSNorm) distributes its FREE
    sweep across the coop lanes; a scalar output is written once, guarded to lane 0. With no
    cooperation (coop == 1) the single thread runs the projection as-is. A raw REDUCE loop in the
    tail (a restored sibling fold the classifier could not consume) is NOT a sweep: lane striding
    it would leave each lane an uncombined partial, so it runs SERIALLY per lane — every lane
    computes the identical full fold, and the tail's unguarded stores stay deterministic because
    every lane writes the same value."""
    if lane is None:
        body_tail = with_store(tail, ctx.output, ctx.grid, out_val)
    elif any(isinstance(s, Loop) and not s.is_reduce for s in tail):
        # A sweep whose rounds run in order is no lane's to take: every lane runs every round, and the sweeps of a
        # round are distributed the same way.
        def lanes(stmt: Statement) -> Statement:
            return _interleaved(stmt, Var(lane.name), coop, stmt.body) if isinstance(stmt, Loop) and not stmt.is_reduce else stmt

        body_tail = over_rounds(tail, lanes)
    elif any(isinstance(s, Loop) for s in tail):
        body_tail = list(tail)  # reduce-bearing scalar tail: identical per lane, stores deterministic
    else:
        stored = with_store(tail, ctx.output, ctx.grid, out_val)
        body_tail = [Cond(cond=BinaryExpression("==", Var(lane.name), Literal(0, "int")), body=tuple(stored))]
    return body_tail


def _tile_reduce_axis(
    op: Fold, parts: tuple, ctx: Ctx, tail: tuple, out_val: str, output_specs=()
) -> tuple[list[Statement], list[Statement], list[Statement], Axis | None]:
    """Tile the REDUCE axis of every fold of ``parts`` — ``op`` itself, the members of its chain, or both, each with
    its cooperating :class:`Reduce` — and return what :func:`grid_tile` seals: ``(state, fold, close, lane)``.

    The folds' reduce loops come from ``op``'s own lowering, in dependency order, with what sits between them (a
    hoisted operand, a provider chain, the cone a later member closes over) per cell on every lane. Each loop of a
    part becomes its strided fold and merge (:func:`_strided_fold`), or the prefix scan of an observed fold; the
    combine broadcasts in place, so what follows reads the merged state on every lane. All cooperating parts share
    ONE lane axis, since the schedule's one inventory made their ``coop`` agree; a part with register copies alone
    folds its whole axis on every lane. ``lane`` is ``None`` when no part cooperates: one thread per cell.

    Shared-row staging (the fused norm→linear prologue): an input row ``op`` folds cooperatively AND re-reads per
    output column of a contraction tail rides a ``smem`` :class:`Stage` naming the row, decided by the schedule
    and applied here: the row is filled into shared memory once and both readers read the slab."""
    plans = {id(member): plan for member, plan in parts}
    coop = max(plan.coop for _, plan in parts)
    assert len({plan.coop for _, plan in parts if plan.coop > 1}) <= 1, "cooperating chain members must share one coop width"
    head = next(member for member, plan in parts if plan.coop == coop)
    lane = Axis(name=f"{head.axis}_co", extent=coop) if coop > 1 else None
    stage = ctx.sched.get("STAGE", op)
    state: list[Statement] = []
    fold: list[Statement] = []
    tail = list(tail)
    for stmt in op.lower(stores=output_specs, axes=ctx.sched.tile.axes):
        member = None
        if isinstance(stmt, Loop) and stmt.is_reduce:
            carried = {accum.name for accum in stmt.body if isinstance(accum, Accum)}
            member = next((candidate for candidate, _ in parts if set(candidate.combine.results) <= carried), None)
        if member is None:
            fold.append(stmt)
            continue
        plan = plans[id(member)]
        if member is op and lane is not None and stage is not None and stage.smem:
            (staged,) = stage.smem
            grid_vars = tuple(Var(a.name) for a in ctx.grid)
            slab = f"{staged}_smem"
            state = sync_row_fill(
                slab=slab,
                src=staged,
                extent=stmt.axis.extent.as_static(),
                grid_vars=grid_vars,
                linear_tid=Var(lane.name),
                n_threads=coop,
                dtype=ctx.inputs[staged].dtype,
            )
            stmt = stmt.replace(body=Body(tuple(_restage_loads(list(stmt.body), staged, slab, len(grid_vars), grid_vars))))
            tail = _restage_loads(tail, staged, slab, len(grid_vars), grid_vars)
        own = lane if plan.coop > 1 else None
        if member.observe is not None:
            fold.extend(_scan_fold(member, stmt, plan, own, ctx.inputs or {}))
        else:
            fold.extend(_strided_fold(member, stmt, plan, ctx, own))
    close = _lane_close(tail, lane, coop, ctx, out_val) if tail or not output_specs else []
    return state, fold, close, lane


def _scan_fold(op: Fold, rloop: Loop, plan: Reduce, lane: Axis, inputs: dict) -> list[Statement]:
    """Scan consecutive lane groups, retaining each prefix for the observer and broadcasting
    the group's final state before the next group. Padded lanes contribute the monoid identity;
    every lane participates in the shuffles, while only valid prefixes reach the boundary. Each
    state is held at the dtype its fold holds (``stamp_types``): an integer running sum is exact."""
    axis, width = rloop.axis, plan.coop
    state = op.combine.results
    held = {s.name: s.dtype for s in stamp_types(rloop.body, {name: t.dtype for name, t in inputs.items()}).iter() if isinstance(s, Accum)}
    previous = tuple(f"{name}__previous" for name in state)
    chunk = Axis(name=f"{axis.name}_chunk", extent=axis.extent)
    coordinate = BinaryExpression("+", Var(chunk.name), Var(lane.name))
    # The groups cover the range the fold walks; a lane past its end is padding.
    first, end, _ = rloop.walk()
    valid = BinaryExpression("<", coordinate, end)
    padded = rloop.range is not None or not (axis.extent.is_static and axis.extent.as_static() % width == 0)
    read = Sigma({axis.name: BinaryExpression("%", coordinate, axis.extent_expression()) if padded else coordinate})
    last = max(i for i, stmt in enumerate(rloop.body) if isinstance(stmt, Accum) and stmt.name in state)
    body: list[Statement] = [Assign(other, Var(name), dtype=held[name]) for name, other in zip(state, previous, strict=True)]
    for stmt in rloop.body[: last + 1]:
        stmt = stmt.rewrite(lambda name: name, sigma=read)
        if isinstance(stmt, Accum) and stmt.name in state:
            empty = f"{stmt.name}__empty"
            body.append(Init(name=empty, identity=stmt.op.identity, dtype=held[stmt.name]))
            if padded:
                masked = f"{stmt.name}__scan_mask"
                body.extend(_named(stmt, f"{stmt.name}__v"))
                kept = SelectBranch(_named_value(stmt, f"{stmt.name}__v"), valid)
                body.append(Select(name=masked, branches=(kept, SelectBranch(empty, Literal(1, "int")))))
                stmt = stmt.replace(value=masked)
            stmt = stmt.replace(base=empty, axes=(chunk.name,), dtype=held[stmt.name])
        body.append(stmt)
    body.append(
        WarpShuffle(state=state, state_b=op.combine.params[len(state) :], combine_states=tuple(op.combine.body), length=width, prefix=True)
    )
    body.extend(op.merge(previous))
    observed = [stmt.rewrite(lambda name: name, sigma=Sigma({axis.name: coordinate})) for stmt in rloop.body[last + 1 :]]
    body.extend([Cond(cond=valid, body=tuple(observed))] if padded else observed)
    body.append(WarpBroadcast(state=state, length=width))
    return [
        *(Init(name=name, identity=seed, dtype=held[name]) for name, seed in zip(state, op.init, strict=True)),
        Loop.strided(
            axis=chunk,
            start=first,
            step=Literal(width, "int"),
            body=Body(tuple(body)),
            unroll=rloop.range is None and _lane_unroll(axis, width),
            end=end,
            seed=False,
        ),
    ]
