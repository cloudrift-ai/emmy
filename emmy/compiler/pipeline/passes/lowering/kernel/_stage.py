"""Operand-staging assembly for the kernel emitters (``_factor.factorize``).

The single home for every operand-staging *transport*: the warp tier's cooperative gmem→smem
2-D slab fills (synchronous copy / ``cp.async`` / TMA, off a :class:`~emmy.compiler.ir.schedule.Stage`) and
the reduce tier's synchronous 1-D shared-row fill (:func:`sync_row_fill`, the fused norm→linear
prologue) both live here, indexed off the same linear-tid / thread-count seam. Assembles the
surviving kernel-IR transport leaf nodes (``Smem`` / ``CpAsyncCopy`` / ``CpAsyncCommit`` /
``CpAsyncWait`` / ``Sync`` — and the TMA quartet ``TmaDescriptor`` / ``TmaLoad`` /
``Mbarrier*``).

The fill is written against a small :class:`CtaTile` thread-striping seam (a linear intra-CTA
thread id + the thread count), NOT a materializer's internal warp/register geometry — so one fill
helper drives any tier that stages; the per-operand gmem tile-base rides the :class:`Operand`. The
A/B operands themselves ride as an ``(a, b)`` :class:`Operand` pair, so a transport loops over the
pair instead of spelling A then B. The staged K-loop itself is ONE liveness-scheduled
skeleton, :func:`pipelined_kloop` — per operand-group a ``(transport, depth)`` pair, the fill /
wait / barrier placement DERIVED from which tagged body segments read each group's slabs (the
whole-body single-group entry is :func:`staged_kloop`) — driven by a :class:`Transport` strategy
(:class:`SyncTransport` / :class:`CpAsyncTransport` / :class:`TmaTransport`) — the three
producers put behind one ``fill``/``commit``/``wait`` seam. The
slab feeds the same staged fragment load / scalar ``Load`` drain regardless of which producer
(synchronous copy / cp.async / TMA) filled it. A modern slab feeding an mma drain is **swizzled** (per operand): TMA
permutes the 16 B chunks in hardware during the box copy (:func:`pick_swizzle_atom`), every other producer applies the
identical XOR in software on its destination index (:func:`software_swizzle`), and each staged ``LdmatrixLoad`` reads
back through the matching address XOR — which is what keeps the ldmatrix drain free of smem bank
conflicts (the unswizzled cp path was 4-way conflicted on 64 B rows / 8-way on 128 B ones — the
sm_89 gap to cuBLAS). The two derivations differ in ONE place, and only for a slab whose row is
wider than the swizzle atom: the XOR must read the slab's ROW index, so a software fill shifts by
the slab's own stride while a TMA slab keeps the atom's (its descriptor already splits the box down
to the atom). Shifting by the atom on a two-atom row collapses consecutive rows onto a quarter of
the chunk positions.
The sync compute-fill applies the same XOR on its slab ``Write`` stores (one
vector store per 16 B run) and on a fragment producer's ``RegStore``\\ s, and its per-cell
producer-cone replication is planned by
:meth:`SyncTransport._run_plans` — a stride-1 k-indexed gmem
``Load`` merges into one vector ``Load`` per run. Scalar-``Load``-drained slabs stay plain
row-major (NONE-swizzle, linear writes and reads).
``_atom._staged`` — the one atom-agnostic driver — builds the transport, asks the atom strategy
for the drain leaf, and calls :func:`staged_kloop`.

Leading ``_`` so the pass loader (globs ``*.py``, skips ``_``-prefixed) skips it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F32, I32, U64, DataType
from emmy.compiler.ir.address import copies_aligned, copy_width
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import (
    BinaryExpression,
    Builtin,
    Expression,
    FlatIndex,
    FunctionCallExpression,
    Literal,
    SimplifyCtx,
    TernaryExpression,
    Var,
    affine_form,
)
from emmy.compiler.ir.kernel.ir import (
    VOLTA_B_CONGRUOUS,
    VOLTA_CROSSWISE,
    CpAsyncCommit,
    CpAsyncCopy,
    CpAsyncWait,
    MbarrierArrive,
    MbarrierArriveExpectTx,
    MbarrierInit,
    MbarrierWait,
    SetMaxNReg,
    Smem,
    Sync,
    TmaDescriptor,
    TmaLoad,
    swizzle_base,
)
from emmy.compiler.ir.stmt import Body, Cond, Let, Load, Loop, Statement, Write, exposed_defines


def _mul(a: Expression, b: Expression) -> Expression:
    return BinaryExpression("*", a, b)


def _add(a: Expression, b: Expression) -> Expression:
    return BinaryExpression("+", a, b)


def _lit(n: int) -> Expression:
    return Literal(int(n), "int")


@dataclass(frozen=True)
class CtaTile:
    """The tile-agnostic thread-striping seam a cooperative fill indexes off — a linear intra-CTA
    thread id + the CTA thread count. Built from a materializer's decoded grid vars (the warp tier's
    ``(m_w·WN + n_w)·32 + lane`` linear id), so the tier's geometry never leaks into the fill. The
    per-operand gmem tile-base rides the :class:`Operand` instead."""

    linear_tid: Expression  # intra-CTA linear thread id (0 .. n_threads-1)
    n_threads: int


def cp_async_fill(
    *,
    slab: str,
    shape: tuple[int, int],
    src: str,
    gmem_index,
    cta: CtaTile,
    elem_bytes: int,
    name: str,
    row_offset: Expression | None = None,
    swizzle: str = "NONE",
    valid=None,
) -> list[Statement]:
    """Cooperatively ``cp.async``-copy a ``rows × cols`` (= ``shape``) row-major smem
    ``slab`` from gmem ``src``. ``gmem_index(row_expression, col_expression)`` returns the gmem
    index tuple for slab cell ``(row, col)``. The CTA's ``n_threads`` lanes stripe
    ``rows·cols / V``-element chunks (``V`` = :func:`copy_width`); each
    lane runs ``for e = tid; e < n_chunks; e += n_threads``. Emits the fill loop only
    — the caller appends one ``CpAsyncCommit`` + ``CpAsyncWait`` + ``Sync`` after the
    A and B fills together. The loop bound (not a predicate) masks the tail, so every
    lane still reaches the shared barrier (the barrier-under-mask invariant).

    ``row_offset`` (the gmem→smem ring): when staging through a depth>1 slab, it picks
    the ring SLOT — the write row becomes ``row_offset + row`` (each slot is a contiguous
    ``rows``-row block), so the fill targets one slot while the drain reads another.

    ``swizzle`` (the cp.async SOFTWARE slab swizzle): XOR the flattened destination element
    index (``CpAsyncCopy.swizzle`` → ``emmy_swizzle_<mode>``), permuting 16-byte chunks within
    each swizzle row exactly as the TMA hardware would — the staged ``LdmatrixLoad`` drain
    reads back through the same XOR, so fill and drain agree by construction and the un-XORed
    NONE-swizzle kernel is bit-identical. This is the sm_89 bank-conflict fix: the plain
    row-major slab leaves the drain 4-way (64 B rows) / 8-way (128 B rows) conflicted."""
    slab_rows, slab_cols = shape
    v = copy_width(slab_cols, elem_bytes)
    n_chunks = (slab_rows * slab_cols) // v
    stripe = cta.n_threads * v  # the elements one trip of the whole CTA copies
    if n_chunks % cta.n_threads == 0 and stripe % slab_cols == 0:
        # Every lane carries the same number of chunks and a CTA-wide trip covers whole rows: the
        # trips unroll, each copy addressing its stripe's base row plus the lane's own coordinate,
        # which the render keeps apart so the destination's swizzle is applied to the lane once
        # and the stripe base stays an immediate (the same split the ldmatrix drain takes).
        lane = _mul(cta.linear_tid, _lit(v))
        lane_row, lane_col = BinaryExpression("/", lane, _lit(slab_cols)), BinaryExpression("%", lane, _lit(slab_cols))
        stripe_rows = stripe // slab_cols
        out: list[Statement] = []
        for trip in range(n_chunks // cta.n_threads):
            trip_row = _lit(trip * stripe_rows)
            out.append(
                CpAsyncCopy(
                    smem=slab,
                    smem_index=(_add(row_offset, trip_row) if row_offset is not None else trip_row, _lit(0)),
                    lane_index=(lane_row, lane_col),
                    lane_rows=stripe_rows,
                    src=src,
                    src_index=tuple(gmem_index(_add(lane_row, trip_row), lane_col)),
                    nbytes=v * elem_bytes,
                    swizzle=swizzle,
                    valid=None if valid is None else valid(_add(lane_row, trip_row), lane_col),
                )
            )
        return out
    fe = Axis(name=f"_f{name}", extent=n_chunks)
    base = _mul(Var(fe.name), _lit(v))  # flat element offset of this chunk
    row = BinaryExpression("/", base, _lit(slab_cols))
    col = BinaryExpression("%", base, _lit(slab_cols))
    smem_row = _add(row_offset, row) if row_offset is not None else row
    copy = CpAsyncCopy(
        smem=slab,
        smem_index=(smem_row, col),
        src=src,
        src_index=tuple(gmem_index(row, col)),
        nbytes=v * elem_bytes,
        swizzle=swizzle,
        valid=None if valid is None else valid(row, col),
    )
    loop = Loop.strided(axis=fe, start=cta.linear_tid, step=_lit(cta.n_threads), body=Body((copy,)), unroll=False)
    return [loop]


def sync_copy_fill(
    *,
    slab: str,
    shape: tuple[int, int],
    src: str,
    gmem_index,
    cta: CtaTile,
    elem_bytes: int,
    name: str,
    row_offset: Expression | None = None,
    swizzle: str = "NONE",
) -> list[Statement]:
    """The BLOCKING gmem→smem copy of the same ``rows × cols`` slab :func:`cp_async_fill` copies —
    each lane vector-LOADS its ``V``-element chunk into registers and vector-STORES it into the
    slab, instead of handing the address pair to the copy engine. Same striping, chunk width, ring
    ``row_offset`` and software ``swizzle``, so the slab a drain reads is identical either way; the
    caller closes it with the plain CTA barrier (there is no commit group to wait on). This is the
    only transport a target without ``cp.async`` (sm_70) can copy a materialized operand with."""
    rows, cols = shape
    v = copy_width(cols, elem_bytes)
    fe = Axis(name=f"_f{name}", extent=(rows * cols) // v)
    base = _mul(Var(fe.name), _lit(v))
    row = BinaryExpression("/", base, _lit(cols))
    col = BinaryExpression("%", base, _lit(cols))
    smem_row = _add(row_offset, row) if row_offset is not None else row
    names = tuple(f"_{name}_copy{i}" for i in range(v))
    body = Body(
        (
            Load(names=names, input=src, index=tuple(gmem_index(row, col))),
            Write(output=slab, index=(smem_row, col), values=names, swizzle=swizzle),
        )
    )
    return [Loop.strided(axis=fe, start=cta.linear_tid, step=_lit(cta.n_threads), body=body, unroll=False)]


def _sync_copy_runs(shape: tuple[int, int], cta: CtaTile, elem_bytes: int) -> tuple[int, int] | None:
    """``(V, trips)`` for the SPLIT blocking copy — the chunk width and the number of ``V``-element
    chunks each lane carries. ``None`` when the striped chunks do not divide evenly over the CTA:
    the split unrolls the lane's trips so the staged values stay in registers, and a ragged tail has
    no unrolled shape (such a slab keeps the one-phase :func:`sync_copy_fill`)."""
    rows, cols = shape
    v = copy_width(cols, elem_bytes)
    chunks = (rows * cols) // v
    return (v, chunks // cta.n_threads) if chunks % cta.n_threads == 0 else None


def _sync_copy_coords(trip: int, v: int, cols: int, cta: CtaTile) -> tuple[Expression, Expression]:
    """The ``(row, col)`` slab coordinates of lane-local ``trip`` — the unrolled form of the
    one-phase fill's ``for e = tid; e < chunks; e += n_threads`` stride."""
    base = _mul(_add(cta.linear_tid, _lit(trip * cta.n_threads)), _lit(v))
    return BinaryExpression("/", base, _lit(cols)), BinaryExpression("%", base, _lit(cols))


def _staged_regs(name: str, trip: int, v: int) -> tuple[str, ...]:
    """The register names one lane's ``trip`` stages between issue and deposit."""
    return tuple(f"_{name}_stage{trip}_{i}" for i in range(v))


def _volta_store_plan(*, slab: str, shape: tuple[int, int], cta: CtaTile, elem_bytes: int, swizzle: str):
    """Return one reusable store base plus constant trip and ring strides when possible."""
    run = _sync_copy_runs(shape, cta, elem_bytes)
    if run is None:
        return None
    v, _ = run
    rows, cols = shape
    moved = cta.n_threads * v
    if v != 8 or moved % cols:
        return None
    row_step = moved // cols
    if swizzle == VOLTA_CROSSWISE and cols >= 32 and row_step % 32 == 0:
        return f"{slab}_store", row_step * 4, rows * 4
    if swizzle == VOLTA_B_CONGRUOUS and rows >= 32 and row_step % 4 == 0:
        return f"{slab}_store", row_step * cols, rows * cols
    return None


def _volta_store_decl(*, op, ring: int, cta: CtaTile, elem_bytes: int) -> Let | None:
    """Precompute trip zero's physical shared address for a paired Volta copy."""
    eb = op.elem_bytes or elem_bytes
    plan = _volta_store_plan(slab=op.slab, shape=op.shape, cta=cta, elem_bytes=eb, swizzle=op.swizzle)
    if plan is None:
        return None
    name, _, _ = plan
    row, col = _sync_copy_coords(0, 8, op.shape[1], cta)
    if op.swizzle == VOLTA_CROSSWISE:
        value = FunctionCallExpression("emmy_volta_crosswise", (row, col, _lit(ring * op.shape[0])))
    else:
        value = FunctionCallExpression("emmy_volta_b_congruous", (row, col, _lit(op.shape[1])))
    return Let(name=name, value=value, dtype=I32)


def _volta_gmem_bases(
    *, op, cta: CtaTile, elem_bytes: int
) -> tuple[list[tuple[Expression, Expression]], list[tuple[Expression, ...]]] | None:
    """Return per-lane copy coordinates and bases when every trip advances equally and affinely in K."""
    eb = op.elem_bytes or elem_bytes
    if _volta_store_plan(slab=op.slab, shape=op.shape, cta=cta, elem_bytes=eb, swizzle=op.swizzle) is None:
        return None
    v, trips = _sync_copy_runs(op.shape, cta, eb)
    coords = [_sync_copy_coords(trip, v, op.shape[1], cta) for trip in range(trips)]
    probe = Var("__gk")
    strides: list[tuple[int, ...]] = []
    for coord in coords:
        forms = [affine_form(expression, {probe.name}) for expression in op.index(probe)(*coord)]
        if any(form is None for form in forms):
            return None
        strides.append(tuple(form[1].get(probe.name, 0) for form in forms))
    if any(stride != strides[0] for stride in strides[1:]):
        return None
    bases = [tuple(op.index(_lit(0))(*coord)) for coord in coords]
    return coords, bases


def _volta_gmem_decls(*, op, cta: CtaTile, elem_bytes: int) -> list[Let]:
    """Precompute each lane's invariant global-copy bases and its K stride."""
    planned = _volta_gmem_bases(op=op, cta=cta, elem_bytes=elem_bytes)
    if planned is None:
        return []
    coords, bases = planned
    step = tuple(op.index(_lit(1))(*coords[0]))
    return [
        Let(name=f"_{op.tag}_gmem_stride", value=FlatIndex(op.buf, step) - FlatIndex(op.buf, bases[0])),
        *(Let(name=f"_{op.tag}_gmem{trip}", value=FlatIndex(op.buf, base)) for trip, base in enumerate(bases)),
    ]


def sync_copy_issue(
    *,
    shape: tuple[int, int],
    src: str,
    gmem_index,
    cta: CtaTile,
    elem_bytes: int,
    name: str,
    k0: Expression | None = None,
    carried: bool = False,
) -> list[Statement] | None:
    """The gmem→REGISTER half of :func:`sync_copy_fill`: every lane vector-LOADS each of its
    ``V``-element chunks and STOPS, leaving the values in registers for :func:`sync_copy_deposit`.

    Splitting the copy is what puts a chunk IN FLIGHT on a target without ``cp.async``. The resident
    chunk's drain runs between the two halves and covers the load latency, so ``depth`` counts
    chunks in flight here exactly as it counts commit groups on the cp.async ring and mbarrier slots
    on TMA's — one meaning of the knob across all three transports, differing only in WHERE the
    in-flight bytes sit (registers / the copy engine / the descriptor's box). ``None`` when the
    lane's chunks do not divide evenly (:func:`_sync_copy_runs`). ``carried`` re-assigns the
    registers an earlier issue declared (the chunk loop's back-edge issue, :func:`pipelined_kloop`)."""
    run = _sync_copy_runs(shape, cta, elem_bytes)
    if run is None:
        return None
    v, trips = run
    cols = shape[1]
    out: list[Statement] = []
    for trip in range(trips):
        row, col = _sync_copy_coords(trip, v, cols, cta)
        if k0 is not None:
            flat = _add(Var(f"_{name}_gmem{trip}"), _mul(k0, Var(f"_{name}_gmem_stride")))
            index = (flat,)
        else:
            index = tuple(gmem_index(row, col))
        out.append(Load(names=_staged_regs(name, trip, v), input=src, index=index, carried="load" if carried else ""))
    return out


def sync_copy_deposit(
    *,
    slab: str,
    shape: tuple[int, int],
    cta: CtaTile,
    elem_bytes: int,
    name: str,
    row_offset: Expression | None = None,
    swizzle: str = "NONE",
    ring: int = 1,
    slot: Expression | None = None,
) -> list[Statement] | None:
    """The REGISTER→smem half — one vector store per staged chunk, into ring row ``row_offset``.
    Pairs with :func:`sync_copy_issue` off the same striping, so the slab it leaves is identical to
    the one-phase fill's."""
    run = _sync_copy_runs(shape, cta, elem_bytes)
    if run is None:
        return None
    v, trips = run
    cols = shape[1]
    volta = _volta_store_plan(slab=slab, shape=shape, cta=cta, elem_bytes=elem_bytes, swizzle=swizzle)
    out: list[Statement] = []
    for trip in range(trips):
        if volta is not None:
            name_base, trip_stride, slot_stride = volta
            physical = _add(Var(name_base), _lit(trip * trip_stride))
            physical = _add(physical, _mul(slot if slot is not None else _lit(0), _lit(slot_stride)))
            values = _staged_regs(name, trip, v)
            if swizzle == VOLTA_CROSSWISE:
                out.append(Write(output=slab, index=(physical,), values=values[:4]))
                out.append(Write(output=slab, index=(_add(physical, _lit(ring * shape[0] * 4)),), values=values[4:]))
            else:
                out.append(Write(output=slab, index=(physical,), values=values))
            continue
        row, col = _sync_copy_coords(trip, v, cols, cta)
        smem_row = _add(row_offset, row) if row_offset is not None else row
        out.append(Write(output=slab, index=(smem_row, col), values=_staged_regs(name, trip, v), swizzle=swizzle))
    return out


def cp_async_commit() -> list[Statement]:
    """Close the current cp.async batch into a commit-group (the depth-``D`` ring commits one
    group per filled slot, so ``CpAsyncWait(group=D-1)`` can drain exactly the slot it needs)."""
    return [CpAsyncCommit()]


def cp_async_wait(group: int) -> list[Statement]:
    """Wait until at most ``group`` cp.async commit-groups remain in flight, then a CTA barrier
    so every lane sees the drained slot (the depth-``D`` ring's per-chunk handshake — the commit
    happened in the prefetch fill above)."""
    return [CpAsyncWait(group=group), Sync()]


def slab_smem(name: str, rows: int, cols: int, dtype: DataType, *, align: int = 0) -> Smem:
    """A row-major ``rows × cols`` operand slab; ``ldm`` (the staged-load row stride)
    is ``cols``. ``align`` stamps an explicit byte alignment — TMA destination slabs
    need 128 B (``cp.async.bulk.tensor`` requires an aligned smem base)."""
    return Smem(name=name, extents=(rows, cols), dtype=dtype, align=align)


def sync_row_fill(
    *, slab: str, src: str, extent: int, grid_vars: tuple, linear_tid: Expression, n_threads: int, dtype: DataType
) -> list[Statement]:
    """The synchronous ``smem`` 1-D operand fill: cooperatively copy the CTA-shared row
    ``src[grid…, 0:extent]`` into a length-``extent`` smem ``slab``, then a CTA barrier so
    every lane sees the filled row before the reader drains it. The ``n_threads`` cooperating
    lanes stripe it (``for k = linear_tid; k < extent; k += n_threads``), the same
    linear-tid / thread-count seam :func:`cp_async_fill` indexes off — so every transport's
    fill lives here. This is the scalar reduce tier's shared-row prologue (the fused
    norm→linear input row), the single-buffer synchronous counterpart of the async 2-D slab
    fills above."""
    fe = Axis(name=f"_{slab}_f", extent=extent)
    val = f"_{slab}_v"
    load = Load(names=(val,), input=src, index=(*grid_vars, Var(fe.name)))
    write = Write(output=slab, index=(Var(fe.name),), values=(val,))
    loop = Loop.strided(axis=fe, start=linear_tid, step=_lit(n_threads), body=Body((load, write)), unroll=False)
    return [Smem(name=slab, extents=(extent,), dtype=dtype), loop, Sync()]


def stat_rows(
    stats: tuple[str, ...], slab_of, row_axis: Axis, dtype: DataType = F32, dtypes: dict[str, DataType] | None = None
) -> list[Statement]:
    """One length-``rows`` smem row per bridged statistic, each at its own dtype."""
    per = dtypes or {}
    return [Smem(name=slab_of(nm), extents=(row_axis.extent.as_static(),), dtype=per.get(nm, dtype)) for nm in stats]


def sync_stat_fill(
    *,
    stats: tuple[str, ...],
    slab_of,
    row_axis: Axis,
    row_body: list[Statement],
    cta: CtaTile,
    stat=None,
    dtype: DataType = F32,
    dtypes: dict[str, DataType] | None = None,
    declare: bool = True,
) -> list[Statement]:
    """The ``smem`` compute fill's per-row STATISTIC prologue — the fused norm→linear warp edge's
    cooperative prologue, run ONCE before the staged K-loop: the CTA stripes the tile's rows **one
    row per WARP** (``for r = warp; r < rows; r += n_warps``); the warp's 32 lanes stride the row's
    stat reduce ``Loop`` (coalesced — consecutive lanes read consecutive elements) and close the
    fold with the stat fold's shuffle butterfly (``stat`` — the stat fold; :func:`emit_combine` at warp width — the state
    broadcasts to every lane), each lane then runs the scalar epilogue redundantly and lane 0
    writes each bridged ``stats`` value into its length-``rows`` smem row (``slab_of(name)``); one
    CTA barrier publishes them to the A compute-fill. A ``row_body`` with no foldable reduce
    ``Loop`` (or a sub-warp CTA) falls back to the serial one-row-per-THREAD stripe.

    A row is declared at its OWN bridged value's dtype (``dtypes``, name → dtype; ``dtype`` for
    anything absent). The declaration is where a bridged value's dtype is stated — the cell's read
    picks it up — so a row declared f32 would put the cell's arithmetic in f32 whatever crossed it,
    and the bit operations have no f32 spelling.

    ``declare=False`` leaves the rows' declarations out — a per-chunk statistic refills rows the
    kernel declared once, ahead of its K loop (:func:`stat_rows`)."""
    decls: list[Statement] = stat_rows(stats, slab_of, row_axis, dtype, dtypes) if declare else []
    writes = tuple(Write(output=slab_of(nm), index=(Var(row_axis.name),), values=(nm,)) for nm in stats)
    rl_i = next((i for i, s in enumerate(row_body) if isinstance(s, Loop) and s.is_reduce), None)
    if rl_i is None or stat is None or cta.n_threads % 32 or cta.n_threads < 32:
        body = (*row_body, *writes)
        loop = Loop.strided(axis=row_axis, start=cta.linear_tid, step=_lit(cta.n_threads), body=Body(body), unroll=False)
        return [*decls, loop, Sync()]
    from emmy.compiler.pipeline.passes.lowering.kernel._factor import emit_combine  # noqa: PLC0415 — avoid an import cycle

    rl = row_body[rl_i]
    lane = BinaryExpression("%", cta.linear_tid, _lit(32))
    warp = BinaryExpression("/", cta.linear_tid, _lit(32))
    fold = Loop.strided(axis=rl.axis, start=lane, step=_lit(32), body=rl.body, unroll=False)
    combine = emit_combine(stat, t="_lane", n_threads=32)
    guarded = Cond(cond=BinaryExpression("==", lane, _lit(0)), body=writes)
    body = (*row_body[:rl_i], fold, *combine, *row_body[rl_i + 1 :], guarded)
    loop = Loop.strided(axis=row_axis, start=warp, step=_lit(cta.n_threads // 32), body=Body(body), unroll=False)
    return [*decls, loop, Sync()]


# --------------------------------------------------------------------------- #
# TMA (``cp.async.bulk.tensor``) descriptor — the host-built ``CUtensorMap`` the
# box copies index off (the copy + mbarrier handshake live in :class:`TmaTransport`
# below). Shares the slab + the staged fragment load drain with the cp.async path.
# --------------------------------------------------------------------------- #

# TMA destination smem must be aligned (``cp.async.bulk.tensor`` faults otherwise);
# 128 B satisfies the NONE-swizzle box copy. A swizzled slab aligns to the full swizzle
# atom (8 rows × width) — the coordinate-only ldmatrix XOR only reproduces the hardware
# deposit when the slab base zeroes the swizzle's source address bits.
TMA_SLAB_ALIGN = 128
_SWIZZLE_SLAB_ALIGN = {"NONE": TMA_SLAB_ALIGN, "B32": 256, "B64": 512, "B128": 1024}


def _swizzle_align(swizzle: str) -> int:
    """The slab base alignment the SWIZZLE asks for — the same swizzle-atom alignment the TMA table
    gives, keyed on the hardware mode behind a shift-overridden spelling. The software-written
    Volta layouts need only the 16-byte alignment of their paired loads. ``NONE`` asks for nothing
    (``0``), so an unswizzled slab packs where it did before this table reached the sync path.

    This is only half of a copied slab's requirement; :func:`_fill_align` adds the other half."""
    if swizzle == "NONE":
        return 0
    if swizzle in ("V70A", "V70B"):
        return 16
    return _SWIZZLE_SLAB_ALIGN[swizzle_base(swizzle)]


def _fill_align(cols: int, elem_bytes: int, swizzle: str) -> int:
    """The base alignment a VECTOR-FILLED slab needs: its swizzle atom, or its fill chunk, whichever
    is stricter. EVERY staged slab is vector-filled — the copies through ``cp.async`` / the blocking
    vector store, the compute fill through the ``v``-element runs :meth:`SyncTransport.fill` emits —
    so every one of them answers here.

    The chunk is the requirement that is easy to miss, because it does not follow the element
    width. :func:`copy_width` picks the widest legal chunk that divides the inner span — 16 B
    for any 16 B-divisible row, f16 as much as fp8 — and a vector store faults on a shared address
    that is not chunk-aligned. Aligning to the ELEMENT would leave an f16 slab 2 B-aligned and its
    16 B writes free to land at 8 mod 16, which is a real fault and not a theoretical one: it is
    what a packed weight's odd-sized companion slabs first shifted a neighbouring slab into
    (compute-sanitizer, ``Invalid __shared__ write of size 16 bytes ... Access to 0x2c58 is
    misaligned``).

    The row STRIDE keeps every later row aligned once the base is: the byte slab's ``BYTE_SLAB_PAD``
    is 16-divisible and the staging legality already requires 16-divisible inner spans."""
    return max(_swizzle_align(swizzle), copy_width(cols, elem_bytes) * elem_bytes)


# TMA hardware-swizzle atom widths in bytes, widest-first. The widest atom that divides a
# slab's inner-row byte span wins (best bank-conflict spread on the ldmatrix drain).
_SWIZZLE_BY_BYTES: tuple[tuple[int, str], ...] = ((128, "B128"), (64, "B64"), (32, "B32"))


def pick_swizzle_atom(inner_elems: int, elem_bytes: int) -> tuple[int, str]:
    """The swizzle atom for a slab whose inner (contiguous) row is ``inner_elems``
    elements of ``elem_bytes`` — the ONE mode derivation the TMA descriptor (hardware
    in-copy swizzle) and the cp.async fill (software destination XOR) both consume.
    Returns ``(atom_elems, mode)``: the widest atom in
    ``{128, 64, 32}`` B that fits and divides the span wins — a 256 B inner (128 fp16
    elems) picks ``B128`` (64 elems, descriptor box split ``[2, 64]``); a 64 B inner (32
    fp16 elems) picks ``B64`` (32 elems, no split). ``(inner_elems, "NONE")`` when no
    atom fits (the descriptor keeps the unswizzled box). Shared by the descriptor build,
    the box-coordinate split, and the drain's per-slab mode derivation so all three agree
    (a disagreement makes the descriptor's swizzle claim a width its box doesn't have —
    a TMA copy deadlock)."""
    inner_bytes = inner_elems * elem_bytes
    for wb, mode in _SWIZZLE_BY_BYTES:
        we = wb // elem_bytes
        if 1 <= we <= inner_elems and inner_elems % we == 0 and inner_bytes % wb == 0:
            return we, mode
    return inner_elems, "NONE"


def software_swizzle(inner_elems: int, elem_bytes: int) -> str:
    """The swizzle mode for a slab a SOFTWARE fill writes (``cp.async`` / the sync compute fill's
    ``Write`` / ``RegStore``) and an ``ldmatrix`` drain reads back.

    Same atom derivation as :func:`pick_swizzle_atom`, plus the shift the XOR must read the ROW
    index at: the default shift is ``log2(atom elems)``, which IS the row only while a slab row is
    exactly one atom. A wider row (a 128-elem fp16 head-dim row is two 128 B atoms) must shift by
    its own stride or consecutive rows collapse onto a quarter of the chunk positions — the
    measured 7.8-way ldmatrix conflict at ``D = 128`` that vanishes at ``D = 64``. A row that is
    one atom (or not a power of two, where no row bit is extractable) keeps the plain spelling, so
    every slab that already drained conflict-free emits byte-identically.

    Hardware (TMA) slabs are NOT this: the copy engine fixes their permutation, and their
    descriptor already splits its box down to the atom — they keep :func:`pick_swizzle_atom`."""
    atom, mode = pick_swizzle_atom(inner_elems, elem_bytes)
    if mode == "NONE" or inner_elems == atom or inner_elems & (inner_elems - 1):
        return mode
    return f"{mode}@{inner_elems.bit_length() - 1}"


def tma_descriptor(name: str, src: str, box: tuple[int, int], *, swizzle: str = "NONE", elem_bytes: int = 4) -> TmaDescriptor:
    """A host-encoded ``CUtensorMap`` for the operand ``src`` with a ``box`` tile
    (C-order). The source globalDim is resolved from the bound array at launch, so a
    symbolic (masked-M) extent rides the runtime shape and TMA zero-fills the box
    overhang. ``swizzle="NONE"``: the plain row-major slab feeds the staged
    ``LdmatrixLoad`` drain directly. A swizzled descriptor whose inner box span exceeds
    the swizzle atom SPLITS the inner dim down to the atom (TMA rejects a swizzle
    narrower than the inner box dim; the linear smem deposit is unchanged — ``[rows,
    cols/atom, atom]`` is the same contiguous layout), the matching box-coordinate split
    living in :meth:`TmaTransport.fill`."""
    if swizzle != "NONE":
        atom, _ = pick_swizzle_atom(box[-1], elem_bytes)
        if atom < box[-1]:
            box = (*box[:-1], box[-1] // atom, atom)
    return TmaDescriptor(name=name, src_buf=src, src_shape=(), box_extents=box, swizzle=swizzle)


# --------------------------------------------------------------------------- #
# The Transport strategy — the one interface the staged K-loop drives, and the
# three producers behind it (synchronous copy / cp.async / TMA). A :class:`Transport` owns the operand
# slab layout + the fill/commit/wait handshake; :func:`staged_kloop` owns the
# depth-parametrized control flow. The two are structurally different primitives
# (cp.async is fill → commit → wait-group; TMA is an arrive/expect-tx + box copy
# gated by an mbarrier phase) put behind ONE seam so ``depth`` becomes the sole
# buffering knob: ``depth == 1`` is the degenerate single-buffer loop, ``depth >= 2``
# a gmem→smem prefetch ring.
# --------------------------------------------------------------------------- #


def _slot_row(slot: Expression, rows_per_slot: int) -> Expression | None:
    """The row offset of ring ``slot`` — ``slot·rows_per_slot``, or ``None`` for a literal
    slot 0 (the single-buffer / ring-slot-0 case). ``None`` keeps the emitted index free of a
    dead ``+ 0·rows`` term, so single-buffer staging stays bit-identical to its gmem baseline."""
    if isinstance(slot, Literal) and slot.value == 0:
        return None
    return _mul(slot, _lit(rows_per_slot))


@dataclass(frozen=True)
class Operand:
    """One staged operand — A or B — the per-operand slab geometry all copy transports index off. The two
    ride as an ``(a, b)`` pair so :meth:`CpAsyncTransport.fill` / ``slab_decls`` loop over them instead
    of spelling A then B. ``shape`` is ``(rows, cols)`` of one ring slot (A ``(tile_m, bk)`` / B
    ``(bk, tile_n)``); each slab is ``ring·rows`` rows (slot ``s`` at row ``s·rows``), plain row-major /
    NONE-swizzle, feeding the same staged fragment load (mma) / scalar ``Load`` drain. ``index`` maps
    a K-chunk offset ``k0`` to the cp.async ``(row, col) → gmem-index`` closure; ``coords`` maps ``k0`` to
    the TMA box origin. Each transport reads only the one it needs."""

    tag: str  # "a" / "b" — the cp.async fill name + the smem-slab / descriptor suffix
    buf: str  # gmem source buffer
    shape: tuple[int, int]  # (rows, cols) of one ring slot
    index: Callable[[Expression], Callable]  # k0 -> ((row, col) -> gmem index)   (cp.async)
    coords: Callable[[Expression], tuple]  # k0 -> gmem box origin                (TMA)
    # Smem swizzle mode this operand's slab is written with ("NONE"/"B32"/"B64"/"B128") — derived
    # by the mma tier (`_MmaOps.slab_swizzles`). TMA transport: the hardware swizzles in-copy; the
    # cp.async transport applies the same XOR in SOFTWARE on each fill's destination index
    # (:func:`cp_async_fill` ``swizzle``). Either way the ldmatrix drain applies the matching XOR;
    # a scalar plain-`Load` drain and the sync write path stay NONE.
    swizzle: str = "NONE"
    # A transposed-B (``F.linear`` serving-layout) slab: stored N-MAJOR (``tile_n × bk``, the
    # operand's own gmem orientation, K stride-1 in both) instead of the canonical K-major
    # ``bk × tile_n``. The mma drain reads it with the plain (no ``.trans``) ldmatrix — the
    # ``b_trans=True`` staged path flash's K slab already drains through. Role
    # "b" only, on every staged transport (cp.async / TMA / the ``smem`` fill's async B fills).
    trans: bool = False
    # Extra smem columns padding each slab row (cp.async transport only — a TMA box deposit is
    # dense). The pad breaks the same-bank stride of a power-of-two row — the flash K/V slabs'
    # bank-conflict fix for padded slabs, whose drains are not plain ldmatrix rows; the mma matmul
    # tier uses the software ``swizzle`` above instead (zero smem growth). Mutually exclusive with
    # a non-NONE ``swizzle`` (the XOR's atom derivation assumes dense rows). The fill's logical
    # (row, col) writes stride the padded decl automatically (``render_index`` flattens against
    # it), and the drain's ``ldm`` carries the padded stride. Data cells only — a chunk never
    # straddles the pad.
    pad_cols: int = 0
    # The TMA descriptor box, when it differs from the 2-D slab ``shape`` — a BATCHED operand
    # (flash K/V: gmem ``(B, H, S, D)``) boxes as rank-N with leading extent-1 dims
    # (``(1, 1, bn, head_dim)``); the ``coords`` closure supplies the matching leading origin
    # coordinates (the load's own batch/head index expressions — GQA's ``h // group`` rides through).
    # ``None`` = the 2-D ``shape`` (the matmul tier's plain operands).
    box: tuple[int, ...] | None = None
    # An N-contiguous B a ``wgmma`` descriptor reads is stored ATOM-MAJOR: the N tile's 128-byte
    # swizzle atoms stack along the slab rows (``shape = (atoms · bk, atom)``, atom ``a`` at rows
    # ``a·bk``), so every atom is its own eight-row core groups — the descriptor's MN-major
    # canonical layout — and the slab's own row is one swizzle row, the plain B128 both transports
    # already spell. ``index`` / ``coords`` fold the atom into the row; the TMA fill deposits one
    # ``(bk, atom)`` box per atom because a box cannot step its gmem column between row blocks.
    atoms: int = 1
    # This operand's OWN element dtype, when it differs from the transport-level ``slab_dtype`` (a
    # mixed-dtype scalar contraction — fp32 A × fp16 B, the norm→linear split-combine shape).
    # ``None`` inherits the transport's. Sizing the B fill with A's element width issued 16 B
    # ``cp.async`` chunks at fp32 spacing over fp16 memory — misaligned addresses + overlapped data
    # (the Gemma ``k_linear_reduce`` bench_fail cluster).
    dtype: DataType | None = None
    # The companion BLOCK-SCALE slab of a byte-slab operand (NVFP4 or block-scaled fp8 weights) —
    # ``(slab name, the k block the scale spans, logical k per byte)``. One stored byte is one or
    # two logical K elements and every ``block`` of them share one scale, so the drain reads this
    # slab beside the bits and applies the scale as it decodes. The scale slab itself is a
    # :class:`SyncOperand`: its values are evaluated off the weight's scale cone, which is compute,
    # not a copy. ``None`` on every other operand.
    scale: tuple[str, int, int] | None = None
    # ``(row, col) -> Expression``: whether a slab cell lies inside the source, when the tile overhangs a
    # masked edge. The cp.async fill then zero-fills the chunks past it instead of re-reading the
    # edge's last row (``CpAsyncCopy.valid``). ``None``: every cell is in bounds.
    valid: Callable[[Expression, Expression], Expression] | None = None

    @property
    def slab(self) -> str:
        return f"_{self.tag}_smem"

    @property
    def elem_bytes(self) -> int | None:
        """The bytes of one element of this slab's own dtype, ``None`` when it inherits the transport's."""
        return self.dtype.nbytes if self.dtype is not None else None

    @property
    def desc(self) -> str:
        return f"_desc_{self.tag}"

    @property
    def box_extents(self) -> tuple[int, ...]:
        """The TMA box: the explicit ``box``, else one atom block of the slab (the whole slot at
        ``atoms == 1``)."""
        return self.box or (self.shape[0] // self.atoms, self.shape[1])

    def slot_row(self, slot: Expression) -> Expression | None:
        """The ring-slot row offset into this operand's multi-slot slab (``None`` for slot 0)."""
        return _slot_row(slot, self.shape[0])


@dataclass(frozen=True)
class SyncOperand:
    """One ``smem`` compute-filled slab operand — filled by plain per-thread COMPUTE, not an
    async copy. ``value(k0, row, col)`` returns the stmts producing the cell's value at slab
    coords ``(row, col)`` of the K-chunk at ``k0`` + the SSA name holding it: the fused producer
    CONE (the fused-edge A operand — the computed tile materializes straight into the slab the
    ``ldmatrix`` drain reads), or a materialized A whose dtype is converted by the typed slab
    store. Materialized edges already at the slab dtype use vectorized :class:`Operand` copies."""

    tag: str  # "a" / "b" — the smem-slab suffix
    shape: tuple[int, int]  # (rows, cols) of one ring slot
    value: Callable[[Expression, Expression, Expression], tuple[list[Statement], str]]  # (k0, row, col) -> (stmts, name)
    # A scheduled producer that writes the whole slab. Set ⇒ ``value`` is never called: the caller
    # runs the producer as its own pipeline segment, so a child contraction's operand live range
    # ends before this slab's drain begins.
    producer: Callable[[Expression], list[Statement]] | None = None
    # Smem swizzle mode this slab is written with ("NONE"/"B32"/"B64"/"B128") — the mma tier's
    # `_MmaOps.slab_swizzles`, applied by the fill's ``Write`` (the same flattened-index XOR the
    # cp.async fill uses) and read back by the ``ldmatrix`` drain. NONE outside the mma tier
    # (a plain-``Load`` drain cannot read a swizzled slab).
    swizzle: str = "NONE"
    # The companion block-scale slab, ``(slab, block, per_byte)`` — the same fact the copied
    # :class:`Operand` carries, on the filled side. A block-scaled operand whose codes this matmul
    # COMPUTES fills its own slab and still hands the drain the stored scales beside it, so the
    # drain must read the pairing off either kind.
    scale: tuple | None = None
    # This slab's OWN element dtype, when it differs from the transport's ``slab_dtype`` — an fp8
    # weight's block-scale slab keeps its f32 scale beside 16-bit operand slabs. ``None`` inherits
    # the transport's.
    dtype: DataType | None = None
    # ``k0 -> stmts`` run once per chunk ahead of this slab's cells, barrier included — the cone's
    # per-chunk statistic (:func:`~emmy.compiler.ir.schedule.views.cone_seam`'s ``chunk``), whose
    # rows the cells read back. ``None`` when the cone has none.
    before: Callable[[Expression], list[Statement]] | None = None
    # The row pad the scalar drain uses to spread power-of-two rows across banks.
    pad_cols: int = 0

    @property
    def slab(self) -> str:
        return f"_{self.tag}_smem"

    @property
    def elem_bytes(self) -> int | None:
        """The bytes of one element of this slab's own dtype, ``None`` when it inherits the transport's."""
        return self.dtype.nbytes if self.dtype is not None else None

    def slot_row(self, slot: Expression) -> Expression | None:  # noqa: ARG002
        """Always ``None`` — a sync-filled slab is SINGLE-BUFFER by construction: the compute /
        copy fill runs on the drain's own threads, so a prefetch slot for it buys no overlap
        (the work is serial either way) while doubling the slab. The synchronous fill's ``depth``
        rings its ``copy_operands`` only (:class:`SyncTransport`)."""
        return None


@dataclass(frozen=True)
class SyncTransport:
    """The synchronous ``smem`` producer — per-thread compute/copy fills closed by ONE CTA barrier.
    This is the mma tier's ``smem`` fill: a fused-edge producer cone materializing its operand tile
    rides ``operands`` (the per-thread compute loop), and every MATERIALIZED peer rides
    ``copy_operands`` as a vectorized copy issued BEFORE it, so the copies fly underneath the
    compute work — the same ``fill``/``commit``/``wait`` seam as the pure cp.async / TMA producers.
    A term with no computed edge at all (``operands`` empty) is the degenerate case: the plain
    blocking gmem→smem copy of both operands.

    ``copy_sync`` picks the peer copy instruction: ``cp.async`` (the default — closed by one
    ``CpAsyncWait`` + CTA barrier), or the BLOCKING vector load/store (:func:`sync_copy_fill`,
    closed by the CTA barrier alone) on a target without ``cp.async``. The slab layout, the
    striping and the drain are identical either way; only the copy instruction and the handshake
    differ.

    ``staged`` SPLITS that blocking copy into :func:`sync_copy_issue` (gmem→register) and
    :meth:`deposit` (register→smem), which is how ``depth`` buys overlap without ``cp.async``: the
    lane loads chunk ``i+ring-1`` into registers, the resident chunk's drain runs, and only then do
    the registers land in the slab. The in-flight bytes sit in registers instead of the copy engine
    — the same ``depth`` knob, one level further down the hierarchy — and the deposit's own CTA
    barrier is the whole handshake FOR THE PEERS, so the pipelined loop carries ONE barrier per
    chunk rather than the two an unsplit fill needs. Requested by a ``depth >= 2`` schedule and
    confirmed per slab: see :attr:`register_staged`.

    That saving is the peers' alone, and reading it as the group's was a silent wrong answer. The
    compute fill below does NOT ring: it writes the current chunk into a single-buffer slab at the
    top of the body and the drain reads it in the same body, so the deposit's end-of-body barrier
    is behind both. :attr:`fills_current_slot` is what keeps :meth:`wait` emitting that group's
    own barrier anyway.

    ``depth >= 2`` is the **asymmetric (peer-only) prefetch ring**: only the ``copy_operands``
    slabs ring (the copies for chunk ``i+ring-1`` fly under the compute fill AND the drain of chunk
    ``i``), while the sync-filled slabs stay single-buffer and fill the CURRENT chunk off the
    skeleton's ``k0_cur`` handle — ringing a compute fill buys no overlap (it runs on the drain's
    own threads). The ring depths are fork siblings enumerated beside ``d1``; which deploys is
    evidence's decision per shape and card.

    The compute fill assigns each thread a run of ``V`` **contiguous** slab cells (``V`` = the
    16-byte vector width, always dividing the slab's inner extent): the ``row``/``col`` derivation
    hoists out of the per-cell code (one div/mod per run, not per cell), the per-thread gmem reads
    and smem stores are contiguous (ptxas merges them into wide accesses), and the cone stmts are
    replicated per lane-local cell with a ``__c<j>`` SSA suffix."""

    operands: tuple[SyncOperand, ...]
    slab_dtype: DataType
    cta: CtaTile
    # The optional one-shot per-row statistic prologue (:func:`sync_stat_fill` — the fused
    # norm→linear cone's cooperative reduce), emitted once ahead of the K-loop.
    prologue_stmts: tuple[Statement, ...] = ()
    # Materialized peers filled by a vectorized copy instead of the per-thread compute loop.
    copy_operands: tuple[Operand, ...] = ()
    # LOOP-INVARIANT staged peers — copied ONCE ahead of the loop and never refilled, because their
    # gmem address does not advance with the chunk. Declared and
    # filled here, and deliberately absent from :func:`_staged_slabs`: with nothing advancing there
    # is no live range to schedule, so they never enter the pipeline at all.
    invariant_operands: tuple[Operand, ...] = ()
    # ``True`` → the peers copy with the BLOCKING vector load/store (no ``cp.async`` on the target).
    copy_sync: bool = False
    # ``True`` → the schedule asked for a ring (``depth >= 2``), so split that blocking copy across
    # the drain. :attr:`register_staged` is the confirmed answer.
    staged: bool = False
    # The kernel's gmem buffers by name — the shapes :meth:`_run_plans` proves a vector read's alignment against. A
    # read of a buffer missing here stays per-cell.
    inputs: object = None

    @property
    def elem_bytes(self) -> int:
        """The bytes of one element of :attr:`slab_dtype`."""
        return self.slab_dtype.nbytes

    @property
    def register_staged(self) -> bool:
        """Whether the peer copies actually split (issue → drain → deposit). A ring on a blocking
        copy asks for it; every per-chunk peer must also stripe evenly over the CTA, because the
        staged values live in unrolled registers (:func:`_sync_copy_runs`). All-or-nothing across
        the peers: one unsplit slab would need its own barrier before the drain, which is the very
        cost the split exists to remove."""
        return (
            self.staged
            and self.copy_sync
            and bool(self.copy_operands)
            and all(_sync_copy_runs(op.shape, self.cta, op.elem_bytes or self.elem_bytes) is not None for op in self.copy_operands)
        )

    def slab_decls(self, ring: int) -> list[Statement]:
        # Sync-filled slabs are single-buffer (see :meth:`SyncOperand.slot_row`); of the copied
        # peers only the per-chunk ones allocate the ring — the loop-invariant peers never advance,
        # so one slot holds them. Each peer is sized by its OWN element width and row pad: a copied
        # peer here is a copied operand there (a packed-pair weight's byte slab beside an f16 A),
        # so a byte slab keeps its 16 B alignment and its padded rows. Every copied peer aligns
        # through :func:`_fill_align` — its swizzle atom or its fill chunk, whichever is stricter.
        def peer(op: Operand, rows: int) -> Statement:
            eb = op.elem_bytes or self.elem_bytes
            return slab_smem(
                op.slab,
                rows,
                op.shape[1] + op.pad_cols,
                op.dtype or self.slab_dtype,
                align=_fill_align(op.shape[1], eb, op.swizzle),
            )

        decls = [
            *(
                slab_smem(
                    op.slab,
                    op.shape[0],
                    op.shape[1] + op.pad_cols,
                    op.dtype or self.slab_dtype,
                    align=_fill_align(op.shape[1], op.elem_bytes or self.elem_bytes, op.swizzle),
                )
                for op in self.operands
            ),
            *(peer(op, ring * op.shape[0]) for op in self.copy_operands),
            *(peer(op, op.shape[0]) for op in self.invariant_operands),
        ]
        if self.register_staged:
            decls += [
                decl
                for op in self.copy_operands
                if (decl := _volta_store_decl(op=op, ring=ring, cta=self.cta, elem_bytes=self.elem_bytes)) is not None
            ]
            decls += [decl for op in self.copy_operands for decl in _volta_gmem_decls(op=op, cta=self.cta, elem_bytes=self.elem_bytes)]
        return decls

    def prologue(self, ring: int) -> list[Statement]:  # noqa: ARG002
        # The invariant peers first, closed by their own handshake: every later reader — the stat
        # prologue below and every chunk's fill — reads them already resident.
        copy = sync_copy_fill if self.copy_sync else cp_async_fill
        out: list[Statement] = []
        for op in self.invariant_operands:
            out += copy(
                slab=op.slab,
                shape=op.shape,
                src=op.buf,
                gmem_index=op.index(_lit(0)),
                cta=self.cta,
                elem_bytes=op.elem_bytes or self.elem_bytes,
                name=op.tag,
                swizzle=op.swizzle,
            )
        if out:
            out += [Sync()] if self.copy_sync else [*cp_async_commit(), *cp_async_wait(0)]
        return [*out, *self.prologue_stmts]

    @staticmethod
    def _affine_step(a: Expression, b: Expression, ctx: SimplifyCtx) -> int | None:
        """The literal difference ``b - a`` when both are affine over the same free vars with
        equal coefficients (``affine_form`` — the vectorizer's decomposition; a plain
        ``simplify`` cannot fold ``(k0 + 1) - k0``), else ``None``."""
        free = a.free_vars() | b.free_vars()
        fa, fb = affine_form(a, free), affine_form(b, free)
        if fa is None or fb is None or fa[1] != fb[1]:
            return None
        d = BinaryExpression("-", fb[0], fa[0]).simplify(ctx)
        return d.value if isinstance(d, Literal) and isinstance(d.value, int) else None

    def _run_plans(self, op: SyncOperand, v: int) -> list[str]:
        """Per-position emission plan for one operand's ``V``-cell fill run — ``"vector"`` or
        ``"cell"``. Classified by PROBING the value closure at synthetic coords (col 0 vs col 1; the
        probe stmts are planning-only, never emitted):

        - a scalar ``Load`` whose last-dim index advances by exactly +1 per cell, leading dims
          col-free, and whose every run starts on a ``V``-element boundary of its buffer (the
          cone's k-indexed operand read) ⇒ the run's V scalar loads merge into ONE vector ``Load``.
          A run starts at a multiple of ``V`` along the slab col, and the chunk base ``k0`` is one
          too, so :func:`copies_aligned` proves the whole address of every run start at ``k0 = 0``:
          a slice's offset, and every leading coordinate times its row stride (a 260-wide bf16 row
          puts every odd row 8 B off the 16 B grid);
        - anything else replicates per cell (a cone stmt whose read doesn't advance +1 with
          the slab col — e.g. a col-strided gather, or a vector read no shape proves aligned). A
          statement that is the same at every col (the stat-row loads, whose index is the run's
          row alone) replicates too: the body's optimization holds its value once."""
        probe_row, probe_k0, probe_col, zero = Var("__srow"), Var("__sk0"), Var("__scol"), Literal(0, "int")
        s0, _ = op.value(probe_k0, probe_row, zero)
        s1, _ = op.value(probe_k0, probe_row, Literal(1, "int"))
        sz, _ = op.value(zero, probe_row, probe_col)
        ctx = SimplifyCtx.empty()
        plans: list[str] = []
        for p, (a, b) in enumerate(zip(s0, s1, strict=True)):
            # A read of a 0-d buffer (a calibrated scale) has no last-dim index: it is the same at every col.
            loads = isinstance(a, Load) and isinstance(b, Load) and a.index and b.index
            step = SyncTransport._affine_step(a.index[-1], b.index[-1], ctx) if loads else None
            if (
                isinstance(a, Load)
                and a.is_scalar
                and b.is_scalar
                and a.input == b.input
                and len(a.index) == len(b.index)
                and all(str(x) == str(y) for x, y in zip(a.index[:-1], b.index[:-1], strict=True))
                and step == 1
                and isinstance(sz[p], Load)
                and copies_aligned(sz[p], probe_col.name, v, self.inputs)
            ):
                plans.append("vector")
            else:
                plans.append("cell")
        return plans

    @property
    def issues_across_back_edge(self) -> bool:
        """Whether the ring issues each chunk's copy at the END of the iteration before the one that
        deposits it, past that iteration's barrier, instead of at the top of the depositing one.

        Measured on the V100: issued at the top, ptxas sinks the eight 16 B loads of a 128x128 tile a
        third of the way into the mma stream, and the deposit then waits on them (a fifth of the
        partial's stall samples). Issued past the barrier through the read-only path, and carried as
        packed vectors the deposit reads its elements from, the Qwen3-0.6B s512 projections' best rows went
        down 75.8 -> 67.1 us, o 52.3 -> 49.2, q 45.6 -> 42.5. Only a pure copy ring moves: a compute
        fill writes the current chunk at the top of the body and keeps its own order."""
        return self.register_staged and not self.fills_current_slot

    def fill(self, *, k0: Expression, slot: Expression, k0_cur: Expression | None = None, carried: bool = False) -> list[Statement]:
        out: list[Statement] = []
        # Issue the peer copies FIRST — at ``depth 1`` they run (cp.async: fly) while the compute
        # fill below runs; at ``depth >= 2`` (the peer-only ring) ``k0``/``slot`` are the
        # skeleton's PREFETCH chunk/slot, so they additionally cover the previous chunk's drain.
        copy = sync_copy_fill if self.copy_sync else cp_async_fill
        for op in self.copy_operands:
            assert op.swizzle == "NONE" or op.pad_cols == 0, "a padded slab must stay NONE-swizzle"
            if self.register_staged:
                # The issue half only — :meth:`deposit` stores these registers into ``slot`` past
                # the drain the skeleton places between the two.
                out += sync_copy_issue(
                    shape=op.shape,
                    src=op.buf,
                    gmem_index=op.index(k0),
                    cta=self.cta,
                    elem_bytes=op.elem_bytes or self.elem_bytes,
                    name=op.tag,
                    k0=k0 if _volta_gmem_bases(op=op, cta=self.cta, elem_bytes=self.elem_bytes) is not None else None,
                    carried=carried,
                )
                continue
            out += copy(
                slab=op.slab,
                shape=op.shape,
                src=op.buf,
                gmem_index=op.index(k0),
                cta=self.cta,
                elem_bytes=op.elem_bytes or self.elem_bytes,
                name=op.tag,
                row_offset=op.slot_row(slot),
                swizzle=op.swizzle,
            )
        # The sync (compute / copy) fills target the CURRENT chunk in their single-buffer slabs —
        # ``k0_cur`` (== ``k0`` at depth 1; the un-clamped loop base under a prefetch ring). The
        # ring-priming call passes ``k0_cur=None``: there is no current chunk yet, so only the
        # async prefetches issue.
        if k0_cur is None:
            return out
        for op in self.operands:
            if op.producer is not None:
                continue  # a scheduled producer fills the whole slab in its own segment
            if op.before is not None:
                out += op.before(k0_cur)
            rows, cols = op.shape
            v = copy_width(cols, op.elem_bytes or self.elem_bytes)
            fe = Axis(name=f"_f{op.tag}", extent=(rows * cols) // v)
            base = _mul(Var(fe.name), _lit(v))
            row = BinaryExpression("/", base, _lit(cols))  # constant across the run: v divides cols
            col = BinaryExpression("%", base, _lit(cols))
            smem_row = row
            plans = self._run_plans(op, v)
            body: list[Statement] = []
            vals: list[str] = []
            cell_stmts: list[list[Statement]] = []
            for j in range(v):
                cell_col = _add(col, _lit(j)) if j else col
                stmts, val = op.value(k0_cur, row, cell_col)
                cell_stmts.append(stmts)
                vals.append(val)
            vals = [f"{val}__c{j}" for j, val in enumerate(vals)]
            # Each replica suffixes its SSA defs. VECTOR positions (a scalar gmem ``Load`` whose
            # last-dim index advances by exactly +1 per cell — the cone's k-indexed operand read)
            # merge the run's V scalar 2 B loads into ONE vector ``Load`` binding every cell's
            # suffixed name (one 16 B ld like the cp.async fill, instead of V scalar loads — the
            # compute fill issued 3.6x cuBLAS's LSU instructions). Everything else replicates per
            # cell. The vector load takes the first cell's index, renamed with it: a leading coordinate may read a name
            # the cell binds (a weight gathered by a statistic row's index).
            local = {nm for st in cell_stmts[0] for nm in exposed_defines(st)}
            renames = [{nm: f"{nm}__c{j}" for nm in local} for j in range(v)]
            for p in range(len(cell_stmts[0])):
                cells = [cell_stmts[j][p].rewrite(lambda nm, names=names: names.get(nm, nm)) for j, names in enumerate(renames)]
                if plans[p] == "vector":
                    ld = cells[0]
                    body.append(Load(names=tuple(cell.names[0] for cell in cells), input=ld.input, index=ld.index, dtype=ld.dtype))
                else:
                    body += cells
            # ONE vector Write per run (the run is ``V`` contiguous 16-byte-aligned cells, so the
            # store is a single st.128 like the cp.async fill's chunk deposit) — V scalar 2 B
            # stores at 16 B thread stride were 8-way bank-conflicted, and the downstream
            # vectorizer cannot re-merge them (the run base's ``(fe·V) % cols`` anchor defeats
            # its affine alignment proof). A swizzled slab relocates the whole aligned chunk
            # (the XOR passes intra-chunk bits through), so the vector store stays legal.
            body.append(Write(output=op.slab, index=(smem_row, col), values=tuple(vals), swizzle=op.swizzle))
            out.append(
                Loop.strided(axis=fe, start=self.cta.linear_tid, step=_lit(self.cta.n_threads), body=Body(tuple(body)), unroll=False)
            )
        return out

    def deposit(self, *, slot: Expression, ring: int) -> list[Statement]:
        """Land the registers :meth:`fill` issued into ring ``slot`` — the second half of the split
        blocking copy, placed by :func:`pipelined_kloop` past the resident chunk's drain. Empty on
        every unsplit transport, whose bytes land in their own ``wait``. The staged names a back-edge
        issue carried are read from its packed vectors where the stores read them (:class:`Load`
        ``carried``)."""
        if not self.register_staged:
            return []
        out: list[Statement] = []
        for op in self.copy_operands:
            out += sync_copy_deposit(
                slab=op.slab,
                shape=op.shape,
                cta=self.cta,
                elem_bytes=op.elem_bytes or self.elem_bytes,
                name=op.tag,
                row_offset=op.slot_row(slot),
                swizzle=op.swizzle,
                ring=ring,
                slot=slot,
            )
        return out

    def commit(self) -> list[Statement]:
        return cp_async_commit() if self.copy_operands and not self.copy_sync else []

    @property
    def fills_current_slot(self) -> bool:
        """Whether this group writes a slab THIS iteration that the SAME iteration's drain reads.

        The register-staged deposit publishes itself: it targets the PREFETCH slot no lane is
        reading, and the barrier the skeleton places past the drain covers it. A compute fill is the
        opposite — :meth:`fill` writes it at the top of the body into the CURRENT chunk's
        single-buffer slab (the peer-only ring leaves those unringed by design), and the drain reads
        it in the same body, so the deposit's barrier sits behind both and publishes nothing. An op
        with a scheduled ``producer`` fills in its own segment and is not one of these."""
        return any(op.producer is None for op in self.operands)

    def wait(self, *, in_flight: int, slot: Expression, phase: Expression) -> list[Statement]:  # noqa: ARG002
        if self.register_staged and not self.fills_current_slot:
            return []  # the deposit's own barrier past the drain is this group's whole handshake
        return cp_async_wait(in_flight) if self.copy_operands and not self.copy_sync else [Sync()]


@dataclass(frozen=True)
class CpAsyncTransport:
    """The cp.async producer: cooperative gmem→smem fills committed into groups, drained by
    ``CpAsyncWait(group=in_flight)``. ``operands`` is the ``(A, B)`` :class:`Operand` pair; each
    ``operand.index(k0)`` is the per-cell ``(row, col) → gmem-index`` closure (its tier bakes in the
    masked-axis clamp)."""

    operands: tuple[Operand, Operand]
    slab_dtype: DataType
    cta: CtaTile

    @property
    def elem_bytes(self) -> int:
        """The bytes of one element of :attr:`slab_dtype`."""
        return self.slab_dtype.nbytes

    def slab_decls(self, ring: int) -> list[Statement]:
        # Every slab here is cp.async-filled, so each aligns to its copy chunk or its swizzle atom,
        # whichever is stricter (:func:`_fill_align`). The chunk half is what a 1-byte (fp8) slab's
        # natural 1 B alignment misses, and equally what an f16 slab's 2 B alignment misses — the
        # chunk follows the row span, not the element. The padded row stride is 16-divisible by
        # legality, so aligning the base keeps every later row aligned too.
        return [
            slab_smem(
                op.slab,
                ring * op.shape[0],
                op.shape[1] + op.pad_cols,
                op.dtype or self.slab_dtype,
                align=_fill_align(op.shape[1], op.elem_bytes or self.elem_bytes, op.swizzle),
            )
            for op in self.operands
        ]

    def prologue(self, ring: int) -> list[Statement]:
        return []

    def fill(self, *, k0: Expression, slot: Expression, k0_cur: Expression | None = None) -> list[Statement]:  # noqa: ARG002 — k0_cur is the sync transport's current-chunk handle
        out: list[Statement] = []
        for op in self.operands:
            # The software swizzle XOR assumes dense power-of-two rows; a padded slab already
            # breaks the same-bank stride another way — the two fixes are mutually exclusive.
            assert op.swizzle == "NONE" or op.pad_cols == 0, "a padded slab must stay NONE-swizzle"
            out += cp_async_fill(
                slab=op.slab,
                shape=op.shape,
                src=op.buf,
                gmem_index=op.index(k0),
                cta=self.cta,
                elem_bytes=op.elem_bytes or self.elem_bytes,
                name=op.tag,
                row_offset=op.slot_row(slot),
                swizzle=op.swizzle,
                valid=op.valid,
            )
        return out

    def commit(self) -> list[Statement]:
        return cp_async_commit()

    def wait(self, *, in_flight: int, slot: Expression, phase: Expression) -> list[Statement]:
        return cp_async_wait(in_flight)  # keep ``in_flight`` prefetch groups outstanding + a CTA barrier


@dataclass(frozen=True)
class TmaTransport:
    """The TMA (``cp.async.bulk.tensor``) producer: one thread issues an ``arrive.expect_tx`` + a box
    copy per :class:`Operand` onto a **per-slot mbarrier array**; every thread waits on the slot's
    parity. The multi-slot mbarrier is what makes ``depth`` a free knob for TMA — ``wait(slot, phase)``
    gates the ring slot the same way ``CpAsyncWait(in_flight)`` gates a commit group."""

    operands: tuple[Operand, Operand]
    slab_dtype: DataType
    cta: CtaTile
    mbar: str = "_mbar"

    @property
    def elem_bytes(self) -> int:
        """The bytes of one element of :attr:`slab_dtype`."""
        return self.slab_dtype.nbytes

    @property
    def _tid0(self) -> Expression:
        return BinaryExpression("==", self.cta.linear_tid, _lit(0))

    @property
    def _total_bytes(self) -> int:
        return sum(math.prod(op.shape) * (op.elem_bytes or self.elem_bytes) for op in self.operands)

    def slab_decls(self, ring: int) -> list[Statement]:
        # TMA destination smem must be 128 B-aligned (a swizzled slab to its full atom period,
        # so the drain's from-base XOR matches the hardware deposit); one mbarrier per ring slot.
        decls: list[Statement] = [
            tma_descriptor(
                op.desc,
                op.buf,
                op.box_extents,
                swizzle=op.swizzle,
                elem_bytes=op.elem_bytes or self.elem_bytes,
            )
            for op in self.operands
        ]
        decls += [
            # TMA keeps the full table, NONE included: the box copy faults on an unaligned
            # destination, so an unswizzled TMA slab still pins 128 B (:data:`TMA_SLAB_ALIGN`).
            slab_smem(op.slab, ring * op.shape[0], op.shape[1], op.dtype or self.slab_dtype, align=_SWIZZLE_SLAB_ALIGN[op.swizzle])
            for op in self.operands
        ]
        decls.append(Smem(name=self.mbar, extents=(ring,), dtype=U64))
        return decls

    def _box_coords(self, op: Operand, k0: Expression) -> tuple:
        """The operand's TMA box-origin coordinates at K-chunk ``k0`` — split to match a
        swizzle-split descriptor box: when the box's inner dim was split down to the swizzle atom,
        the origin's inner coordinate divides by the atom width and a literal-0 atom coordinate is
        appended (the origin is always atom-aligned: the inner coordinate is a multiple of the slab
        inner span — ``bk_elems`` steps for A, ``tile_n`` blocks for B — which the atom divides)."""
        coords = op.coords(k0)
        if op.swizzle == "NONE":
            return coords
        inner = op.box_extents[-1]
        atom, _ = pick_swizzle_atom(inner, op.elem_bytes or self.elem_bytes)
        if atom >= inner:
            return coords
        return (*coords[:-1], BinaryExpression("/", coords[-1], _lit(atom)), _lit(0))

    def prologue(self, ring: int) -> list[Statement]:
        # Init every ring slot's mbarrier (one producer ``arrive`` per phase), then a CTA barrier so
        # every consumer sees the init before its first wait.
        inits = tuple(MbarrierInit(mbar=self.mbar, count=1, slot=_lit(s)) for s in range(ring))
        return [Cond(cond=self._tid0, body=inits), Sync()]

    def fill(self, *, k0: Expression, slot: Expression, k0_cur: Expression | None = None) -> list[Statement]:  # noqa: ARG002 — k0_cur is the sync transport's current-chunk handle
        body: list[Statement] = [MbarrierArriveExpectTx(mbar=self.mbar, bytes_=self._total_bytes, slot=slot)]
        for op in self.operands:
            # One box per slot, or one per atom of an atom-major slab: block ``a`` lands ``a`` box
            # heights down the slot and reads ``a`` atom widths along the operand's contiguous dim.
            coords, base, rows = self._box_coords(op, k0), op.slot_row(slot), op.box_extents[-2]
            for a in range(op.atoms):
                row = base if a == 0 else _lit(a * rows) if base is None else _add(base, _lit(a * rows))
                body.append(
                    TmaLoad(
                        smem=op.slab,
                        smem_index=(row or _lit(0), _lit(0)),
                        desc=op.desc,
                        coords=coords if a == 0 else (*coords[:-1], _add(coords[-1], _lit(a * op.shape[1]))),
                        mbar=self.mbar,
                        mbar_slot=slot,
                    )
                )
        return [Cond(cond=self._tid0, body=tuple(body))]

    def commit(self) -> list[Statement]:
        return []  # TMA has no commit-group; the arrive.expect_tx above already armed the barrier

    def wait(self, *, in_flight: int, slot: Expression, phase: Expression) -> list[Statement]:
        return [MbarrierWait(mbar=self.mbar, phase=phase, slot=slot)]


# The warp-specialized slot-release ring — consumers arrive after draining a slot, the producer
# parity-waits before refilling it (the reverse handshake the uniform path's trailing CTA barrier
# provided). One u64 mbarrier per ring slot, arrive count = the compute-thread count.
_EMPTY_MBAR = "_mbar_empty"

# Register redistribution between the bands (``setmaxnreg``, sm_90+ — every warp-spec kernel is
# TMA-gated, so the ``sm_<nn>a`` compile arch is already in effect). The proven pre-rebuild split:
# producers drop to the 24-register floor, consumers raise to 240. ``setmaxnreg.inc`` claims from
# the SM's per-CTA pool, so emit the pair only when the raised total provably fits the 64K-register
# file — past that envelope the split still runs, just without redistribution. ``setmaxnreg`` is a
# warp-GROUP instruction (``.sync.aligned`` over all four warps), so a band that is not whole warp
# groups — the one-warp producer of ``+p1`` — runs without it: beside two consumer groups, that
# kernel hung on the H100.
_PRODUCER_REGS = 24
_WARP_GROUP = 128
_CONSUMER_REGS = 240
_SM_REGFILE = 65536


def _end_var(k0: str, k_end: Expression | None) -> Var | None:
    """The chunk loop's early-stop bound as the name :func:`_end_bound` binds it under, or ``None`` with no early stop."""
    return Var(f"{k0}_end") if k_end is not None else None


def _end_bound(k0: str, k_end: Expression | None) -> list[Statement]:
    """The early-stop bound ``k_end`` as one named value ahead of the chunk loop, which the loop stops at and the
    prefetch clamps read: evaluated once, where the raw expression at every use measurably spills on the flash
    stream. A binding rather than a name the loop would imply, so the body's optimization carries it like any value."""
    return [Let(name=f"{k0}_end", value=k_end)] if k_end is not None else []


def _producer_band_kloop(
    *,
    transport: TmaTransport,
    drain: Callable[[Expression], list[Statement]],
    ring: int,
    bk_elems: int,
    n_chunks: int,
    k_extent: int,
    aux_threads: int,
    block_threads: int,
    k_end: Expression | None = None,
    in_flight=None,
) -> tuple[list[Statement], list[Statement]]:
    """The warp-SPECIALIZED staged K-loop — the same fill → wait → drain phases as the uniform
    skeleton below, split across two warp bands instead of software-pipelined in-warp. The producer
    band rides at the TAIL of the thread block (``threadIdx.x >= block_threads`` — the compute
    warps' grid decode is untouched, and the wrapped aux decode makes ``linear_tid == 0`` elect
    exactly the first producer thread for the TMA fill, so the transport is reused verbatim):

    - **producer** (``aux_threads``): its ELECTED thread (the transport's ``linear_tid == 0`` —
      the wrapped aux decode makes that exactly the band's first thread) primes slots
      ``0..ring-2``, then per chunk parity-waits the consumers' release of the target slot
      (:data:`_EMPTY_MBAR`, skipped on the first lap) and arms + box-copies the prefetch chunk.
      The non-elected producer threads run an empty loop and park.
    - **compute** (``block_threads``): per chunk parity-waits the data mbarrier, drains the slot
      (ldmatrix + mma), then a named ``bar.sync`` over the compute band (a CTA-wide
      ``__syncthreads()`` is UB on the divergent role branch) and ONE elected arrive releases the
      slot — the elected release rides the barrier's happens-before, so the empty mbarrier counts
      1, not ``block_threads`` (one smem atomic per chunk instead of one per thread; the
      pre-rebuild split used the same shape). The arrive helper carries the ``fence.proxy.async``
      that orders the band's GENERIC slab reads before the producer's next ASYNC box-copy into
      the slot.

    ``SetMaxNReg`` redistributes the register file between the branches when the raised total fits.
    """
    tid = Builtin("thread_idx.x")
    decls = transport.slab_decls(ring)
    decls.append(Smem(name=_EMPTY_MBAR, extents=(ring,), dtype=U64))
    # Prologue (pre-split, CTA-wide): ONE raw-tid-elected thread inits both mbarrier rings — the
    # transport's wrapped ``linear_tid == 0`` election would match one compute AND one aux thread
    # here — then a CTA barrier publishes the init. The transport's own prologue is not used.
    inits = tuple(MbarrierInit(mbar=transport.mbar, count=1, slot=_lit(s)) for s in range(ring))
    inits += tuple(MbarrierInit(mbar=_EMPTY_MBAR, count=1, slot=_lit(s)) for s in range(ring))
    pre: list[Statement] = [Cond(cond=BinaryExpression("==", tid, _lit(0)), body=inits), Sync()]

    k0, K = "_ks", k_extent
    pre += _end_bound(k0, k_end)
    end = _end_var(k0, k_end)
    i_expression = BinaryExpression("/", Var(k0), _lit(bk_elems))
    kaxis = Axis(name=k0, extent=K)
    setmaxnreg = (
        aux_threads % _WARP_GROUP == 0
        and block_threads % _WARP_GROUP == 0
        and _CONSUMER_REGS * block_threads + _PRODUCER_REGS * aux_threads <= _SM_REGFILE
    )

    # Producer: prefetch chunk ``c = i + ring - 1`` into slot ``c % ring`` (k0 clamped to the last
    # chunk on the overrun tail, exactly as the uniform ring does); from the second lap on
    # (``c >= ring`` ⟺ ``i >= 1``) wait release generation ``c/ring - 1`` first. The empty-wait
    # rides INSIDE the transport's elected-thread fill ``Cond`` — only the thread that issues the
    # box copy needs the slot's release.
    pref_chunk = BinaryExpression("+", i_expression, _lit(ring - 1))
    pref_slot = BinaryExpression("%", pref_chunk, _lit(ring))
    empty_phase = BinaryExpression("%", BinaryExpression("-", BinaryExpression("/", pref_chunk, _lit(ring)), _lit(1)), _lit(2))
    if ring >= 2:
        k0_next = BinaryExpression("+", Var(k0), _lit((ring - 1) * bk_elems))
        if k_end is not None:  # clamp onto the last chunk this CTA drains (the causal early stop)
            end_var = _end_var(k0, k_end)
            last_k0 = BinaryExpression("*", BinaryExpression("/", BinaryExpression("-", end_var, _lit(1)), _lit(bk_elems)), _lit(bk_elems))
            k0_pref = TernaryExpression(cond=BinaryExpression("<", k0_next, end_var), if_true=k0_next, if_false=last_k0)
        else:
            k0_pref = TernaryExpression(
                cond=BinaryExpression("<", k0_next, _lit(K)), if_true=k0_next, if_false=_lit((n_chunks - 1) * bk_elems)
            )
    else:
        k0_pref = Var(k0)
    (fill_cond,) = transport.fill(k0=k0_pref, slot=pref_slot)
    assert isinstance(fill_cond, Cond), "TmaTransport.fill is the elected-thread Cond"
    empty_wait = Cond(
        cond=BinaryExpression(">=", i_expression, _lit(1)), body=(MbarrierWait(mbar=_EMPTY_MBAR, phase=empty_phase, slot=pref_slot),)
    )
    prod_body: list[Statement] = [Cond(cond=fill_cond.cond, body=(empty_wait, *fill_cond.body))]
    prod: list[Statement] = [SetMaxNReg(_PRODUCER_REGS, "dec")] if setmaxnreg else []
    for s in range(ring - 1):  # prime chunks 0..ring-2 into slots 0..ring-2 (release generation 0)
        prod += transport.fill(k0=_lit(s * bk_elems), slot=_lit(s))
    prod.append(Loop.strided(axis=kaxis, start=_lit(0), step=_lit(bk_elems), body=Body(tuple(prod_body)), unroll=False, end=end))

    # Compute: wait the data parity, drain the slot, close the band on the named barrier, release.
    # A drain that leaves its group running (``in_flight``) has waited out the PREVIOUS chunk's
    # group only, so it releases that chunk's slot, one chunk late (:func:`_in_flight_kloop`).
    read_slot = BinaryExpression("%", i_expression, _lit(ring))
    read_phase = BinaryExpression("%", BinaryExpression("/", i_expression, _lit(ring)), _lit(2))
    cons_body: list[Statement] = list(transport.wait(in_flight=ring - 1, slot=read_slot, phase=read_phase))
    if in_flight is None:
        cons_body += drain(read_slot)
    else:
        cons_body += [*in_flight[0](read_slot), _last_chunk(k0, bk_elems, k_extent, k_end, in_flight[1])]
    cons_body.append(Sync(barrier_id=1, count=block_threads))
    elected = BinaryExpression("==", transport.cta.linear_tid, _lit(0))
    if in_flight is None:
        cons_body.append(Cond(cond=elected, body=(MbarrierArrive(mbar=_EMPTY_MBAR, slot=read_slot),)))
    else:
        prev_slot = BinaryExpression("%", BinaryExpression("+", i_expression, _lit(ring - 1)), _lit(ring))
        cons_body.append(
            Cond(
                cond=BinaryExpression("&&", elected, BinaryExpression(">=", i_expression, _lit(1))),
                body=(MbarrierArrive(mbar=_EMPTY_MBAR, slot=prev_slot),),
            )
        )
    cons: list[Statement] = [SetMaxNReg(_CONSUMER_REGS, "inc")] if setmaxnreg else []
    cons.append(Loop.strided(axis=kaxis, start=_lit(0), step=_lit(bk_elems), body=Body(tuple(cons_body)), unroll=False, end=end))

    role = Cond(cond=BinaryExpression(">=", tid, _lit(block_threads)), body=tuple(prod), else_body=tuple(cons))
    return decls, [*pre, role]


def _staged_slabs(transport) -> frozenset[str]:
    """The smem slab names ``transport`` fills — the liveness key a scheduled operand-group's live
    range is derived against (segments tag the slab names they READ; the group's range is the
    ``[first, last]`` interval of segments whose tags intersect these names)."""
    ops = (*getattr(transport, "operands", ()), *getattr(transport, "copy_operands", ()))
    return frozenset(op.slab for op in ops)


@dataclass(eq=False)
class _Group:
    """One operand-group being placed by :func:`pipelined_kloop` (internal working state — identity
    semantics, the counting pass indexes groups by object). ``kind`` is the DERIVED fill placement:
    ``"ring"`` (depth ≥ 2 — prefetch chunk ``i+ring-1`` at the top of the body), ``"current"``
    (depth 1, live across the whole body — fill chunk ``i`` at the top, wait immediately) or
    ``"kill"`` (depth 1, live in a proper sub-interval — refill chunk ``i+1`` at the kill point,
    right after the barrier past the last reader). ``lag`` is the iteration distance between a
    chunk's fill and its wait (``ring-1`` / ``0`` / ``1`` respectively) — also the number of
    chunks the prologue primes."""

    transport: object
    ring: int
    read_slot: Expression
    read_phase: Expression
    first: int = 0
    last: int = 0
    kind: str = "current"
    lag: int = 0
    n_flight: int = 0  # cp.async wait_group count (the static counting pass below)
    fill_slot: Expression = Literal(0, "int")  # the slot this iteration's fill targets — where a split fill lands
    back_edge: bool = False  # a two-slot split ring issuing past the barrier (``issues_across_back_edge``)


def _deposit(group: _Group, slot: Expression) -> list[Statement]:
    """The transport's register→smem landing, or nothing for a transport whose fill is not split
    (cp.async / TMA leave their in-flight bytes with the copy engine, not in registers)."""
    land = getattr(group.transport, "deposit", None)
    return land(slot=slot, ring=group.ring) if land is not None else []


def pipelined_kloop(
    *,
    operands: tuple[tuple[object, int], ...],
    build_segments: Callable[[tuple[Expression, ...]], list[tuple[list[Statement], frozenset[str]]]],
    bk_elems: int,
    n_chunks: int | Dim,
    k_extent: int | Dim,
    k0: str = "_ks",
    k_end: Expression | None = None,
    k_first: Expression | None = None,
    seed: bool = True,
    carried=None,
    in_flight=None,
) -> tuple[list[Statement], list[Statement]]:
    """The **one** liveness-scheduled staged K-loop skeleton — every staged form is this scheduler
    run over the loop body's dataflow; none is its own skeleton.

    ``operands`` is the ``(transport, depth)`` pair per scheduled operand-group; ``build_segments``
    is called ONCE with each group's read-slot expression (positional) and returns the body as ordered
    ``(stmts, reads)`` segments, ``reads`` naming the smem slabs the segment drains. Two structural
    facts drive every placement decision:

    - **live range**: the ``[first, last]`` segment interval whose ``reads`` intersect the group's
      slab names (:func:`_staged_slabs`) — wait before ``first``, and a CTA barrier after ``last``
      (all readers past the slab) before any refill may overwrite it;
    - **depth**: ``ring = min(depth, n_chunks)`` slots. ``ring >= 2`` prefetches chunk ``i+ring-1``
      at the top of the body (today's paired ring). ``ring == 1`` live across the WHOLE body fills
      chunk ``i`` at the top and waits immediately (no overlap to be had — the single-buffer
      degenerate). ``ring == 1`` live in a PROPER sub-interval refills chunk ``i+1`` at its kill
      point — the refill overlaps every segment outside the live range. The prologue primes exactly
      ``lag`` chunks — the fills the ``lag`` virtual iterations before step 0 would have issued.

    A loop-INVARIANT staged operand (value delta 0 per iteration)
    never enters the schedule: with nothing advancing there is no wait and no refill, so its whole
    derivation is a prologue-only fill the caller emits ahead of the loop.

    Synchronization is derived, not hand-counted: TMA groups parity-wait their own mbarrier
    (``phase = (i / ring) % 2``); cp.async groups get ``wait_group(N)`` with ``N`` = the count of
    younger commits issued between this group's fill and its wait point — a static counting pass
    over the placed schedule (the alternating K,V,K,V queue's uniform ``wait_group(1)`` is this
    count; the ring's ``ring-1`` likewise). Tail refills clamp onto the last needed chunk
    (re-fetched, never waited — keeps the fills unguarded and every barrier CTA-uniform).

    ``k_end`` (CTA-uniform, ``≤ k_extent``) stops the chunk loop early; the clamp re-pins onto the
    last NEEDED chunk via the loop's hoisted
    ``<k0>_end`` for-init bound. ``k_first`` (CTA-uniform, ``bk_elems``-aligned) STARTS it late —
    a sliding-window bound: the loop var stays absolute (drains index gmem
    by it), the slot / phase arithmetic rebases onto ``k0 − k_first``, and the prologue primes from
    ``k_first`` (each prime clamped onto the last needed chunk — a narrow band near the stream end
    could otherwise prime past a static extent). A symbolic ``k_extent`` (a ``Dim``) allocates the
    full ``depth`` ring and clamps every fill — ring prefetch and kill-point refill alike — against
    the runtime chunk count. Returns ``(slab_decls, [prologue…, outer_loop])``."""
    symbolic = isinstance(k_extent, Dim)
    k_pos: Expression = BinaryExpression("-", Var(k0), k_first) if k_first is not None else Var(k0)
    i_expression = BinaryExpression("/", k_pos, _lit(bk_elems))  # chunk index of the current step (stream-relative)

    groups: list[_Group] = []
    for transport, depth in operands:
        ring = depth if symbolic else (min(depth, n_chunks) if n_chunks >= 2 else 1)
        if ring == 1:
            read_slot, read_phase = _lit(0), BinaryExpression("%", i_expression, _lit(2))
        else:
            read_slot = BinaryExpression("%", i_expression, _lit(ring))
            read_phase = BinaryExpression("%", BinaryExpression("/", i_expression, _lit(ring)), _lit(2))
        groups.append(_Group(transport=transport, ring=ring, read_slot=read_slot, read_phase=read_phase))

    segments = build_segments(tuple(g.read_slot for g in groups))

    for g in groups:
        slabs = _staged_slabs(g.transport)
        readers = [s for s, (_stmts, reads) in enumerate(segments) if reads & slabs]
        assert readers, f"pipelined_kloop: no segment reads the staged slabs {sorted(slabs)}"
        g.first, g.last = readers[0], readers[-1]
        if g.ring >= 2:
            g.kind, g.lag = "ring", g.ring - 1
            g.back_edge = (
                g.ring == 2
                and getattr(g.transport, "issues_across_back_edge", False)
                and not symbolic
                and k_first is None
                and k_end is None
            )
        elif g.first == 0 and g.last == len(segments) - 1:
            g.kind, g.lag = "current", 0
        else:
            g.kind, g.lag = "kill", 1  # a symbolic extent rides the same runtime clamp as the ring prefetch

    def _fill_k0(lag: int) -> Expression:
        """The refill's chunk base — ``k0 + lag·bk``, clamped onto the last needed chunk (the
        ``k_end`` early stop reads the loop's hoisted ``<k0>_end`` for-init bound — inlining the
        raw expression per iteration measurably spills; a symbolic extent clamps at runtime)."""
        k0_next = BinaryExpression("+", Var(k0), _lit(lag * bk_elems))
        if k_end is not None:
            end_var = _end_var(k0, k_end)
            last_k0 = BinaryExpression("*", BinaryExpression("/", BinaryExpression("-", end_var, _lit(1)), _lit(bk_elems)), _lit(bk_elems))
            bound: Expression = end_var
        elif symbolic:
            last_k0 = BinaryExpression("*", BinaryExpression("-", n_chunks.expression, _lit(1)), _lit(bk_elems))
            bound = k_extent.expression
        else:
            last_k0 = _lit((n_chunks - 1) * bk_elems)
            bound = _lit(k_extent)
        return TernaryExpression(cond=BinaryExpression("<", k0_next, bound), if_true=k0_next, if_false=last_k0)

    def _prime_k0(c: int) -> Expression:
        """The prologue prime's chunk base — ``k_first + c·bk`` (plain ``c·bk`` for a zero-start
        stream, today's unclamped shape). A late-starting stream clamps each prime onto the last
        needed chunk with the RAW bound expressions (the loop's hoisted ``<k0>_end`` is not in scope in
        the prologue): a band narrower than ``lag`` chunks would otherwise prime past a static
        extent's gmem."""
        if k_first is None:
            return _lit(c * bk_elems)
        base = BinaryExpression("+", k_first, _lit(c * bk_elems))
        end: Expression = k_end if k_end is not None else (k_extent.expression if symbolic else _lit(k_extent))
        last_k0 = BinaryExpression("*", BinaryExpression("/", BinaryExpression("-", end, _lit(1)), _lit(bk_elems)), _lit(bk_elems))
        return TernaryExpression(cond=BinaryExpression("<", base, end), if_true=base, if_false=last_k0)

    decls: list[Statement] = []
    pre: list[Statement] = _end_bound(k0, k_end)
    for g in groups:
        decls += g.transport.slab_decls(g.ring)
    for g in groups:
        pre += g.transport.prologue(g.ring)
    primed_slots = False
    for g in groups:  # prime exactly ``lag`` chunks per group — what iterations -lag..-1 would have filled
        for c in range(g.lag):
            pre += g.transport.fill(k0=_prime_k0(c), slot=_lit(c))
            # A split fill has no copy engine to leave the prime in flight, and no drain ahead of
            # the loop to hide it behind — land it right here. Its staging registers are named per
            # LANE, not per slot, so a second prime would redeclare them; the resolvers guarantee
            # there is never one by capping such a ring at ``SPLIT_COPY_DEPTH`` slots.
            landing = _deposit(g, _lit(c))
            assert not (landing and c), f"a split fill primes one chunk, but this ring asked for {g.ring} slots"
            pre += landing
            pre += g.transport.commit()
            primed_slots |= bool(landing)
    if primed_slots:
        pre.append(Sync())  # every primed slot visible to every lane before the first drain reads it
    for g in groups:  # a back-edge ring issues chunk 1 here, into the registers the prime declared
        if g.back_edge:
            pre += g.transport.fill(k0=_lit(bk_elems), slot=_lit(1), carried=True)

    # The wait-group counting pass: lay the committing fills out in body order (top fills first,
    # then the kill-point refills by segment), and for each group count the commits issued between
    # its chunk's fill (``lag`` iterations back, position ``f_idx``) and its wait point (before
    # segment ``first`` — after the top fills and any earlier kill fills). Uniform-code assumption:
    # ALL threads issue fills in the same body order, so the per-thread commit queues agree — holds
    # by construction (fills are cooperative loops, never warp-divergent). Non-committing groups
    # (TMA / bare sync) get the value for signature parity only; their waits ignore it.
    committing = [g for g in groups if g.transport.commit()]
    events = [g for g in committing if g.kind in ("ring", "current")]
    events += sorted((g for g in committing if g.kind == "kill"), key=lambda g: g.last)
    m = len(events)
    for g in groups:
        if g not in events:
            g.n_flight = g.ring - 1 if g.kind == "ring" else g.lag
            continue
        f_idx = events.index(g)
        w_cnt = sum(1 for e in events if e.kind in ("ring", "current") or e.last < g.first)
        g.n_flight = (w_cnt - f_idx - 1) if g.lag == 0 else (m - 1 - f_idx) + (g.lag - 1) * m + w_cnt
        assert g.n_flight >= 0, "wait-group counting derived a negative in-flight count"

    if carried is not None and (
        region := _carried_kloop(groups, carried, pre, i_expression, _fill_k0, k0, k_extent, bk_elems, k_end, seed, symbolic, k_first)
    ):
        return decls, region
    if in_flight is not None and (
        region := _in_flight_kloop(groups, in_flight, pre, i_expression, _fill_k0, k0, k_extent, bk_elems, k_end, seed, k_first)
    ):
        return decls, region
    body: list[Statement] = []
    for g in groups:  # top fills: the ring prefetch / the single-buffer current-chunk fill
        if g.kind == "ring":
            g.fill_slot = BinaryExpression("%", BinaryExpression("+", i_expression, _lit(g.lag)), _lit(g.ring))
            if g.back_edge:
                continue  # its chunk ``i+1`` was issued past the previous iteration's barrier
            body += g.transport.fill(k0=_fill_k0(g.lag), slot=g.fill_slot, k0_cur=Var(k0))
            body += g.transport.commit()
        elif g.kind == "current":
            body += g.transport.fill(k0=Var(k0), slot=_lit(0), k0_cur=Var(k0))
            body += g.transport.commit()
    for s, (stmts, _reads) in enumerate(segments):
        for g in groups:
            if g.first == s:
                body += g.transport.wait(in_flight=g.n_flight, slot=g.read_slot, phase=g.read_phase)
        body += stmts
        enders = [g for g in groups if g.last == s]
        if enders:
            # A split fill lands HERE — past every reader of the resident slot, ahead of the barrier
            # that publishes it. It targets the PREFETCH slot, which no lane is reading, so this one
            # barrier serves both the landing and the slab protection: the group needs no other.
            for g in enders:
                body += _deposit(g, g.fill_slot)
            body.append(Sync())  # every reader past the slab(s) before a refill / later prefetch overwrites them
            for g in enders:
                if g.kind == "kill":
                    body += g.transport.fill(k0=_fill_k0(1), slot=_lit(0))
                    body += g.transport.commit()
                elif g.back_edge:
                    # Chunk ``i+2`` into the registers the deposit above just emptied; the next
                    # iteration lands it. Past the barrier nothing can sink it into the mma stream.
                    body += g.transport.fill(k0=_fill_k0(2), slot=_lit(0), carried=True)

    outer = Loop.strided(
        axis=Axis(name=k0, extent=k_extent),
        start=k_first if k_first is not None else _lit(0),
        step=_lit(bk_elems),
        body=Body(tuple(body)),
        unroll=False,
        end=_end_var(k0, k_end),
        seed=seed,
    )
    return decls, [*pre, outer]


def _carried_kloop(
    groups, carried, pre, i_expression, fill_k0, k0, k_extent, bk_elems, k_end, seed, symbolic, k_first
) -> list[Statement] | None:
    """The cp.async ring whose drain carries its fragments across chunks: every chunk's first atom-K
    step is loaded while the previous chunk's last step is in the tensor cores, and each chunk has
    one barrier. The last step of chunk ``i`` issues the prefetch of chunk ``i+ring-1`` into the
    slot chunk ``i-1`` held, waits for chunk ``i+1``, crosses the barrier and loads chunk ``i+1``'s
    first step into the other fragment set, then issues its own mmas. Chunk ``i-1``'s slot is free
    to refill there: its last read is a load issued before chunk ``i-1``'s barrier. The
    ``None`` return keeps the ordinary schedule: two groups, a ring under three (the prefetch would
    target the slot about to be read), a symbolic or banded stream, an odd step count."""
    if len(groups) != 1 or symbolic or k_first is not None:
        return None
    (g,) = groups
    if g.kind != "ring" or g.ring < 3 or not isinstance(g.transport, CpAsyncTransport):
        return None
    steps, loads, mmas = carried(g.read_slot)
    if steps < 2 or steps % 2:
        return None
    _, next_loads, _ = carried(BinaryExpression("%", BinaryExpression("+", i_expression, _lit(1)), _lit(g.ring)))
    _, first_loads, _ = carried(_lit(0))
    in_flight = g.ring - 2  # after this step's commit, every prefetch but the next chunk's may fly
    head = [*pre, *g.transport.wait(in_flight=in_flight, slot=_lit(0), phase=_lit(0)), *first_loads(0, "_s0")]
    body: list[Statement] = []
    for step in range(steps):
        this, other = f"_s{step % 2}", f"_s{(step + 1) % 2}"
        if step < steps - 1:
            body += loads(step + 1, other)
        else:
            slot = BinaryExpression("%", BinaryExpression("+", i_expression, _lit(g.lag)), _lit(g.ring))
            body += g.transport.fill(k0=fill_k0(g.lag), slot=slot, k0_cur=Var(k0))
            body += g.transport.commit()
            body += g.transport.wait(in_flight=in_flight, slot=slot, phase=_lit(0))
            body += next_loads(0, other)
        body += mmas(this)
    outer = Loop.strided(
        axis=Axis(name=k0, extent=k_extent),
        start=_lit(0),
        step=_lit(bk_elems),
        body=Body(tuple(body)),
        unroll=False,
        end=_end_var(k0, k_end),
        seed=seed,
    )
    return [*head, outer]


def _in_flight_kloop(groups, in_flight, pre, i_expression, fill_k0, k0, k_extent, bk_elems, k_end, seed, k_first) -> list[Statement] | None:
    """The ring whose drain leaves its last MMA group running (the ``wgmma`` drain waiting for all
    but one group): chunk ``i``'s instructions are still in the tensor cores while chunk ``i+1``'s
    are issued, so the tensor pipe never drains between chunks. The slot chunk ``i`` read is
    released one chunk late — once chunk ``i+1``'s drain has waited it out and the CTA barrier
    after it has passed — so the prefetch of chunk ``i+ring-1`` into slot ``(i-1) % ring`` moves
    from the top of the body to past that barrier, and one fewer fill is in flight at the wait.
    ``in_flight`` is ``(issue(slot), settle(n))``: the last chunk settles to no group in flight
    inside the loop (:func:`_last_chunk`). ``None`` keeps the ordinary schedule: several groups, a
    single-slot ring (its refill would overwrite the slot the running group reads), or a split fill."""
    if len(groups) != 1:
        return None
    (g,) = groups
    if g.kind != "ring" or g.back_edge or not isinstance(g.transport, (CpAsyncTransport, TmaTransport)):
        return None
    issue, settle = in_flight
    fill_slot = BinaryExpression("%", BinaryExpression("+", i_expression, _lit(g.lag)), _lit(g.ring))
    body = [
        *g.transport.wait(in_flight=g.ring - 2, slot=g.read_slot, phase=g.read_phase),
        *issue(g.read_slot),
        _last_chunk(k0, bk_elems, k_extent, k_end, settle),
        Sync(),
        *g.transport.fill(k0=fill_k0(g.lag), slot=fill_slot, k0_cur=Var(k0)),
        *g.transport.commit(),
    ]
    outer = Loop.strided(
        axis=Axis(name=k0, extent=k_extent),
        start=k_first if k_first is not None else _lit(0),
        step=_lit(bk_elems),
        body=Body(tuple(body)),
        unroll=False,
        end=_end_var(k0, k_end),
        seed=seed,
    )
    return [*pre, outer]


def _last_chunk(k0: str, bk_elems: int, k_extent, k_end: Expression | None, settle) -> Cond:
    """``settle(1)`` on every chunk but the last, ``settle(0)`` on the last. The last group is
    waited out INSIDE the loop, not by a wait after it: ptxas (CUDA 12.9) moved the epilogue's
    accumulator reads above a trailing ``wgmma.wait_group 0`` once it had unrolled the loop, and
    an H100 GEMM with a ReLU epilogue stored an eighth of its rows wrong."""
    bound = _end_var(k0, k_end) if k_end is not None else (k_extent.expression if isinstance(k_extent, Dim) else _lit(k_extent))
    more = BinaryExpression("<", BinaryExpression("+", Var(k0), _lit(bk_elems)), bound)
    return Cond(cond=more, body=tuple(settle(1)), else_body=tuple(settle(0)))


def staged_kloop(
    *,
    transport,
    drain: Callable[[Expression], list[Statement]],
    depth: int,
    bk_elems: int,
    n_chunks: int | Dim,
    k_extent: int | Dim,
    workers=None,
    block_threads: int | None = None,
    k0: str = "_ks",
    k_end: Expression | None = None,
    k_first: Expression | None = None,
    seed: bool = True,
    carried=None,
    in_flight=None,
) -> tuple[list[Statement], list[Statement]]:
    """The whole-body staged K-loop — ONE operand-group live across the entire ``drain``, run through
    :func:`pipelined_kloop` (the segment list is the single ``(drain(slot), slabs)`` entry, so the
    scheduler derives exactly the classic phases): ``ring = min(depth, n_chunks)`` slots (``<2``
    chunks ⇒ nothing to prefetch, ``ring == 1``); ``ring == 1`` fills chunk ``i`` into slot 0 and
    waits everything; ``ring >= 2`` primes chunks ``0..ring-2`` in the prologue, prefetches chunk
    ``i+ring-1`` (clamped to the last chunk so the commit/wait stays uniform across all CTA threads
    — the barrier-under-mask invariant) into slot ``(i+ring-1) % ring``, waits ``ring-1`` chunks in
    flight and ``drain``\\ s slot ``i % ring``. Returns ``(slab_decls, [prologue…, outer_loop])``.

    ``transport`` supplies fill/commit/wait + the slab layout; ``drain(slot)`` is the atom leaf reading
    ring ``slot`` (``ldmatrix`` fragments / scalar slab ``Load``\\ s). For TMA the wait phase toggles per
    slot generation (``chunk // ring``); cp.async ignores it (it gates on the commit group instead).

    ``workers`` (a resolved :class:`~emmy.compiler.ir.schedule.WarpSpec`) splits the same phases
    across producer / compute warp bands instead (:func:`_producer_band_kloop`) — TMA transport only (the
    scheduler's legality gate), ``block_threads`` naming the compute band.

    ``k0`` names the chunk loop variable (default ``"_ks"``) — a drain whose body references the
    chunk base by name passes its own axis name. ``seed=False`` suppresses the per-``Accum``
    identity seed ahead of the loop, for a carrier declared and seeded once outside it at a seed
    the term names (the chunk tier's twisted carrier).

    ``k_end`` (an ``Expression`` over in-scope grid vars, CTA-uniform, ``≤ k_extent``) stops the chunk
    loop early. Chunks past it fold the carrier
    identity exactly, so skipping them is bit-identical; the prefetch clamp re-pins onto the last
    NEEDED chunk (``((k_end − 1) / bk) · bk``). CTA-uniformity keeps the in-loop barriers legal.
    ``k_first`` starts it late (the banded stream's sliding-window bound) — same contract, applied
    at the other end; under ``workers`` the start is dropped (full stream — exact, un-skipped)."""
    # A symbolic ``k_extent`` is a ``Dim``: the chunk count is a runtime value, so allocate the full
    # ``depth`` ring (the tuned hint has >= depth chunks) and let the transport absorb any
    # over-primed tail chunk (TMA zero-fills its box; cp.async clamp-reads the last valid key rows)
    # — the drain masks those keys to the fold identity, so it stays bit-identical to gmem-direct.
    if workers is not None:
        assert not isinstance(k_extent, Dim), "producer-band + symbolic-kv staging is not built (the band drives static-kv TMA only)"
        assert isinstance(transport, TmaTransport), "warp specialization drives the TMA transport only (scheduler legality)"
        assert block_threads is not None, "warp specialization needs the compute-band thread count"
        # A banded stream start is not built for the producer/compute band split — stream the full
        # extent (the band mask keeps every skipped-candidate step at the fold identity, so
        # dropping the OPTIMIZATION is exact; only the tile-skip is lost under the band).
        return _producer_band_kloop(
            transport=transport,
            drain=drain,
            ring=min(depth, n_chunks) if n_chunks >= 2 else 1,
            bk_elems=bk_elems,
            n_chunks=n_chunks,
            k_extent=k_extent,
            aux_threads=32 * workers.producer_warps,
            block_threads=block_threads,
            k_end=k_end,
            in_flight=in_flight if min(depth, n_chunks) >= 2 else None,  # one slot cannot hold a running group and its refill
        )
    slabs = _staged_slabs(transport)

    def segments(slots):
        return [(drain(slots[-1]), slabs)]

    return pipelined_kloop(
        operands=((transport, depth),),
        build_segments=segments,
        bk_elems=bk_elems,
        n_chunks=n_chunks,
        k_extent=k_extent,
        k0=k0,
        k_end=k_end,
        k_first=k_first,
        seed=seed,
        carried=carried,
        in_flight=in_flight,
    )


def cell_coordinates(cell: Expression, shape: tuple[int, ...]) -> list[Expression]:
    """The coordinates of flat ``cell`` in a block buffer of ``shape``, row-major."""
    out, stride = [], math.prod(shape)
    for extent in shape:
        stride //= extent
        out.append(BinaryExpression("%", BinaryExpression("/", cell, _lit(stride)), _lit(extent)))
    return out


def striped(name: str, shape: tuple[int, ...], tid: Expression, threads: int, body_of: Callable, end=None) -> Loop:
    """The loop the CTA's ``threads`` stripe over the cells of a block buffer of ``shape``, from ``tid``: ``body_of``
    gives one cell's statements from its coordinates. Every block buffer is filled, copied and drained this way."""
    cell = Axis(name=name, extent=math.prod(shape))
    return Loop.strided(cell, tid, _lit(threads), tuple(body_of(cell_coordinates(Var(cell.name), shape))), end=end)


def _held_span(at: list[Expression], block: frozenset[str], extents: dict, whole: int) -> tuple[Expression, int] | None:
    """``(origin, span)`` where every read of one coordinate is ``origin`` over ``block`` alone plus a part that stays
    in ``[0, span)``, a span short of the coordinate's ``whole`` extent; else ``None``."""
    origin, span = None, 0
    for where in at:
        free = where.free_vars() - block
        form = affine_form(where, free)
        if form is None or (origin is not None and form[0] != origin) or form[0].free_vars() - block:
            return None
        origin = form[0]
        if any(coeff < 0 or name not in extents or not extents[name].is_static for name, coeff in form[1].items()):
            return None
        span = max(span, 1 + sum(coeff * (extents[name].as_static() - 1) for name, coeff in form[1].items()))
    return (origin, span) if span < whole else None


#: The prefix of the block buffer that holds a kept value (:func:`kept_fill`).
HELD = "_held"


def kept_fill(op, axes: tuple[Axis, ...], block: frozenset[str], tid: Expression, threads: int) -> tuple[object, list[Statement]]:
    """``op`` with every kept value the block holds, and the fill that holds it: each value a block buffer over the
    cells the block's reads reach, filled once by the CTA's ``threads`` striping it, then one barrier; each read a
    load of the buffer at the read's coordinates. Along a coordinate every read reaches as one origin over ``block``
    alone plus a bounded part, the buffer holds that part; along any other, the coordinate whole. ``op`` holds no
    read: it is returned with no fill."""
    from emmy.compiler.ir.pure.fold import Fold  # noqa: PLC0415
    from emmy.compiler.ir.stmt import OutputSpec  # noqa: PLC0415
    from emmy.compiler.ir.types import value_dtypes  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._fromloop import reads  # noqa: PLC0415

    found = reads(op)
    if not found:
        return op, []
    extents = {axis.name: axis.extent for axis in axes}
    kept: dict[int, list] = {}
    for read in found:
        kept.setdefault(id(read.operands[0]), []).append(read)
    # A fill pays only where the block holds more than one reader of a cell: two reads of the value, or one whose
    # coordinates leave out an axis the block sweeps. A value each cell of the block reads at its own coordinates
    # alone is computed where it is read; with no value held, the row's storage is refused (``010_materialize``).
    local = set(op.free_axes) - block
    kept = {
        key: readers
        for key, readers in kept.items()
        if len(readers) > 1 or local - {name for _, at in readers[0].at for name in at.free_vars()}
    }
    if not kept:
        return op, []
    replaced: dict[int, Fold] = {}
    fill: list[Statement] = []
    zero = SimplifyCtx.empty()
    for position, readers in enumerate(kept.values()):
        value_term = readers[0].operands[0]
        (value,) = value_term.exposes
        at = [dict(read.at) for read in readers]
        origins, shape = {}, []
        for name, _ in readers[0].at:
            whole = extents[name].as_static()
            found_span = _held_span([where[name] for where in at], block, extents, whole)
            origin, span = found_span if found_span is not None else (_lit(0), whole)
            origins[name] = origin
            shape.append(span)
        names = [name for name, _ in readers[0].at]
        cells = [name for name, span in zip(names, shape, strict=True) if span > 1]
        shape = tuple(span for span in shape if span > 1) or (1,)
        buffer = f"{HELD}{position}"
        index = tuple(Var(name) for name in cells) or (_lit(0),)
        for read, where in zip(readers, at, strict=True):
            (name,) = read.exposes
            at_cells = tuple(BinaryExpression("-", where[c], origins[c]).simplify(zero) for c in cells) or (_lit(0),)
            replaced[id(read)] = Fold.slab(Load(names=(name,), input=buffer, index=at_cells))
        body = value_term.lower(None, (OutputSpec(Write(output=buffer, index=index, values=(value,))),), axes)
        dtype = value_dtypes(body).get(value, F32)

        def one_cell(here, cells=cells, origins=origins, body=body, value=value, buffer=buffer):
            at_cell = dict(zip(cells, here, strict=True))
            coordinates = {name: BinaryExpression("+", origin, at_cell.get(name, _lit(0))) for name, origin in origins.items()}
            return [
                stmt.substitute(coordinates).replace(index=tuple(here) or (_lit(0),))
                if isinstance(stmt, Write) and stmt.output == buffer
                else stmt.substitute(coordinates)
                for stmt in body
            ]

        fill += [Smem(name=buffer, extents=shape, dtype=dtype), striped(f"{buffer}_cell", shape, tid, threads, one_cell)]
    done: dict[int, Fold] = {}

    def swapped(node):
        if id(node) in replaced:
            return replaced[id(node)]
        if id(node) not in done:
            operands = tuple(swapped(edge) for edge in node.operands)
            changed = any(new is not old for new, old in zip(operands, node.operands, strict=True))
            done[id(node)] = node.replace(operands=operands) if changed else node
        return done[id(node)]

    return swapped(op), [*fill, Sync()]
