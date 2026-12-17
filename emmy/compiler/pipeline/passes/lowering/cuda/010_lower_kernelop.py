"""Lower each ``KernelOp`` node to a ``CudaOp``.

Generates the kernel's code and derives the
launch geometry. The body is a single :class:`Grid` (``007_decode_grid`` decoded the tile into it), so the
grid is sized from its element count over its block (``BLOCK_SIZE`` scalar tier, the cooperative ``block_threads``
otherwise). A **symbolic reduce / output-sweep axis** (a
dynamic ``seq_len`` inside the body's loops) becomes a runtime ``int`` arg: the kernel
signature gains one ``int <name>`` per symbolic ``Dim`` and the launch resolves it from the
input array shapes (``sym_values`` → ``runtime_args``). The free (grid) axes are static
here (``010_lift`` defers a symbolic free axis), so the grid stays a static int.

The code is PTX text for ptxas, from the Kernel IR to PTX compiler (``ir/kernel/ptx``). A kernel the compiler has
no rule for (``NotImplementedError``) is an error, as is every other refusal: it says the kernel is not what the code generator
takes, or the compiler is wrong.
"""

import math
from dataclasses import replace

from emmy.compiler.dim import as_static
from emmy.compiler.graph import Node
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import is_f4_pair_table
from emmy.compiler.ir.cuda import CudaOp, TmaDescMeta
from emmy.compiler.ir.expression import Literal
from emmy.compiler.ir.kernel import KernelOp, ptx
from emmy.compiler.ir.kernel.interface import buffer_dtypes, kernel_interface
from emmy.compiler.ir.kernel.ir import Grid, RegStore, TmaDescriptor, tile_is_static, tile_n_dim, tile_n_elements
from emmy.compiler.ir.pure.fold import EXTENTS
from emmy.compiler.ir.stmt import Load, Write, ZeroPrologue, check_input
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.lowering.cuda._helpers import atomic_outputs as _atomic_outputs
from emmy.compiler.pipeline.passes.lowering.cuda._helpers import paged_buffers
from emmy.compiler.pipeline.search.space import CONTRACT_FMA, FLUSH_TO_ZERO, precision_pin
from emmy.compiler.wire import kernel_tile

PATTERN = [Pattern("root", KernelOp)]


def _tma_descriptors(kernel: KernelOp) -> tuple[TmaDescMeta, ...]:
    """Each distinct ``TmaDescriptor`` in the body → a ``TmaDescMeta`` the backend
    encodes at launch (``cuTensorMapEncodeTiled`` off the bound array's device
    pointer + the box). First-seen order; deduped by descriptor name so the param
    list matches the kernel's parameters (``kernel_interface``)."""
    seen: dict[str, TmaDescMeta] = {}
    for s in kernel.body.iter_of_type(TmaDescriptor):
        seen.setdefault(s.name, TmaDescMeta(name=s.name, src_buf=s.src_buf, box_extents=s.box_extents, swizzle=s.swizzle))
    return tuple(seen.values())


def _symbolic_runtime_args(kernel: KernelOp) -> tuple[str, ...]:
    """Every symbolic ``Dim`` name the body references, in first-seen order — via an axis
    extent (a dynamic reduce / output-sweep ``seq_len``) or inside a stmt ``Expression`` (a
    ``Load``/``Write`` index carrying a normalized negative-slice offset like
    ``seq_len - 1``, which needs the arg even when every axis is static). The kernel takes
    one ``int`` arg per name, the launch resolves it from the input shapes. Statement-expression free
    vars are filtered to names carried by the kernel's tensor shapes so loop / SSA vars
    never match, beside the program's own symbolic sizes (``EXTENTS``: a term may read one no buffer of the kernel
    carries, the last index of a symbolic range). Dict-keyed for stable ordering."""
    shape_syms: set[str] = set(EXTENTS.get())
    for t in (*kernel.inputs.values(), *kernel.outputs.values()):
        for d in t.shape:
            if not d.is_static:
                shape_syms |= d.expression.free_vars()
    seen: dict[str, None] = {}
    for s in kernel.body.iter():
        axes = s.axes if isinstance(s, Grid) else ((s.axis,) if hasattr(s, "axis") else ())
        for ax in axes:
            if isinstance(ax, Axis) and not ax.extent.is_static:
                for nm in ax.extent.expression.free_vars():
                    seen.setdefault(nm, None)
        for e in s.expressions():
            for nm in e.free_vars():
                if nm in shape_syms:
                    seen.setdefault(nm, None)
    return tuple(seen)


def _slotted(kernel: KernelOp) -> tuple[KernelOp, dict[str, str]]:
    """``kernel`` with every buffer its exact identity names renamed to its role slot (``buf<i>``) and declared in
    role order, and the slot of each such buffer: two kernels of one identity under one schedule compile to one code,
    which their one name launches (:func:`~emmy.compiler.wire.kernel_name`). A buffer outside the identity (a
    neighbor's zero-init) keeps its name."""
    tile = kernel_tile(kernel)
    roles = tile.canonical_buffers() if tile is not None else ()
    declared = {*kernel.inputs, *kernel.outputs}
    slots = {buffer: f"buf{i}" for i, buffer in enumerate(roles) if buffer in declared}
    rank = {buffer: i for i, buffer in enumerate(slots)}

    def io(tensors: dict) -> dict:
        ordered = sorted(tensors, key=lambda n: rank.get(n, len(rank)))
        return {slots.get(n, n): replace(tensors[n], name=slots.get(n, n)) for n in ordered}

    if not slots:
        return kernel, {}
    return replace(kernel, body=kernel.body.rename_buffers(slots), inputs=io(kernel.inputs), outputs=io(kernel.outputs)), slots


def _unslotted(arg: str, back: dict[str, str]) -> str:
    """The graph buffer a launch argument binds: a slot's buffer, a paged slot's page table under the buffer's
    name (``<buffer>__pages``)."""
    base, pages, _ = arg.partition("__pages")
    return back.get(base, base) + pages if pages else back.get(arg, arg)


def rewrite(match: Match, root: Node, ctx) -> CudaOp | None:
    kernel: KernelOp = root.op
    grids = [s for s in kernel.body if isinstance(s, Grid)]
    if len(grids) != 1:
        raise RuleSkipped("only single-grid KernelOps lower so far")
    (grid_stmt,) = grids

    name = kernel.name
    # Buffer shapes / dtypes for the code generator come from the op's I/O Tensors
    # (snapped to the graph by the matcher's populate_io). A symbolic reduce axis adds an
    # ``int <name>`` runtime arg to the signature, threaded through to the CudaOp.
    # A serial axis is a runtime coordinate: one ``int`` param, one launch per value.
    runtime_args = tuple(dict.fromkeys((*_symbolic_runtime_args(kernel), *(axis.name for axis in kernel.serial))))
    tensors = {**kernel.inputs, **kernel.outputs}
    paged = paged_buffers(kernel, match.graph)
    if paged:
        # A paged buffer has no base pointer to take: only ``Load`` / ``Write`` resolve a page,
        # so any other stmt touching it (a TMA descriptor, a cp.async stage, a fragment store)
        # would need a base this ABI cannot give — unless one page spans the buffer, whose base
        # the code reads from the table once — and a zero-init would have to memset a slab that does not exist.
        # A fragment store whose rows and columns run along dimensions inside the paged axis, at their own strides,
        # each side within its dimension's extent or guarded on that dimension's index below it, stores into the one
        # page its index names; the code generator proves the extents from the index's ranges.
        names = {entry[0] for entry in paged}
        split = {n: axis for n, axis, _, whole in paged if not whole}

        def one_page(s):
            if not isinstance(s, RegStore) or s.dst_buffer not in split:
                return False
            shape = tensors[s.dst_buffer].shape

            def static(dims):
                try:
                    return math.prod(as_static(d) for d in dims)
                except (TypeError, ValueError):
                    return None

            def inside(dim, size, ld, guard):
                if dim is None or dim <= split[s.dst_buffer] or ld not in (0, static(shape[dim + 1 :])):
                    return False
                extent = static(shape[dim : dim + 1])
                bound = guard[1].value if guard is not None and isinstance(guard[1], Literal) else None
                guarded = bound is not None and extent is not None and guard[0] == s.dst_index[dim] and bound <= extent
                return extent is None or extent >= size or guarded

            return inside(s.row_dim, s.shape[0], s.ldm, s.m_guard) and inside(s.col_dim, s.shape[1], s.ldn, s.n_guard)

        staging = [s for s in kernel.body.iter() if not isinstance(s, (Load, Write)) and not one_page(s)]
        touched = {b for s in staging for b in (*s.external_reads(), *s.external_writes()) if b in split}
        if touched:
            raise NotImplementedError(
                f"paged buffer(s) {sorted(touched)} are staged by a stmt that takes their base address "
                f"(a TMA descriptor or a cp.async copy) — a paged build requires a schedule that reads them directly"
            )
        zeroed = sorted(names & {*_atomic_outputs(kernel), *(zp.dst for zp in kernel.body.iter_of_type(ZeroPrologue))})
        if zeroed:
            raise NotImplementedError(f"paged buffer(s) {zeroed} are zero-initialized per launch, which has no page table to clear")
    pair_tables = frozenset(n for n in kernel.inputs if is_f4_pair_table(match.graph.nodes.get(n)))
    graph_kernel = kernel
    kernel, slots = _slotted(kernel)
    tma_descs = _tma_descriptors(kernel)
    back = {slot: buffer for buffer, slot in slots.items()}
    tensors = {**kernel.inputs, **kernel.outputs}
    paged = tuple((slots.get(n, n), axis, page, whole) for n, axis, page, whole in paged)
    pair_tables = frozenset(slots.get(n, n) for n in pair_tables)
    # The input check of whatever generates this kernel's code: the body says every type and every conversion, every
    # access of a buffer that is one allocation holds one flat index, and no loop asks for unrolling.
    split_pages = [n for n, _, _, whole in paged if not whole]
    check_input(kernel.body, {name: dtype.name for name, dtype in buffer_dtypes(kernel, tensors).items()}, split_pages)
    # A cooperative tile fixes the per-CTA thread count (``coop · ∏block-cells``): one CTA
    # per output-cell group, ``blockDim = block_threads``, ``gridDim = N / block_threads``
    # (the decode groups ``block_threads`` consecutive cells per CTA). The scalar tier is one
    # thread per cell over the fixed ``BLOCK_SIZE`` block. A warp-specialized producer band
    # (``aux_threads``) widens ``blockDim`` only — the grid still covers the cells.
    cells = grid_stmt.block_threads
    if tile_is_static(grid_stmt):
        n = tile_n_elements(grid_stmt)
        grid = (((n + cells - 1) // cells,), (1,), (1,))
    else:
        # Symbolic grid (a dynamic free axis): ``ceil(∏extents / blockDim)`` CTAs, the symbolic
        # factor resolved from ``sym_values`` at launch (the ``Expression`` grid factor).
        grid = ((tile_n_dim(grid_stmt).ceil_div(cells).expression,), (1,), (1,))
    block = ((cells + grid_stmt.aux_threads,), (1,), (1,))
    # The launch's argument order is the kernel's own parameter list (buffers, then the TMA descriptors bound to the
    # launch-encoded ``CUtensorMap`` device arrays); the symbolic ``int`` args are tail-appended in ``_launch``. A
    # paged operand binds its page TABLE, not the buffer: the name in ``arg_order`` is what the launcher looks up in
    # ``arrays``, so the rename is the whole runtime change.
    interface = kernel_interface(kernel, tensors, runtime_args, {n: (axis, page, whole) for n, axis, page, whole in paged}, pair_tables)
    source, dependent_launch = ptx.compile_kernel(
        kernel,
        interface,
        compute_capability=ctx.compute_capability,
        fuse=precision_pin(CONTRACT_FMA),
        flush_to_zero=precision_pin(FLUSH_TO_ZERO),
        # A static grid of no more blocks than the card has multiprocessors is one block on each.
        single_wave=isinstance(grid[0][0], int) and grid[0][0] <= ctx.sm_count,
    )
    kernel = graph_kernel
    return CudaOp(
        kernel_source=source,
        kernel_name=name,
        arg_order=tuple(_unslotted(arg, back) for arg in interface.arg_order),
        grid=grid,
        block=block,
        smem_bytes=kernel.smem_bytes(),
        comment=name,
        runtime_args=runtime_args,
        serial=tuple((axis.name, axis.extent.as_static()) for axis in kernel.serial),
        # Buffers whose zero-init a predecessor carries (``005_delegate_zero_init``) drop off
        # the memset list; the prologue targets this kernel DOES carry are surfaced for the slab
        # planner (their live interval starts at THIS launch, not their own producer's).
        zero_outputs=tuple(b for b in _atomic_outputs(kernel) if b not in kernel.zero_delegated),
        zero_prologues=tuple(dict.fromkeys(zp.dst for zp in kernel.body.iter_of_type(ZeroPrologue))),
        tma_descriptors=tuple(replace(desc, src_buf=back.get(desc.src_buf, desc.src_buf)) for desc in tma_descs),
        own_buffers=tuple(sorted(_stored_and_loaded(kernel))),
        dependent_launch=dependent_launch,
    )


def _stored_and_loaded(kernel: KernelOp) -> set[str]:
    """The buffers ``kernel`` stores and loads again: a value it keeps, a state whose steps it runs itself."""
    stmts = tuple(kernel.body.iter())
    return {name for stmt in stmts for name in stmt.external_writes()} & {name for stmt in stmts for name in stmt.external_reads()}
