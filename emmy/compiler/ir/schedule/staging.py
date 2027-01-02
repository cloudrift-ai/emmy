r"""Operand-stage RESOLUTION — the sizing arithmetic behind the schedule's ``STAGE`` family.

Exactly three resolvers live here — :func:`resolve_warp_stage`, :func:`resolve_scalar_stage`,
:func:`resolve_fill_stage` — plus the compute fill's own node refusals. The classic scheduler
offers a staged transport only when it RESOLVES here, and the row carries the
resolved spelling, so the fork, the stamped knobs and the kernel agree. A resolver is not a
predicate and this is not a legality layer: for the shared-memory budget the legal answer is a
SIZE — the resolved ``bk_elems`` slab chunk and the deepest ring the budget affords — so each
returns a sized :class:`Stage` (or ``None`` for "this transport does not engage here"), and
handing back the largest legal stage is what keeps an over-budget row out of the fork instead of
failing at materialization.

The ``str | None`` functions beside the fill resolver (:func:`computed_operand_cover`,
:func:`computed_operand_copy_dtype`, with :func:`converting_a` naming their converting-A case)
are the NODE-dependent geometry of the move :func:`resolve_fill_stage` realizes — they sit here
because the fill is the move they filter, one statement each so the unpinned enumeration's drop
and a pin's raise share it. What deliberately does NOT live here: the transport/target rule
(MOVE×target — ``Stage.available_on``, filtered in the ``stage_moves`` catalog; the scheduler's
pin path reads its message through :func:`stage_target`) and the fragment-seam relation (including
the paired register bound), which lives in :class:`ClassicScheduleContext`. Nothing here ranks or
narrows for speed."""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.ir.address import BYTE_SLAB_PAD, copies_aligned, copy_width, divisible, gmem_axis_step, mul, pick_swizzle_atom
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Expression, Literal, Var, affine_form
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.schedule import ResolvedStage, Stage, Tile
from emmy.compiler.ir.schedule.packing import block_scaled_atom, packed_readings
from emmy.compiler.ir.schedule.views import cone_seam

# TMA hardware: every box dim must fall in 1..256, and the swizzle-split box caps the operand rank
# at 4 so it stays within the 5-dim limit.
_TMA_MAX_BOX = 256
_TMA_ALIGN = 16  # the NONE-swizzle box-copy rule: 16 B-aligned inner dim and inner global stride

# cp.async needs a >= 4 B contiguous chunk, so a 2 B/elem slab's inner dim must be even.
_CP_ASYNC_MIN_ELEMS = 2


def _decline(why: list[str] | None, reason: str) -> None:
    """Record a resolver's decline reason for a caller that will report it (a pinned candidate)."""
    if why is not None:
        why.append(reason)


def stage_target(stage: Stage, ctx) -> str | None:
    """Why ``stage`` names a copy instruction family ``ctx`` lacks (``None`` when it has it) — the
    PIN path's message for the rule :meth:`Stage.available_on` states once (the catalog is already
    filtered through it, so only a pin can reach a transport the target lacks)."""
    if stage.available_on(ctx):
        return None
    need = "cp.async requires sm_80 or newer" if stage.transport == "smem-async" else "TMA requires sm_90 or newer"
    return f"STAGE {stage.spell()}: {need}"


#: The deepest ring a SPLIT blocking copy can run. Its in-flight chunk rides REGISTERS — issued at
#: the top of the loop body and landed at the bottom of the same body — so exactly one chunk is ever
#: in flight, however many slots the codec asks for. A third slot would hold no extra chunk, only
#: idle smem, so the ring caps here the way it caps at the smem budget. Both resolvers apply it; the
#: staged K-loop skeleton asserts it (a split fill primes exactly one chunk, and two primes would
#: redeclare the same staging registers).
SPLIT_COPY_DEPTH = 2


def chunk_slab_dtype(tile: Tile, stage: Stage, inputs, name: str):
    """The element dtype a chunk-tier slab holds for the operand loaded from ``name`` (one not among
    ``inputs`` reads as the atom's own), or ``None`` when no slab takes it.

    An operand stored at the atom's B dtype stages verbatim on every transport. A 1-byte (fp8)
    operand under a 16-bit ``mma.sync`` cell stages as a RAW BYTE slab on cp.async, and its fragment
    reads convert per element, as its gmem-direct load does — the contraction tier's W8A16 reading,
    applied to an FP8 key-value cache. Its 16 B copies replace the one-byte gmem loads the direct
    read issues per element. The blocking copy and TMA keep the verbatim rule: the Volta drain
    gathers f16 slabs, and a descriptor read would take the bytes for 16-bit values."""
    atom = tile.atom.operand_dtype("b")
    stored = inputs[name].dtype if inputs and name in inputs else None
    if stored is None or stored == atom:
        return atom
    if stage.transport == "smem-async" and stored.nbytes == 1 and stored.logical_elems == 1 and atom.nbytes == 2 and not tile.atom.is_wgmma:
        return stored
    return None


def chunk_slab_pad(tile: Tile, stage: Stage, elem) -> int:
    """The row pad, in elements, of a chunk-tier slab: the Volta blocking copy's, or a byte slab's.

    The Volta drain gathers each lane's four halves at ``row · ldm``, one row per lane, and the
    chunk tier's slabs are 64 B or 256 B rows: unpadded, every row of a fragment starts on the same
    bank and one read serializes eight or sixteen ways. Sixteen bytes of pad keep the fill's 16 B
    vector stores aligned and spread the rows to a two-way conflict at worst. A byte slab
    (:func:`chunk_slab_dtype`) takes the contraction tier's ``BYTE_SLAB_PAD`` for the same reason:
    its byte gathers read no swizzled slab. The other copy slabs swizzle instead, and pad nothing."""
    if elem.nbytes == 1:
        return BYTE_SLAB_PAD
    return 8 if stage.transport == "smem" and tile.atom.sync_copy_staging else 0


def _clamp_depth(depth: int, slot_bytes: int, budget: int) -> int:
    """The deepest ring the smem ``budget`` affords at ``slot_bytes`` per ringed slot, never deeper
    than asked. Shared by the warp copy ring and the fill's B-slab ring; the scalar resolver
    instead honors the requested depth by SHRINKING its slab chunk (its budget rule is the chunk
    ladder's), so it does not end here."""
    return min(depth, budget // slot_bytes)


def _in_one_tile(expression: Expression, name: str, cells: int) -> Expression:
    """``expression`` as the ``cells`` cells of one tile of the axis ``name`` read it: a tile starts at a multiple of its
    width, so the quotient by a multiple of that width is one number in it, and the remainder is the coordinate less one
    number. ``w[64 * (n / 64) + n]``, every other block of 64 columns, moves by one along a tile of 64."""

    def fixed(node: Expression) -> Expression:
        op = node.operation
        if op is None or op.name not in ("divide", "floor_divide", "remainder") or node.operands[0] != Var(name):
            return node
        divisor = node.operands[1]
        if not isinstance(divisor, Literal) or divisor.dtype != "int" or divisor.value <= 0 or divisor.value % cells:
            return node
        start = Var(f"{name}__tile")
        return Var(name) - start if op.name == "remainder" else start

    return expression.rebuild(fixed)


def _tma_operand_box(load, axis: Axis, tile: int, k_name: str, order: tuple[str, str] | None = None) -> bool:
    """Whether the operand ``load`` reads has a TMA box over a chunk of K and the cells of ``axis`` its ``tile`` holds:
    the tile, or the whole axis where that is shorter (the one token of a decode step under a sixteen-row atom). The
    index is read inside one tile (:func:`_in_one_tile`)."""
    names = {axis.name, k_name}
    cells = min(tile, axis.extent.as_static()) if axis.extent.is_static else tile
    index = tuple(_in_one_tile(expression, axis.name, cells) for expression in load.index)
    if not 2 <= len(index) <= 4 or any(names & expression.free_vars() for expression in index[:-2]):
        return False
    # A box is a rectangle in the descriptor's coordinates, one tile coordinate per dim. A reshape
    # that splits a coordinate across dims, or packs both into one, has no such rectangle: the box
    # would copy the declared row pitch and deposit the wrong elements.
    # The rectangle holds every row and every column in it, so a coordinate moves one element a step: a box laid at every
    # other row (``x[2 * m, k]``) would copy the rows between them.
    for expression in index[-2:]:
        axes = expression.free_vars() & names
        form = affine_form(expression, axes) if axes else None
        if len(axes) > 1 or (axes and (form is None or any(step != 1 for step in form[1].values()))):
            return False
    physical = tuple(next(iter(axes)) for expression in index[-2:] if len(axes := expression.free_vars() & names) == 1)
    # A box deposits one gmem row per slab row. An operand that does not read its tile coordinate is one row
    # every cell of the tile shares, and a box of more rows would deposit the rows after it under the other cells.
    # The copies that address each slab cell (the blocking copy, cp.async) broadcast that row, and keep it. A tile
    # that holds one cell reads the one row the box starts at, whatever lies after it.
    if cells > 1 and axis.name not in physical:
        return False
    return order is None or len(physical) != 2 or set(physical) != names or physical == order


def swizzled_box(load, axis: Axis, tile: int, k_name: str, bk_elems: int, nbytes: int, inputs, *, atoms: bool = False) -> bool:
    """Whether the operand ``load`` reads has a TMA box (:func:`_tma_operand_box`) that starts where its copy into a
    swizzled slab can start, a slab ``ldmatrix`` reads. A box wider than a swizzle atom is copied as whole atoms
    (:func:`pick_swizzle_atom`), so it can only start at a multiple of an atom: a weight read from column 8 on
    (``w[k, n + 8]``) would be copied from column 0. The box starts at a tile and at a chunk, and the proof is of the
    inner coordinate there, whatever a slice, a program size or a mask adds to it. The buffer's own inner extent has to
    hold whole atoms too. The row coordinate is not divided and may be any.

    Only a slab of 16-bit elements is swizzled. With ``atoms`` the slab stacks its atoms as boxes of their own
    (``Operand.atoms``), each of which starts anywhere."""
    if not _tma_operand_box(load, axis, tile, k_name):
        return False
    read = load.index[-1].free_vars()
    if not read & {axis.name, k_name}:
        return True  # an inner dim no tile moves along is one element wide, and no box is wider than an atom there
    along_k = k_name in read
    inner = bk_elems if along_k else tile
    atom, _ = pick_swizzle_atom(inner, nbytes)
    if nbytes != 2 or atom >= inner or (atoms and not along_k):
        return True
    start = load.index[-1].substitute({axis.name: mul(Var(f"{axis.name}__tile"), tile), k_name: mul(Var(f"{k_name}__chunk"), bk_elems)})
    tensor = inputs.get(load.input) if inputs else None
    whole = tensor is None or (tensor.shape[-1].is_static and tensor.shape[-1].as_static() % atom == 0)
    return whole and divisible(start, atom)


def _warp_vector_copy(k_axis: Axis, tile_n: int, bk_elems: int, mask_n: bool, b_trans: bool, *, ragged: bool = False) -> bool:
    """Vector-copy staging: a STATIC, tile-divisible K, an even inner slab dim, and an unmasked N unless B is N-major
    (a transposed B, its slab rows the tile's N): a row past N clamps to the last one, as a masked M row does, and the
    store masks its column.

    ``ragged`` drops the K demand for a caller whose drain folds an overhanging chunk to nothing
    (:func:`_chunk_warp_stage` states the one such reading)."""
    if mask_n and not b_trans:
        return False
    if not ragged and (not k_axis.extent.is_static or k_axis.extent.as_static() % bk_elems):
        return False
    return bk_elems % _CP_ASYNC_MIN_ELEMS == 0 and (b_trans or tile_n % _CP_ASYNC_MIN_ELEMS == 0)


def vector_copies_aligned(copies, inputs) -> bool:
    """Whether every vector copy (cp.async or the blocking vector load) a stage makes starts on its own width in gmem.
    ``copies`` holds one ``(load, inner, row, nbytes, per)`` per copied slab: each copy moves :func:`copy_width`
    elements of the slab's ``row``-element rows along ``inner`` from where the load's index puts it, ``per`` ``inner``
    positions to a stored element (:func:`copies_aligned`), so a slice's offset or a row pitch off that grid would
    misalign it. A TMA box takes element coordinates and needs no such proof. With no ``inputs`` (a structural
    scheduler fixture) there is no layout to prove against, as :func:`computed_operand_copy_dtype` reads it; the
    lowering path always supplies them."""
    return not inputs or all(
        copies_aligned(load, inner, copy_width(row, nbytes), inputs, per=per) for load, inner, row, nbytes, per in copies
    )


def _contraction_copies(a, bs, tile: Tile, k_axis: Axis, bk_elems: int, b_trans: bool, nbytes: tuple[int, int]) -> tuple:
    """The copies a matmul stage makes of its stored ``a`` edge (``None`` when it is not copied) and ``bs`` edges, as
    :func:`vector_copies_aligned` reads them: A along K, B along K when transposed and along N otherwise. A computed
    edge is filled, not copied."""
    b_inner, b_row = (k_axis.name, bk_elems) if b_trans else (tile.n.axis.name, tile.n.tile)
    edges = (*(((a, k_axis.name, bk_elems, nbytes[0]),) if a is not None else ()), *((b, b_inner, b_row, nbytes[1]) for b in bs))
    return tuple((edge.as_slab().load, inner, row, width, 1) for edge, inner, row, width in edges if edge.as_slab() is not None)


def _warp_tma(
    k_axis: Axis, n_axis: Axis, tile_n: int, bk_elems: int, a_bytes: int, b_bytes: int, b_trans: bool, *, ragged: bool = False
) -> bool:
    """TMA staging: STATIC tile-divisible K, a static N, and 16 B-aligned inner dims — each operand's
    box inner dim and gmem inner stride at its OWN element width (a byte-staged fp8 B sizes at
    1 B). A transposed B boxes N-major, so N drops out of the alignment gate. N may end inside a tile
    either way: past it a box holds zeros or other columns of the weight (an N that is one block of its columns), and
    the store masks them. Nothing else reads them: a product under a reduction over N takes no transport of its own
    (``TileOp.nested_sites``).

    ``ragged`` is :func:`_warp_vector_copy`'s flag, and drops the same K demand — with it the
    spans K measures drop out of the alignment gate too, which is sound only where K is no inner
    dim of any staged operand (again :func:`_chunk_warp_stage`'s K-major reading)."""
    if not n_axis.extent.is_static:
        return False
    if not ragged and (not k_axis.extent.is_static or k_axis.extent.as_static() % bk_elems):
        return False
    n = n_axis.extent.as_static()
    inner = [bk_elems * a_bytes, *((bk_elems * b_bytes,) if b_trans else (tile_n * b_bytes, n * b_bytes))]
    if not ragged:
        k = k_axis.extent.as_static()
        inner += [k * a_bytes, *((k * b_bytes,) if b_trans else ())]
    return all(x % _TMA_ALIGN == 0 for x in inner)


# The packed byte-slab stage's fixed geometry. The drain decodes an N-major slab through the k16
# f16 B fragment map and reads one scale per 16 K elements, so the format's block, the atom's K
# step and this constant are all the same 16; a different block or atom keeps the generic reading.
# An fp8 byte (one element each) reads its scale once per atom step instead, so its block only has to hold
# whole atom steps and tile the chunk (or be tiled by it).
_PACKED_BLOCK = 16

#: The fragment dtypes the packed drain is spelled for. Both hold every e2m1 value exactly, so the
#: decode is a constant-table read in either; a wider or narrower operand has no such table.
_PACKED_FRAGMENT_DTYPES = ("f16", "bf16")


def chunk_key_stage(tile: Tile, stage: Stage, inputs, producer, producer_k, k_axis: Axis) -> tuple | None:
    """The chunk tier's SECOND streamed slab — its score's KEY — as ``(load, span, elem)``, or ``None``
    when the streamed value slabs alone; ``elem`` is the slab's element dtype (:func:`chunk_slab_dtype`).

    A chunk carrier reads TWO operands along its key axis: the score's key and the value it
    streams. Both are B-shaped slabs of ``bk_elems`` key rows, so this asks the value's own
    questions of the key at the KEY's spans — its rows the chunk's keys, its columns the score's
    WHOLE contraction span, which the chunk loop covers in one pass. That span must therefore be
    static, and it must be the key's gmem-contiguous dim so the fill's copy chunks run along it.

    ``None`` where the carrier has no nested score at all — the gathered ``softmax@V`` shape, whose
    A is a stored probability tile read at the fragment lane map — or where the key declines any of
    those questions; the value then stages alone. The SCORE fragments themselves never leave
    registers either way (the chunk's own C fragments repack into the expectation's A), which is
    why this stages the key rather than the score.

    One statement, two readers: :func:`_chunk_warp_stage` sizes the ring with it and the chunk
    tier's emission builds the slab off it, so the fork and the kernel agree on which operands are
    resident."""
    if producer is None or producer_k is None or not producer_k.extent.is_static:
        return None
    key = next((edge for edge in producer.operands if k_axis.name in edge.free_axes), None)
    slab = key.as_slab() if key is not None else None
    if slab is None or producer_k.name not in slab.load.index[-1].free_vars():
        return None  # the score's contraction span must be the key's gmem inner dim (the fill's chunk)
    elem = chunk_slab_dtype(tile, stage, inputs, slab.load.input)
    span = producer_k.extent.as_static()
    if elem is None or (elem.nbytes == 1 and span % 16):
        return None  # a byte slab copies 16 B chunks along the span
    nbytes = elem.nbytes
    bk_elems = tile.bk * tile.atom.atom_k
    # The key rows its slab by key and runs its copy chunks along the score's span, so a SYMBOLIC
    # key extent enters neither the chunk width nor the gmem row stride — the value's own
    # ragged-tail reading, at this operand's spans.
    ragged = not k_axis.extent.is_static
    copies = (
        _warp_vector_copy(k_axis, span, bk_elems, False, False, ragged=ragged)
        and vector_copies_aligned(((slab.load, producer_k.name, span, nbytes, 1),), inputs)
        if stage.transport == "smem-async" or (stage.transport == "smem" and tile.atom.sync_copy_staging)
        else (
            stage.transport == "smem-tma"
            and swizzled_box(slab.load, producer_k, span, k_axis.name, bk_elems, nbytes, inputs)
            and max(span, bk_elems) <= _TMA_MAX_BOX
            and _warp_tma(k_axis, producer_k, span, bk_elems, nbytes, nbytes, False, ragged=ragged)
        )
    )
    return (slab.load, span, elem) if copies else None


def _chunk_warp_stage(
    c: Fold, tile: Tile, stage: Stage, budget: int, inputs, k_axis: Axis, producer=None, producer_k=None
) -> ResolvedStage | None:
    """Resolve a ``Stage`` for a CHUNKED carrier — attention's flash tier.

    The ring holds the carrier's two STREAMED operands: the value it folds against, and the score's
    key when :func:`chunk_key_stage` says that one slabs too. Both stream along the carrier's own
    key axis at the chunk width ``Tile.bk`` already spells — which is why admitting a transport
    here adds no second spelling of that width. The score's own fragments are never copied: they
    repack in registers out of the chunk's C fragments, or, in the gathered shape, come off a
    stored tile at the fragment lane map.

    The eligibility gates are the generic arm's B half, asked of each operand that has a slab. An
    operand stored at another dtype than the atom's takes the slab :func:`chunk_slab_dtype` names
    for it — an FP8 cache a byte slab on cp.async, its 16 B rows padded — or declines.

    The synchronous ``smem`` transport is the Volta atom's blocking vector copy. It stages the same
    slabs, row-padded (:func:`chunk_slab_pad`) because the Volta drain has no swizzled read, and rings
    at most ``SPLIT_COPY_DEPTH`` slots through the register-staged split: the next chunk's key and
    value load into registers under this chunk's softmax (the Qwen3-0.6B s512 GQA attention on a
    V100, 78 -> 71 us). A SYMBOLIC key extent does NOT decline —
    see the ragged-tail reading below, which is what lets a serving-shaped attention kernel stage
    at all, though it keeps the single-buffer ring. On a STATIC extent depth is the ordinary budget
    clamp: the chunk loop carries the whole softmax between its fill and its drain, so a deeper ring
    prefetches the next chunk's key and value ACROSS that softmax, which is the longest overlap this
    tier has to offer.
    """
    atom, view, n = tile.atom, c.as_contraction(), tile.n
    slab = c.streamed.as_slab()
    if view is None or slab is None:
        return None
    elem = chunk_slab_dtype(tile, stage, inputs, slab.load.input)
    if elem is None:
        return None
    b_nbytes = elem.nbytes
    bk_elems = tile.bk * atom.atom_k
    if b_nbytes == 1 and (bk_elems if view.b_trans else n.tile) % 16:
        return None  # a byte slab copies 16 B chunks along its inner span
    # A SYMBOLIC key extent stages when the slab's gmem geometry never reads it. A K-MAJOR value —
    # the ordinary attention layout — rows the slab by key and runs its copy chunks along the head
    # dim, so the extent enters neither the chunk width nor the gmem row stride, and the last chunk
    # simply overhangs. Both ends of that tail are already disciplined: the fill clamps the
    # overhanging key row to the last valid one (a TMA box zero-fills instead), and the drain's
    # boundary mask has put those keys at the pivot identity, so they weigh exactly
    # zero and the duplicate value rows fold to nothing. A TRANSPOSED value strides its gmem rows
    # BY the key extent, so it keeps the static, chunk-divisible demand every staged operand makes.
    ragged = not k_axis.extent.is_static and not view.b_trans
    inner, row = (k_axis.name, bk_elems) if view.b_trans else (n.axis.name, n.tile)
    vector_copy_ok = _warp_vector_copy(k_axis, n.tile, bk_elems, n.mask, view.b_trans, ragged=ragged) and vector_copies_aligned(
        ((slab.load, inner, row, b_nbytes, 1),), inputs
    )
    tma_ok = (
        stage.transport == "smem-tma"
        and swizzled_box(slab.load, n.axis, n.tile, k_axis.name, bk_elems, b_nbytes, inputs)
        and max(n.tile, bk_elems) <= _TMA_MAX_BOX
        and _warp_tma(k_axis, n.axis, n.tile, bk_elems, b_nbytes, b_nbytes, view.b_trans, ragged=ragged)
    )
    cp_ok = stage.transport == "smem-async" and vector_copy_ok
    # Volta has no cp.async: its ``smem`` transport is the blocking vector copy, which moves the
    # same 16 B chunks, so it asks the same questions.
    sync_ok = stage.transport == "smem" and atom.sync_copy_staging and vector_copy_ok
    if not (tma_ok or cp_ok or sync_ok):
        return None
    pad = chunk_slab_pad(tile, stage, elem)
    b_rows, b_cols = (n.tile, bk_elems) if view.b_trans else (bk_elems, n.tile)
    slot_bytes = b_rows * (b_cols + pad) * b_nbytes
    key = chunk_key_stage(tile, stage, inputs, producer, producer_k, k_axis)
    if key is not None:
        _, span, key_elem = key
        slot_bytes += bk_elems * (span + chunk_slab_pad(tile, stage, key_elem)) * key_elem.nbytes
    if slot_bytes > budget:
        return None
    # A RAGGED stream keeps the single-buffer ring the tail discipline above was written for.
    # Measured: with a prefetch slot on top of it the kernel HANGS and poisons the CUDA context
    # (``test_masked_symbolic_accuracy[demoted_pv-*]`` and ``[computed_a_symbolic_k_warp-16]``, which
    # run this tier at a symbolic key length); at one slot it is correct. What the runtime chunk
    # count does to the prefetch's clamp is not diagnosed, so the depth is refused here rather than
    # offered and left to fail at the card.
    # The blocking copy rings through the register-staged split (``SPLIT_COPY_DEPTH`` slots): the next
    # chunk's key and value sit in registers across the softmax instead of in the copy engine.
    depth = 1 if ragged else _clamp_depth(stage.depth, slot_bytes, budget)
    if sync_ok:
        depth = min(depth, SPLIT_COPY_DEPTH)
    choice = replace(stage, depth=depth, reg_depth=min(stage.reg_depth, tile.bk))
    return ResolvedStage(choice, bk_elems=bk_elems)


def _packed_warp_stage(c: Fold, tile: Tile, stage: Stage, budget: int, packed, inputs, k_axis: Axis) -> ResolvedStage | None:
    """Resolve the PACKED byte-slab stage for a byte-slab k-block B — the NVFP4 weight cone, or a
    block-scaled fp8 weight.

    The scoped shape, which is what the fragment drain is written for: a copy transport (cp.async or
    TMA), an N-major byte-slab weight under an f16 or bf16 atom with a K step of 16, and an A
    already carrying the atom's dtype. A packed pair's block is that same 16; an fp8 byte's
    block holds whole atom steps and tiles the chunk or is tiled by it, so every drain step reads
    one scale. Everything outside it declines and stays on the generic computed-B reading, which
    computes the same values through the sync compute-fill.

    The sizing is the fp8 byte slab's rule restated in the weight's own units. One stored byte is
    ``per_byte`` K elements, so the bits row is ``bk_elems / per_byte`` BYTES plus the cp.async
    row pad, and it must be 16-divisible for the same reason the fp8 one is: the fill copies 16 B
    chunks and a chunk never straddles a row. The gmem rows those chunks stride are ``K /
    per_byte`` bytes, so that span is 16-divisible too. On top of the ring the budget carries one
    scale slab per channel, ``tile_n`` rows of one scale per block the chunk touches — single-buffer,
    because it is compute-filled and ringing a compute fill buys no overlap. A node folding several
    channels over one A (a gate/up edge over two packed weights) stages one bits slab and one
    scale slab per channel, and every rule below is asked of each channel. A packed pair's scale slab
    holds the atom's element width; an fp8 byte's holds f32, the dtype its scale multiplies
    the decoded value in before the round to the fragment.
    """
    atom = tile.atom
    if stage.transport not in ("smem-async", "smem-tma"):
        return None  # the sync compute fill has nothing to copy under, and split cuts a group this fold has one of
    if atom.atom_k != _PACKED_BLOCK or atom.fragment_layout != "m16n8k16":
        return None
    bk_elems = tile.bk * atom.atom_k
    if packed.per_byte == 2 and packed.block != _PACKED_BLOCK:
        return None
    if packed.block % atom.atom_k or (packed.block % bk_elems and bk_elems % packed.block):
        return None
    a_dtype, b_dtype = atom.operand_dtype("a"), atom.operand_dtype("b")
    if a_dtype != b_dtype or a_dtype.name not in _PACKED_FRAGMENT_DTYPES:
        return None  # the drain has one value table and one scale multiply, both at the operand dtype
    # One bits slab and one scale slab PER CHANNEL: a gate/up edge stages two weights beside its
    # one A. Every channel is asked the same layout questions, since all ride one slab geometry.
    channels = packed.channels
    per_byte = packed.per_byte
    for channel in channels:
        bits = inputs.get(channel.bits.input) if channel.bits is not None else None
        if bits is None:
            return None
        if bits.dtype.nbytes != 1 or bits.dtype.logical_elems != per_byte or len(bits.shape) != 2 or len(channel.bits.index) != 2:
            return None
        if k_axis.name not in channel.bits.index[-1].free_vars():
            return None  # a K-strided packed weight is not the N-major layout the drain reads
    if c.operands[0].as_slab() is not None:
        a_tensor = inputs.get(c.operands[0].as_slab().load.input)
        if a_tensor is None or a_tensor.dtype != a_dtype:
            return None
    # A COMPUTED A has no gmem tensor to match: it evaluates into its slab at the atom's operand
    # dtype, converting on the store, which is the compute fill's own contract.

    if not k_axis.extent.is_static:
        return None
    k = k_axis.extent.as_static()
    if tile.n.mask or k % bk_elems or (bk_elems // per_byte) % 16 or (k // per_byte) % 16:
        return None
    # A TMA box deposits DENSE, so the byte rows carry no pad — the same split the fp8 byte slab
    # makes. Its extra demands are the hardware's: every box dim within the 256 limit, and a
    # 16 B-aligned inner span and gmem row stride per operand at its OWN width. The byte side is
    # already 16-divisible by the rule above; A's is ``bk_elems`` and ``k`` at two bytes each.
    pad = 0 if stage.transport == "smem-tma" else BYTE_SLAB_PAD
    bits = tuple((channel.bits, k_axis.name, bk_elems // per_byte, 1, per_byte) for channel in channels)
    a_copy = _contraction_copies(c.operands[0], (), tile, k_axis, bk_elems, False, (a_dtype.nbytes, 1))
    if stage.transport == "smem-async" and not vector_copies_aligned((*a_copy, *bits), inputs):
        return None
    if stage.transport == "smem-tma":
        a_slab = c.operands[0].as_slab()
        if a_slab is not None and not swizzled_box(a_slab.load, tile.m.axis, tile.m.tile, k_axis.name, bk_elems, a_dtype.nbytes, inputs):
            return None  # a box of A rows needs rows in A's gmem tensor: a width-1 product reads a bare vector
        if max(tile.m.tile, tile.n.tile, bk_elems, bk_elems // per_byte) > _TMA_MAX_BOX:
            return None
        if (bk_elems * a_dtype.nbytes) % _TMA_ALIGN or (k * a_dtype.nbytes) % _TMA_ALIGN:
            return None
    slot_bytes = tile.m.tile * bk_elems * a_dtype.nbytes + len(channels) * tile.n.tile * (bk_elems // per_byte + pad)
    scale_bytes = len(channels) * tile.n.tile * packed.scale_cols(bk_elems) * (b_dtype.nbytes if per_byte == 2 else 4)
    if scale_bytes + slot_bytes > budget:
        return None
    depth = _clamp_depth(stage.depth, slot_bytes, budget - scale_bytes)
    choice = replace(stage, depth=depth, reg_depth=min(stage.reg_depth, tile.bk))
    return ResolvedStage(choice, bk_elems=bk_elems)


def _row_major_k_inner(tensor, load, k_name: str) -> bool:
    """Whether a staged operand is ROW-MAJOR with the contraction axis innermost — the layout the
    byte gathers walk, asked without pinning a rank. Only the inner dimension contributes to
    the row stride; the number of rows can be a runtime extent.

    A layer program and a weight constant carry the same operand at different ranks: a weight is
    ``[N, K/2]``, while an activation keeps its batch axis and its block axis as degenerate dims
    (``[1, M, K/2]``, ``[1, M, K/16, 1]``). Neither affects the address — a unit extent contributes
    no stride — so both are dropped before asking the one question that matters."""
    dims, idx = list(tensor.shape), list(load.index or ())
    if len(dims) != len(idx):
        return False
    while len(dims) > 2 and dims[-1].is_static and dims[-1].as_static() == 1 and not idx[-1].free_vars():
        dims.pop()
        idx.pop()
    while len(dims) > 2 and dims[0].is_static and dims[0].as_static() == 1:
        dims.pop(0)
        idx.pop(0)
    return len(dims) == 2 and dims[-1].is_static and k_name in idx[-1].free_vars()


def _block_scaled_warp_stage(c: Fold, tile: Tile, stage: Stage, budget: int, pair, inputs, k_axis: Axis) -> ResolvedStage | None:
    """Resolve the FOUR-SLAB stage of a block-scaled packed pair — the native fp4 cell.

    The simplest staging in the tier, because no SCALE is computed: the packed byte-slab stage next
    door compute-fills its scale slab, while here the instruction takes the stored e4m3 byte itself,
    so that fill has nothing left to evaluate. Both sides' scales and every stored side's codes are
    therefore verbatim copies. The one slab still filled is an activation whose codes this very
    matmul computes — its quantize fused in, leaving no buffer to copy from. The weight side is
    always stored, which is what the ``pair.b`` check below requires of every channel.

    The scoped shape: a copy transport, a k64 cell over 16-element blocks, both code operands
    canonically laid out with k innermost, and a static k the tile divides.

    Sizing restates the byte-slab rule in the format's units, twice per side. A codes row is
    ``bk_elems / 2`` bytes and a scales row ``bk_elems / block``; each copy moves 16 B chunks and
    a chunk never straddles a row, so both spans — and the gmem rows they stride, ``k / 2`` and
    ``k / block`` — must be 16-divisible. That is what bounds the tile from below: at block 16 a
    scales row needs ``bk_elems`` to be a multiple of 256, so the narrow-k tiles decline here and
    keep the generic reading. The ring holds every slab of every channel: the A pair, and one
    codes and one scales slab per weight.

    TMA copies the same slabs as boxes, one descriptor per stored buffer. The same 16 B rules are
    the box's own (inner span and gmem row stride), and every box dim must fit the hardware's 256
    limit. A box writes its rows unpadded, so they carry no cp.async pad; every slot is then a multiple
    of 128 B (8-row multiples of 16 B rows), which keeps each slot's destination aligned. Each slot
    also takes one 8-byte mbarrier. TMA has no way to evaluate an activation's encode, so a matmul
    that computes its own A codes declines it and keeps cp.async beside its compute fill.
    """
    atom = tile.atom
    tma = stage.transport == "smem-tma"
    if stage.transport != "smem-async" and not tma:
        return None
    if tma and pair.a.bits is None:
        return None
    if atom.atom_k != 64 or pair.block != _PACKED_BLOCK or atom.operand_dtype("a") != atom.operand_dtype("b"):
        return None
    # A unit N copies the sole complete row into every padded column; stores mask those columns.
    # Other masked N extents stay outside the packed slab's supported geometry.
    unit_n = not tma and tile.n.axis.extent.is_static and tile.n.axis.extent.as_static() == 1
    if not k_axis.extent.is_static or (tile.n.mask and not unit_n):
        return None
    if tma and not tile.m.axis.extent.is_static:
        return None  # runtime rows use cp.async's whole-row clamp, not a TMA box
    if any(op.bits is None for op in pair.b):
        return None  # only the ACTIVATION side's codes are ever computed here; a weight is stored
    k, bk_elems, block = k_axis.extent.as_static(), tile.bk * atom.atom_k, pair.block
    # Every channel's weight rides the SAME N tile and the same column geometry, so each one is
    # sized on its own terms and any refusal declines the whole node.
    for side, tile_side, atom_dim in ((pair.a, tile.m, 0), *((op, tile.n, 1) for op in pair.b)):
        scale = inputs.get(side.scale.input)
        if scale is None or not _row_major_k_inner(scale, side.scale, k_axis.name):
            return None
        if side.bits is not None:
            # STORED codes copy verbatim, so their gmem layout has to be the one the byte gathers
            # walk. COMPUTED codes have no gmem tensor at all — the fill writes the slab — so
            # there is nothing to lay out and the 16 B chunk rule below applies to the copied
            # slabs only.
            bits = inputs.get(side.bits.input)
            if bits is None or bits.dtype != atom.operand_dtype("a") or not _row_major_k_inner(bits, side.bits, k_axis.name):
                return None
            if (k // 2) % 16:
                return None
        if tile_side.tile % atom.shape[atom_dim]:
            return None
    if k % bk_elems or (bk_elems // 2) % 16 or (bk_elems // block) % 16 or (k // block) % 16:
        return None
    if tma and max(tile.m.tile, tile.n.tile, bk_elems // 2) > _TMA_MAX_BOX:
        return None
    codes = tuple((side.bits, k_axis.name, bk_elems // 2, 1, 2) for side in (pair.a, *pair.b) if side.bits is not None)
    scales = tuple((side.scale, k_axis.name, bk_elems // block, 1, block) for side in (pair.a, *pair.b))
    if not tma and not vector_copies_aligned((*codes, *scales), inputs):
        return None
    pad = 0 if tma else BYTE_SLAB_PAD
    rows = (tile.m.tile, *(tile.n.tile for _ in pair.b))
    slot_bytes = sum(r * (bk_elems // 2 + pad) + r * (bk_elems // block + pad) for r in rows) + (8 if tma else 0)
    if slot_bytes > budget:
        return None
    choice = replace(stage, depth=_clamp_depth(stage.depth, slot_bytes, budget), reg_depth=min(stage.reg_depth, tile.bk))
    return ResolvedStage(choice, bk_elems=bk_elems)


def resolve_warp_stage(
    c: Fold,
    tile: Tile,
    stage: Stage,
    budget: int,
    inputs=None,
    *,
    readings: tuple | None = None,
    k_axis: Axis,
    producer=None,
    producer_k=None,
) -> ResolvedStage | None:
    """Resolve an operand ``Stage`` against the warp (mma) contraction ``c`` — synchronous copy,
    cp.async, TMA, or gmem-direct (``None``). The resolved stage carries ``bk_elems``, ``depth``
    clamped so the ring's slots fit ``budget``, and ``reg_depth`` clamped to ``bk``. A tile whose
    single depth-1 slot already exceeds ``budget`` DECLINES — unlike the scalar resolver it cannot
    shrink the slab.

    ``inputs`` (the per-buffer tensors) gates operand dtypes: the copy transports byte-copy into
    slabs sized at each operand's element width, so a slab is byte-copied verbatim and the drain
    reads exactly the bytes the fill deposited. Two dtype forms resolve: an operand traced AT the
    atom's operand dtype (the 16-bit family — ldmatrix drain), and a 1-byte (fp8-stored) operand —
    a B under a 16-bit atom stages as a RAW BYTE slab drained by the cooperative convert gather
    (W8A16), and the fp8 (k32) atoms stage both operands as byte slabs drained by the byte repack.
    Any other mismatch DECLINES and keeps the warp tier gmem-direct, whose fragment load converts
    per element. A byte slab's fill runs 16 B chunks and its cp.async row pad is 16 B
    (``ir.address.BYTE_SLAB_PAD``; none under a ``wgmma`` atom, whose descriptor reads swizzled rows of 128 B), so
    its inner span — and, canonical-B, the gmem row stride N — must be 16-divisible.

    A PACKED-PAIR B (an NVFP4 weight's decode cone) is the one COMPUTED edge that resolves here,
    through :func:`_packed_warp_stage`: its bits copy verbatim like any byte slab, and the block
    scales the cone would otherwise recompute per element ride a small compute-filled slab beside
    them. Every other computed edge declines — a copy transport cannot evaluate a producer cone —
    and takes :func:`resolve_fill_stage` instead."""
    # Which cell is being resolved decides which reading applies, so the pair question is asked
    # only for the atom that consumes a pair. Both operands packed under a 16-BIT atom is still
    # the single-sided shape: that drain decodes each operand into 16-bit fragments, which is
    # correct — just not what the native cell does.
    # ``readings`` is the caller's memo of the two packed questions, both pure functions of the
    # node. Recomputing them here costs a backward cone per side PER CANDIDATE, and a warp site
    # has hundreds; the prescan asks once and hands the answer down (``_SiteFacts.packed``).
    single, pair = readings if readings is not None else packed_readings((c,), inputs)[id(c)]
    if pair is not None and block_scaled_atom(tile.atom):
        return _block_scaled_warp_stage(c, tile, stage, budget, pair, inputs, k_axis)
    if single is not None:
        return _packed_warp_stage(c, tile, stage, budget, single, inputs, k_axis)
    if c.chunked():
        return _chunk_warp_stage(c, tile, stage, budget, inputs, k_axis, producer, producer_k)
    atom = tile.atom
    sync_copy = stage.transport == "smem" and atom.sync_copy_staging
    bk_elems = tile.bk * atom.atom_k
    m, n = tile.m, tile.n
    a_nbytes, b_nbytes = atom.operand_dtype("a").nbytes, atom.operand_dtype("b").nbytes
    # The node's B edges — one per fold channel. A gate/up node shares its A across two weights,
    # so every rule below is asked of EACH B and the slot is sized for all of them; the
    # single-channel form is the one-element case of the same walk.
    b_edges = tuple(edge for _, edge in c.bilinear_channels())
    if inputs:
        # Every channel shares ONE slab geometry and one ``b`` element width, so channels whose
        # weights are stored at different widths have no single slot size and decline here rather
        # than sizing the slab off whichever edge the walk reached first.
        widths = {t.dtype for b in b_edges if (t := inputs.get(b.as_slab().load.input) if b.as_slab() is not None else None) is not None}
        if len(widths) > 1:
            return None
        for edge, role in ((c.operands[0], "a"), *((b, "b") for b in b_edges)):
            t = inputs.get(edge.as_slab().load.input) if edge.as_slab() is not None else None
            if t is None or t.dtype == atom.operand_dtype(role):
                continue
            if sync_copy:
                return None  # the Volta shared gather consumes f16 slabs; synchronous copies do not convert
            if role == "b" and t.dtype.nbytes == 1 and t.dtype.logical_elems == 1 and b_nbytes == 2:
                b_nbytes = 1  # fp8-B under a 16-bit atom: byte slab, convert at the drain
                continue
            if (
                t.dtype.nbytes == 4
                and atom.operand_dtype(role).nbytes == 2
                and not atom.is_wgmma
                and atom.fragment_layout != "m8n8k4"
            ):
                # f32 operand under a 16-bit atom: f32 slab, convert at the gather drain —
                # ``ldmatrix`` has no f32 form, so the drain gathers the slab element by element
                # and converts each one (the same staged path the fp8 byte slab takes; the
                # typing pass names both element types and the code generator emits the convert).
                # ``wgmma`` and Volta ``m8n8k4`` are excluded: neither has a converting f32 drain.
                if role == "a":
                    a_nbytes = 4
                else:
                    b_nbytes = 4
                continue
            # A packed-pair byte (f4e2m1x2) is NOT an fp8 byte: one stored element is two
            # logical K elements, so the fp8 slab geometry would halve K. No slab takes it.
            return None
    for eb, inner, row_axis in (
        (a_nbytes, bk_elems, None),
        (b_nbytes, bk_elems if c.as_contraction().b_trans else n.tile, None if c.as_contraction().b_trans else n.axis),
    ):
        if eb != 1:
            continue
        if inner % 16:
            return None  # byte slab: 16 B chunks + the 16 B row pad need a 16-divisible inner span
        if row_axis is not None and (not row_axis.extent.is_static or row_axis.extent.as_static() % 16):
            return None  # canonical byte B: the 16 B gmem chunks stride rows of N bytes
    rank_ok = (
        c.operands[0].as_slab() is not None
        and all(b.as_slab() is not None for b in b_edges)  # a descriptor needs a gmem address on EVERY edge
        and swizzled_box(c.operands[0].as_slab().load, m.axis, m.tile, k_axis.name, bk_elems, a_nbytes, inputs)
        and all(
            swizzled_box(b.as_slab().load, n.axis, n.tile, k_axis.name, bk_elems, b_nbytes, inputs, atoms=atom.is_wgmma) for b in b_edges
        )
    )
    box_ok = max(m.tile, n.tile, bk_elems) <= _TMA_MAX_BOX
    tma_ok = (
        stage.transport == "smem-tma"
        and rank_ok
        and box_ok
        and _warp_tma(k_axis, n.axis, n.tile, bk_elems, a_nbytes, b_nbytes, c.as_contraction().b_trans)
    )
    copies = _contraction_copies(c.operands[0], b_edges, tile, k_axis, bk_elems, c.as_contraction().b_trans, (a_nbytes, b_nbytes))
    vector_copy_ok = _warp_vector_copy(k_axis, n.tile, bk_elems, n.mask, c.as_contraction().b_trans) and vector_copies_aligned(
        copies, inputs
    )
    cp_ok = stage.transport == "smem-async" and vector_copy_ok
    sync_ok = sync_copy and vector_copy_ok
    if not (tma_ok or cp_ok or sync_ok):
        return None
    pad_a, pad_b = (BYTE_SLAB_PAD if eb == 1 and cp_ok and not atom.is_wgmma else 0 for eb in (a_nbytes, b_nbytes))
    b_rows, b_cols = (n.tile, bk_elems + pad_b) if c.as_contraction().b_trans else (bk_elems, n.tile + pad_b)
    slot_bytes = m.tile * (bk_elems + pad_a) * a_nbytes + len(b_edges) * b_rows * b_cols * b_nbytes
    if slot_bytes > budget:
        return None
    depth = _clamp_depth(stage.depth, slot_bytes, budget)
    if sync_ok:
        depth = min(depth, SPLIT_COPY_DEPTH)
    # A ``wgmma`` whose sum ends with its chunk waits for the chunk's group before it adds it: none stays in flight.
    reg_depth = 1 if atom.is_wgmma and atom.sums_in_parts else min(stage.reg_depth, tile.bk)
    choice = replace(stage, depth=depth, reg_depth=reg_depth)
    return ResolvedStage(choice, bk_elems=bk_elems)


def scalar_slab_pads(bk: int, a_bytes: int, b_bytes: int, b_trans: bool, transport: str) -> tuple[int, int]:
    """Keep vector copies aligned while spreading scalar row reads across shared-memory banks.

    A dense 128-byte row pitch aliases every row at one bank. A 16-byte pad spreads the
    row owners across eight bank quartets. TMA deposits dense boxes and keeps no padding.
    """
    return tuple(
        16 // width if rows and transport != "smem-tma" and bk * width % 128 == 0 else 0
        for rows, width in ((True, a_bytes), (b_trans, b_bytes))
    )


def scalar_slab_elems(c: Fold, inputs) -> tuple:
    """The scalar slabs' own dtypes, with one dtype shared by the streamed B channels."""
    from emmy.compiler.ir.tile.ops import edge_dtypes  # noqa: PLC0415 — tile.ops reads this package

    a = edge_dtypes(c.operands[0], inputs)[-1]
    bs = {edge_dtypes(edge, inputs)[edge.exposes.index(value)] for _, edge, value in c.channel_operands()}
    return (a, next(iter(bs))) if a is not None and len(bs) == 1 and None not in bs else ()


def resolve_scalar_stage(
    c: Fold, tile: Tile, stage: Stage, inputs, budget: int, k_axis: Axis, axes: tuple = (), *, seam: tuple | None = None
) -> ResolvedStage | None:
    """Resolve an operand ``Stage`` against the scalar register-tile contraction ``c``, or ``None``
    (gmem-direct). The slab K-chunk ``bk_elems`` is DERIVED to fit ``depth`` operand slots in the
    smem ``budget`` (the largest offered chunk dividing K) — not codec-spelled, so no schema change;
    when no chunk fits at the requested depth the depth steps down, single-buffer last."""
    channels = c.bilinear_channels()
    if (
        stage.transport not in ("smem", "smem-tma", "smem-async")
        or not k_axis.extent.is_static
        or c.twist is not None
        or not c.tiles_whole()
    ):
        return None
    # A K-major masked-N fill can clamp a chunk-start column into a row-crossing address.
    # N-major B copies complete contiguous K chunks and clamps only its row.
    b_trans = c.as_contraction().b_trans
    copied = tuple(copied_b(c, edge, inputs) for _, edge in channels)
    computes = c.operands[0].as_slab() is None or not all(copied)
    if computes and (stage.transport != "smem" or stage.depth != 1):
        return None
    if tile.n.mask and any(copied) and not b_trans:
        return None
    elems = scalar_slab_elems(c, inputs)
    if not elems or any(dt.nbytes < 2 for dt in elems):
        return None
    # The fill copies A's rows in chunks along K, so K must be A's gmem inner dim. A transposed A
    # strides its columns instead, and a chunk copy there issues misaligned addresses and hangs.
    a = c.operands[0].as_slab()
    if a is not None and k_axis.name not in a.load.index[-1].free_vars():
        return None
    # A staged operand is shared along the other output coordinate. Cell-varying cones
    # retain the direct tier, which evaluates them separately for each register cell.
    if tile.n.axis.name in c.operands[0].free_axes or any(tile.m.axis.name in edge.free_axes for _, edge in channels):
        return None
    # The scalar tier loads its slabs element by element, so none is swizzled and a box may start anywhere.
    if stage.transport == "smem-tma" and not (
        _tma_operand_box(a.load, tile.m.axis, tile.m.tile, k_axis.name, (tile.m.axis.name, k_axis.name))
        and _tma_operand_box(
            c.streamed.as_slab().load,
            tile.n.axis,
            tile.n.tile,
            k_axis.name,
            (tile.n.axis.name, k_axis.name) if b_trans else (k_axis.name, tile.n.axis.name),
        )
    ):
        return None
    # Staging needs the CTA to BE one (tile_m x tile_n) output tile (the cooperative fill / drain
    # contract). A register-only tile launches the scalar default block over unrelated cells.
    if tile.launch_threads is None:
        return None
    if stage.transport == "smem-tma" and max(tile.m.tile, tile.n.tile) > _TMA_MAX_BOX:
        return None
    k = k_axis.extent.as_static()
    elem_bytes, b_bytes = (dt.nbytes for dt in elems)
    # Every staged transport needs 16 B-aligned inner global strides.
    n_ext = tile.n.axis.extent
    if (
        not n_ext.is_static
        or (a is not None and (k * elem_bytes) % _TMA_ALIGN)
        or (any(copied) and ((k if b_trans else n_ext.as_static()) * b_bytes) % _TMA_ALIGN)
    ):
        return None
    stored_b = tuple(edge for (_, edge), copy in zip(channels, copied, strict=True) if copy)

    def aligned(bk):  # a TMA box takes element coordinates; the copies need their own width's grid
        return stage.transport == "smem-tma" or vector_copies_aligned(
            _contraction_copies(c.operands[0], stored_b, tile, k_axis, bk, b_trans, (elem_bytes, b_bytes)), inputs
        )

    _, _, stats, chunk = (seam if seam is not None else cone_seam(c.operands[0], k_axis.name, axes)) if a is None else ((), (), (), ())
    stat_bytes = (len(stats) + (len(chunk[1]) if chunk else 0)) * tile.m.tile * 4
    # A scalar tile always copies with the blocking load/store, so its ``smem`` ring splits too.
    requested = min(stage.depth, SPLIT_COPY_DEPTH) if stage.transport == "smem" else stage.depth
    depth, bk_elems = max(1, requested), 0
    while depth >= 1:

        def fits(bk, slots):
            pa, pb = scalar_slab_pads(bk, elem_bytes, b_bytes, b_trans, stage.transport)
            size = (
                tile.m.tile * (bk + pa) * elem_bytes
                + sum(tile.n.tile * (bk + pb) if b_trans and copy else bk * tile.n.tile for copy in copied) * b_bytes
            )
            return slots * size + stat_bytes <= budget and (not chunk or chunk[2] % bk == 0)

        bk_elems = next((v for v in (128, 64, 32, 16, 8, 4) if k % v == 0 and fits(v, depth) and aligned(v)), 0)
        if bk_elems >= 4:
            break
        depth -= 1
    if bk_elems < 4:
        return None
    return ResolvedStage(replace(stage, depth=depth, reg_depth=1), bk_elems=bk_elems)


# ---- the smem compute fill --------------------------------------------------------------------- #


def converting_a(node: Fold, atom, inputs) -> bool:
    """Whether the ``a`` edge is a MATERIALIZED load whose dtype the atom cannot bind directly —
    the CONVERTING smem compute fill's case (an erased ``.float()`` cast ahead of an f16
    projection): the synchronous fill evaluates the load per slab cell and the typed slab store
    performs the conversion. A byte transport moves raw bits and cannot, so such an edge takes the
    fill or nothing. A byte load rides the same fill and stays a byte slab where the fragment loads
    convert it (``AtomKind.slab_dtype``); ``wgmma`` has no such loads, so it refuses such an A. ``False``
    for computed edges (the fill's native case), matching dtypes, and packed codes."""
    if node.operands[0].as_slab() is None or not inputs:
        return False
    if atom.operand_dtype("a").nbytes < 2:
        return False
    t = inputs.get(node.operands[0].as_slab().load.input)
    return t is not None and t.dtype.logical_elems == 1 and t.dtype != atom.operand_dtype("a")


def b_slab_dtype(edge: Fold, atom, inputs):
    """The element dtype the slab of a stored B holds under ``atom`` (``AtomKind.slab_dtype``)."""
    tensor = inputs.get(edge.as_slab().load.input) if inputs and edge.as_slab() is not None else None
    return atom.slab_dtype("b", None if tensor is None else tensor.dtype)


def converting_b(c: Fold, atom, inputs) -> tuple[bool, ...]:
    """For each B edge, whether it is a stored one whose slab holds another dtype than its buffer, so that no byte copy
    fills it: the B side of :func:`converting_a`."""
    tensors = [inputs.get(edge.as_slab().load.input) if inputs and edge.as_slab() is not None else None for edge in c.operands[1:]]
    return tuple(t is not None and t.dtype.logical_elems == 1 and t.dtype != atom.slab_dtype("b", t.dtype) for t in tensors)


def copied_b(c: Fold, edge: Fold, inputs, dtype=None) -> bool:
    """Whether a stored B moves into its slab byte for byte. It needs a gather when neither matrix coordinate has
    unit element stride, and, ``dtype`` being the element its slab holds (:func:`b_slab_dtype`), a typed store when the
    buffer holds another dtype: the B side of :func:`converting_a`."""
    slab = edge.as_slab()
    if slab is None:
        return False
    stored = inputs.get(slab.load.input) if inputs and dtype is not None and dtype.nbytes >= 2 else None
    if stored is not None and stored.dtype.logical_elems == 1 and stored.dtype != dtype:
        return False
    view = c.as_contraction()
    steps = [gmem_axis_step(slab.load, axis, inputs) for axis in (view.axis, *view.right_axes)]
    return any(step is not None and step[0] == 1 for step in steps)


def computed_operand_cover(c: Fold, tile: Tile, *, converting: bool = False, k_axis: Axis, inputs=None) -> str | None:
    """Geometry required by a smem compute-filled contraction operand.

    A copied N-contiguous B cannot clamp a partial inner row element-by-element, so N must be
    exact. A transposed B copies along K and safely clamps whole N rows, just as a copied A clamps
    whole M rows. Computed B's own per-cell fill clamps N before evaluating the generic producer cone.

    A SYMBOLIC K rides the fill's own K mask: the cone's reads clamp in-bounds and every slab lane
    whose k index reaches past the runtime extent stores the fold identity 0 (the bilinear reading
    pins ⊕ = add, so a zero A contributes nothing and the drain may read the whole chunk
    unconditionally). What that mask cannot cover is a BYTE-COPIED peer whose slab row is K-MAJOR —
    a materialized A, and a transposed B, both stage K as the slab's contiguous inner dim, so their
    cp.async chunk runs ALONG K and a clamped chunk START still copies past the extent. Those keep
    the refusal; a converting materialized A does not, since it rides the fill as a cone.

    ``k_axis`` overrides the stored axis for a derived unit-marker contraction whose enclosing
    Fold owns the actual K sweep."""
    if not k_axis.extent.is_static:
        if c.operands[0].as_slab() is not None and not converting:
            return (
                "a materialized A stages K-major (K is the slab's contiguous row), so its cp.async "
                "chunk runs along K and cannot clamp a symbolic K's partial tail; the masked fill "
                "covers a COMPUTED (or converting) A only"
            )
        if c.as_contraction().b_trans:
            return (
                "a transposed B stages N-major (K contiguous), so its cp.async chunk runs along K "
                "and cannot clamp a symbolic K's partial tail; pin a canonical B layout"
            )
    materialized_b = [copied_b(c, edge, inputs, b_slab_dtype(edge, tile.atom, inputs)) for edge in c.operands[1:]]
    if any(materialized_b) and not all(materialized_b):
        return "the smem compute fill requires homogeneous B channels; mixed computed/materialized B layouts stay on the demoted reading"
    if tile.n.mask and any(materialized_b) and not c.as_contraction().b_trans:
        return (
            f"a smem compute fill with an N-contiguous materialized B needs a TILE whose N width exactly covers "
            f"the static output columns (N={tile.n.axis.extent}; copied inner-row chunks cannot "
            f"clamp individual N cells); pick a dividing tile."
        )
    return None


def computed_operand_copy_dtype(c: Fold, tile: Tile, inputs, *, converting: bool = False) -> str | None:
    """Every BYTE-COPIED edge of a compute-filled contraction must already have the atom dtype.

    The ``smem`` stage evaluates computed (and converting) operands into their typed shared-memory
    slabs, but it *copies* every materialized peer byte-for-byte.  A copied f32 edge therefore
    cannot feed an f16 ``ldmatrix`` fragment merely because another edge is filled. Filled edges
    are exempt because their slab store performs the normal typed conversion — ``converting``
    marks a materialized ``a`` that rides the converting fill rather than the copy, and a stored ``b`` of another
    dtype rides it too (:func:`copied_b`)."""
    for edge, role in ((c.operands[0], "a"), *((edge, "b") for edge in c.operands[1:])):
        filled_b = role == "b" and not copied_b(c, edge, inputs, b_slab_dtype(edge, tile.atom, inputs))
        if edge.as_slab() is None or (role == "a" and converting) or filled_b:
            continue
        tensor = inputs.get(edge.as_slab().load.input) if inputs else None
        # Structural scheduler fixtures intentionally do not carry Tensor metadata. Absence is not
        # evidence of an unsafe byte copy; the concrete lowering path always supplies inputs and
        # is where a known mismatch must be rejected.
        if tensor is None:
            continue
        want = tile.atom.operand_dtype(role)
        if tensor.dtype == want:
            continue
        return (
            f"smem compute fill: materialized {role.upper()} edge {edge.as_slab().load.input!r} is {tensor.dtype}, but "
            f"atom {tile.atom.name} copies it into a {want} slab without conversion"
        )
    return None


def fill_chunk_refusal(tile: Tile, k_axis: Axis) -> str | None:
    """Why the compute fill cannot chunk K under ``tile`` whatever its transport, or ``None``: the staged
    driver unrolls WHOLE K chunks — the same rule the copy transports state on their own."""
    bk_elems = tile.bk * tile.atom.atom_k
    if k_axis.extent.is_static and k_axis.extent.as_static() % bk_elems:
        return (
            f"the smem compute fill unrolls whole K chunks, but its {bk_elems}-element chunk "
            f"does not divide the contraction K={k_axis.extent.as_static()}"
        )
    return None


def _fill_slabs(c: Fold, tile: Tile, budget: int, *, inputs, seam, k_axis: Axis, producer, producer_k, axes) -> tuple | str:
    """The compute fill's slabs under ``tile`` at depth one — what its transport does not change — or why
    the fill has none: ``(bk_elems, a_nbytes, b_nbytes, a_copied, sync_bytes, async_bytes, producer_bytes)``."""
    atom = tile.atom
    if atom.operand_dtype("a").nbytes < 2:
        # fp8 atoms: the compute fill's slab store + ldmatrix drain are 16-bit-only
        return f"the smem compute fill is 16-bit-only, but this atom's a operand is {atom.operand_dtype('a').nbytes}-byte"
    bk_elems = tile.bk * atom.atom_k
    a_converts = converting_a(c, atom, inputs)
    if refusal := fill_chunk_refusal(tile, k_axis) or computed_operand_cover(c, tile, converting=a_converts, k_axis=k_axis, inputs=inputs):
        return refusal
    a_nbytes = atom.operand_dtype("a").nbytes
    b_nbytes = atom.operand_dtype("b").nbytes
    _, _, stats, chunk = (
        seam if seam is not None else cone_seam(c.operands[0], k_axis.name, axes) if c.operands[0].as_slab() is None else ((), (), (), ())
    )
    if chunk and chunk[2] % bk_elems:
        # The chunk statistic is evaluated once per staged chunk, which is only its value when the
        # chunk sits inside one K group.
        return f"the fill's per-chunk statistic spans {chunk[2]}-element K groups, which a {bk_elems}-element chunk does not tile"
    a_bytes = tile.m.tile * bk_elems * a_nbytes
    stat_bytes = (len(stats) + (len(chunk[1]) if chunk else 0)) * tile.m.tile * 4
    sync_bytes = stat_bytes
    async_bytes = 0
    # A materialized A whose dtype the atom cannot bind rides the CONVERTING synchronous fill —
    # per-cell load + typed slab store — never the byte copy (which cannot convert).
    a_copied = c.operands[0].as_slab() is not None and not a_converts
    if a_copied:
        async_bytes += a_bytes
    else:
        sync_bytes += a_bytes
    for ch in c.operands[1:]:
        if copied_b(c, ch, inputs, b_slab_dtype(ch, atom, inputs)):
            async_bytes += tile.n.tile * bk_elems * b_nbytes
        else:
            sync_bytes += tile.n.tile * bk_elems * b_nbytes
    # A scheduled contraction producer contributes its own streamed and invariant operand slabs.
    # They do not ring: the streamed slab dies inside the block and the invariant slab does not
    # advance. Reserve both from the producer interface supplied by the scheduler.
    producer_extent = (
        producer_k.extent.as_static() if producer is not None and producer_k is not None and producer_k.extent.is_static else 0
    )
    producer_bytes = producer_extent * (bk_elems * b_nbytes + tile.m.tile * a_nbytes)
    if sync_bytes + async_bytes + producer_bytes > budget:
        return f"the smem compute fill's slabs need {sync_bytes + async_bytes + producer_bytes} B, over the {budget} B smem budget"
    return bk_elems, a_nbytes, b_nbytes, a_copied, sync_bytes, async_bytes, producer_bytes


def fill_slab_refusal(c: Fold, tile: Tile, budget: int, **kwargs) -> str | None:
    """Why the compute fill cannot stage ``c`` under ``tile`` whatever its transport, or ``None``."""
    slabs = _fill_slabs(c, tile, budget, **kwargs)
    return slabs if isinstance(slabs, str) else None


def resolve_fill_stage(
    c: Fold,
    tile: Tile,
    budget: int,
    want: Stage,
    *,
    inputs=None,
    why: list[str] | None = None,
    seam: tuple | None = None,
    k_axis: Axis,
    producer: Fold | None = None,
    producer_k: Axis | None = None,
    axes: tuple = (),
) -> ResolvedStage | None:
    """The compute-fill :class:`Stage` for a computed-operand warp contraction under ``tile`` —
    MANDATORY for this form (the gmem-direct mma leaf refuses a computed A, and the byte-copy /
    cp.async / TMA transports move bytes and cannot evaluate a producer cone), so it has no
    gmem-direct ``""`` sibling. A ``STAGE`` pin (``want``) chooses the depth and how the stored
    peers move: ``smem`` copies them with cp.async (the blocking copy where there is none),
    ``smem-tma`` with TMA box copies, and then also the ``/p2`` register double buffer. The
    computed slabs are always the fill's. ``None`` when the slabs exceed ``budget``: one A slab,
    one B slab per channel, and one fp32 row per bridged statistic
    (:func:`~emmy.compiler.ir.pure.fold.cone_seam`'s ``stats`` and its per-chunk ``chunk`` stats —
    the same node boundary the materializer fills through).

    ``want.depth >= 2`` is the asymmetric B-only prefetch ring: only the copied slabs ring
    (their copies for chunk ``i+d-1`` fly under chunk ``i``'s compute fill and drain), while the
    compute-filled A slab and the stat rows stay single-buffer — ringing a compute fill buys no
    overlap, it runs on the drain's own threads. Both depths are fork siblings, measured per shape.

    TMA asks of the copied slabs what :func:`resolve_warp_stage` asks of every slab it boxes, and
    needs at least one copied slab: a stage whose every slab is computed has nothing to copy.

    ``k_axis`` is the contraction's K with its extent (the enclosing Fold's when the contraction
    is a derived singleton marker), ``producer_k`` the nested producer's; ``axes`` is the kernel's
    axis table for the seam's lowering. ``why`` collects the decline reason when the tier refuses,
    so a PINNED caller reports the gate it actually hit."""
    atom = tile.atom
    cones = c.operands[0].as_slab() is None or any(b.as_slab() is None for _, b in c.bilinear_channels())
    computes = cones or converting_a(c, atom, inputs) or any(converting_b(c, atom, inputs))
    if want.depth >= 2 and atom.sync_copy_staging and computes:
        # With no cp.async the ring's B copies are blocking copies, and on sm_70 the depth-2 ring
        # returned silently wrong answers on nine of sixteen measured warp grids and fragments,
        # every one of them correct at depth 1. That is the ring under a COMPUTE fill, whose
        # deposit runs on the drain's own threads; a node whose operands are all materialized
        # reaches this tier only because it folds several channels, and then the transport is the
        # ordinary blocking-copy ring the single-channel tiers already stage (``SPLIT_COPY_DEPTH``).
        _decline(why, "the smem compute fill's B prefetch ring needs cp.async; this atom stages with blocking copies")
        return None
    want_depth = min(want.depth, SPLIT_COPY_DEPTH) if atom.sync_copy_staging else want.depth
    slabs = _fill_slabs(c, tile, budget, inputs=inputs, seam=seam, k_axis=k_axis, producer=producer, producer_k=producer_k, axes=axes)
    if isinstance(slabs, str):
        _decline(why, slabs)
        return None
    bk_elems, a_nbytes, b_nbytes, a_copied, sync_bytes, async_bytes, producer_bytes = slabs
    if want.transport == "smem-tma":
        m, n, b_trans = tile.m, tile.n, c.as_contraction().b_trans
        if not async_bytes:
            _decline(why, "every slab of this contraction is computed, so a TMA stage has nothing to copy")
            return None
        boxed = [(c.operands[0], m, a_nbytes)] if a_copied else []
        boxed += [(edge, n, b_nbytes) for edge in c.operands[1:] if copied_b(c, edge, inputs, b_slab_dtype(edge, atom, inputs))]
        if not (
            all(
                swizzled_box(edge.as_slab().load, side.axis, side.tile, k_axis.name, bk_elems, nbytes, inputs, atoms=atom.is_wgmma)
                for edge, side, nbytes in boxed
            )
            and max(m.tile, n.tile, bk_elems) <= _TMA_MAX_BOX
            and _warp_tma(k_axis, n.axis, n.tile, bk_elems, a_nbytes, b_nbytes, b_trans)
        ):
            _decline(
                why,
                "a copied slab has no valid TMA box: it needs static, tile-divisible K and N, 16 B-aligned rows and a start on "
                "a swizzle atom",
            )
            return None
    elif not vector_copies_aligned(
        _contraction_copies(
            c.operands[0] if a_copied else None,
            tuple(edge for edge in c.operands[1:] if copied_b(c, edge, inputs, b_slab_dtype(edge, atom, inputs))),
            tile,
            k_axis,
            bk_elems,
            c.as_contraction().b_trans,
            (a_nbytes, b_nbytes),
        ),
        inputs,
    ):
        _decline(why, "a copied slab's vector copies would start off their own width in gmem (a slice's offset or a row stride)")
        return None
    fixed = sync_bytes + producer_bytes
    # Only the asynchronous peer slabs ring (the compute-filled slab and stat rows stay
    # single-buffer), so the clamp budgets the ringed slot against what the fixed slabs leave.
    depth = _clamp_depth(want_depth, async_bytes, budget - fixed) if async_bytes else 1
    computed = [] if a_copied else [c.operands[0].exposes[-1]]
    computed.extend(edge.exposes[-1] for edge in c.operands[1:] if not copied_b(c, edge, inputs, b_slab_dtype(edge, atom, inputs)))
    choice = replace(want, depth=depth, reg_depth=min(want.reg_depth, tile.bk))
    return ResolvedStage(choice, smem=tuple(computed), bk_elems=bk_elems)


__all__ = [
    "chunk_key_stage",
    "chunk_slab_pad",
    "computed_operand_copy_dtype",
    "computed_operand_cover",
    "converting_a",
    "resolve_fill_stage",
    "resolve_scalar_stage",
    "resolve_warp_stage",
    "stage_target",
    "vector_copies_aligned",
]
