"""The contraction **atom** — one leaf multiply-accumulate the contraction tier tiles over.

An atom is the smallest cell a contraction tiles four
ways (GRID / UNIT / REGISTER / ATOM). Two kinds, one interface (``shape`` + :attr:`lanes`):

- :class:`AtomKind` — a tensor-core ``mma.sync`` cell: a fixed ``(m, n, k)`` shape, per-operand
  dtypes (``a``/``b`` the multiplicands — halves, 8-bit floats, or f32 values read as TF32 — and ``c`` the
  accumulator — f32, or f16 on the
  ``..._f16_f16`` variant that runs the full-rate HMMA pipe with a chunked f32 register promotion
  in the lowering), and ``lanes == 32`` (the warp that executes one mma cooperatively — its 32
  lanes hold the fixed PTX fragment layout). The Hopper ``wgmma`` cell is the same 16x8 warp
  cell whose PTX instruction four M-adjacent warps issue together (:attr:`AtomKind.is_wgmma`).
- :class:`ScalarAtom` — a plain scalar fma cell: ``(1, 1, 1)`` and ``lanes == 1`` (one thread). No
  operand-dtype spec — the scalar cell folds the carrier directly, dtypes resolved by the body.

The **unit** is the atom's parallel thread footprint (:attr:`lanes`): a warp (32) for mma, a single
thread (1) for scalar. So the warp tile and the scalar parallel thread-tile are the *same* tiling
level — a 2-D grid of units — differing only in ``lanes``. ``block_threads = units · lanes``.

``AtomKind`` rides on the ``atom`` field of :class:`~emmy.compiler.ir.schedule.Tile`;
the kernel-IR ``MmaSyncPtx`` / ``RegFragment`` / ``RegStore`` render off its logical ``shape``,
PTX ``instruction_shape``, fragment-register counts, and ``operand_dtype`` per role; the ``TILE`` codec names an mma atom
by its registry key
(:data:`ATOM_REGISTRY`). The cooperative-reduce combine (``WarpShuffle`` / ``TreeHalve``) needs no
atom spec — it works on arbitrary carried state with a derived mechanism — so it has no atom.

Kept dependency-free (dtypes only) so ``ir/tile`` and the kernel materializer import it;
``pipeline/knob.py`` deliberately does NOT import it (the atom's geometry reaches the
featurizer through the knob layer, not this module).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from emmy.compiler.dtype import BF16, F8E4M3, F8E5M2, F16, F32, DataType, F4E2M1x2
from emmy.emmy_ir import fragment_table

# Canonical dtype token → the PTX instruction's dtype field, where they differ. The mma wrapper
# names (``emmy_mma_m16n8k32_e4m3_f32``) and the atom-name convention both spell the PTX token.
_PTX_DTYPE: dict[str, str] = {"f8e4m3": "e4m3", "f8e5m2": "e5m2", "f4e2m1x2": "e2m1", "f32": "tf32"}


@functools.cache
def _fragment_registers(layout: str, role: str, dtype: str) -> int:
    """The registers a lane holds of one fragment — the length of its row of the lane-to-element table, which
    depends on nothing else, so it is asked of the table once."""
    return len(fragment_table(layout, role, dtype).registers)


@dataclass(frozen=True)
class AtomKind:
    """One tensor-core mma cell: a fixed ``(m, n, k)`` shape + per-operand dtypes.

    ``operand_dtypes`` maps each role (``"a"`` / ``"b"`` / ``"c"``) to its element dtype;
    ``a``/``b`` are the multiplicands (f16 or bf16), ``c`` the accumulator (f32, or f16 on the
    ``..._f16_f16`` full-rate variant). Frozen + hashable so
    it rides on a frozen ``Tile`` / ``Fold``. :attr:`lanes` is 32 — an mma is
    warp-cooperative (one warp executes a cell)."""

    name: str
    shape: tuple[int, int, int]
    operand_dtypes: tuple[tuple[str, DataType], ...]
    instruction_shape: tuple[int, int, int] | None = None
    fragment_layout: str = "m16n8k16"
    target_feature: str = "has_mma_m16n8k16"
    #: The atom's target has no ``cp.async``, so every staged operand — a copied one and the
    #: materialized peers of a compute fill alike — moves through the blocking vector copy.
    sync_copy_staging: bool = False
    #: The multiplicand token of an atom that is more than one instruction over its operands' dtype: the split
    #: TF32 cell is three products of one pair of f32 fragments. ``None`` for the dtype's own token.
    ab_token: str | None = None
    #: Whether a schedule takes the cell only where a row or a pin names it, never as the catalog's own offer: the
    #: reading a transposed raster has. No precision gate speaks for such a cell.
    row_only: bool = False

    def operand_dtype(self, role: str) -> DataType:
        """The element dtype of operand ``role`` (``"a"`` / ``"b"`` / ``"c"``)."""
        for r, dt in self.operand_dtypes:
            if r == role:
                return dt
        raise KeyError(f"atom {self.name!r} has no operand role {role!r}")

    def operand_bits(self, role: str) -> int:
        """The bits of one element of operand ``role``: the byte of a packed 4-bit pair (``f4e2m1x2``) holds two."""
        dtype = self.operand_dtype(role)
        return dtype.nbytes * 8 // (2 if dtype.name == "f4e2m1x2" else 1)

    def slab_dtype(self, role: str, stored: DataType | None) -> DataType:
        """The element dtype a slab of operand ``role`` holds for a buffer of ``stored`` elements: the operand's own,
        except that a one-byte value stays in its bytes, since the fragment loads convert each element. The Volta
        fragment loads read 16-bit slabs alone, so there the fill converts it."""
        own = self.operand_dtype(role)
        return stored if stored is not None and stored.nbytes == 1 and self.fragment_layout != "m8n8k4" else own

    def fragment_registers(self, role: str) -> int:
        """The registers a lane holds of the ``role`` fragment: its row of the lane-to-element table says
        (``emmy_ir.fragment_table``, the one rule a ``RegFragment`` counts by). A warp-group cell reads B
        through a shared-memory descriptor and holds none."""
        if self.is_wgmma and role == "b":
            return 0
        return _fragment_registers(self.fragment_layout, role, self.operand_dtype(role).name)

    @property
    def accumulator_registers_per_lane(self) -> int:
        """The C fragment's per-lane 32-bit register count."""
        return self.fragment_registers("c")

    def available_on(self, ctx) -> bool:
        """Whether the target Context selects this atom's instruction family."""
        return bool(getattr(ctx, self.target_feature))

    @property
    def ptx_shape(self) -> tuple[int, int, int]:
        """The instruction's PTX M/N/K shape; defaults to the logical warp-cell shape."""
        return self.shape if self.instruction_shape is None else self.instruction_shape

    @property
    def atom_m(self) -> int:
        return self.shape[0]

    @property
    def atom_n(self) -> int:
        return self.shape[1]

    @property
    def atom_k(self) -> int:
        return self.shape[2]

    @property
    def lanes(self) -> int:
        """The atom's parallel thread footprint — 32 (one warp executes an mma.sync cell)."""
        return 32

    @property
    def ab_dtype(self) -> str:
        """The shared multiplicand dtype token the ``MmaSyncPtx`` wrapper selects on
        (``emmy_mma_m16n8k16_{f16,bf16}_*`` / ``emmy_mma_m16n8k32_e4m3_*``) — the PTX
        instruction's dtype field, so the fp8 dtypes spell their PTX form (``e4m3``, not
        ``f8e4m3``), matching the atom-name convention below."""
        if self.ab_token is not None:
            return self.ab_token
        name = self.operand_dtype("a").name
        return _PTX_DTYPE.get(name, name)

    @property
    def sums_in_parts(self) -> bool:
        """Whether the unit's own sum is too short for a whole contraction, so the lowering ends it after a few steps
        of K and adds it to an f32 accumulator beside it: a sum kept in f16, and the FP8 ``wgmma``, which writes f32
        registers and keeps about 14 bits (DeepSeek-V3 technical report, section 3.3.2; a sum of 5,120 positive
        products came out 8.6% small on an H100)."""
        return self.operand_dtype("c").nbytes == 2 or (self.is_wgmma and self.operand_dtype("a").nbytes == 1)

    @property
    def sum_registers(self) -> int:
        """The registers a lane holds for the sum of one cell: its C fragment, and where the cell sums in parts the f32
        total beside it."""
        total = self.atom_m * self.atom_n // self.lanes if self.sums_in_parts else 0
        return self.fragment_registers("c") + total

    @property
    def c_to_a_repack(self) -> bool:
        """Whether this atom has a C→A register repack for the flash P→A handoff.

        The m16n8k16 layout is lane-aligned and converts two adjacent C fragments directly — the
        wgmma register-A form takes that same layout, so the warp-group cell repacks the same way.
        The Volta m8n8k4 layout selects each four-column A slice from its logical 16-column C
        fragment with warp shuffles. Neither needs a shared-memory round trip."""
        return self.shape == (16, 8, 16) or self.fragment_layout == "m8n8k4"

    @property
    def resident_operands(self) -> bool:
        """Whether a state held in accumulator fragments can be this atom's operands, so registers can keep a
        recurrence's state for it: every atom with the handoff above, and the TF32 cells. A TF32 operand is one
        accumulator's elements as they are, moved between lanes; its lanes do not line up with the accumulator's
        the way two halves do, which is why the chunk tier's handoff is not its."""
        return self.c_to_a_repack or self.operand_dtype("a") == F32

    @property
    def is_wgmma(self) -> bool:
        """Whether this is the Hopper warp-group cell: its PTX instruction spans four warps' rows."""
        return self.fragment_layout == "wgmma"

    @property
    def cells_per_instruction(self) -> int:
        """How many logical cells one PTX instruction covers along N — ``N / 8`` for a
        ``wgmma.m64nN`` cell, one for the warp-level families."""
        return self.ptx_shape[1] // self.atom_n if self.is_wgmma else 1


@dataclass(frozen=True)
class ScalarAtom:
    """The scalar fma leaf — one thread folds one output cell. The degenerate atom: a ``(1, 1,
    1)`` cell with ``lanes == 1``. No operand-dtype spec (the scalar body folds the carrier
    directly, dtypes resolved during lowering), so it carries only its identity. Selected when a
    contraction has no tensor-core ``Tile`` (the register-tile / per-cell tier)."""

    name: str = "scalar"
    shape: tuple[int, int, int] = (1, 1, 1)

    @property
    def atom_m(self) -> int:
        return 1

    @property
    def atom_n(self) -> int:
        return 1

    @property
    def atom_k(self) -> int:
        return 1

    @property
    def lanes(self) -> int:
        """The atom's parallel thread footprint — 1 (one thread folds a scalar cell)."""
        return 1


#: The singleton scalar atom — the register-tile / per-cell contraction leaf.
SCALAR_ATOM = ScalarAtom()

#: A contraction leaf atom — the tensor-core mma cell or the scalar fma cell. One interface
#: (``shape`` / ``atom_m`` / ``atom_n`` / ``atom_k`` / ``lanes``); the expansion's ``Unit`` is
#: selected by which kind.
Atom = AtomKind | ScalarAtom


#: The registered mma atoms, keyed by the bare name the ``TILE`` codec spells.
#: NAMING CONVENTION: ``mma_<shape>_<ab_dtype>_<acc_dtype>`` — the compressed form of the PTX /
#: CUTLASS ``D.A.B.C`` dtype order (``mma.sync...f32.f16.f16.f32`` / ``SM80_16x8x16_F32F16F16F32``),
#: since the s16816 family always has A ≡ B and D ≡ C; a future mixed atom would extend to the
#: full four-slot form. The f16-accumulate variant (``..._f16_f16``): on the consumer GeForce dies
#: f32-accumulate HMMA runs at HALF the f16-accumulate rate, so that atom keeps the mma chain at
#: full rate and the lowering periodically promote-adds the f16 partials into an f32 shadow
#: fragment (``FragmentPromote``), bounding the accumulation error to one K chunk. f16 only —
#: mma.sync has no bf16-accumulate form. Enumeration is gated (``F16_MMA_F32_ACC`` / ``FAST_MATH``).
#: The native fp8 atoms (``m16n8k32``, M3 of the FP8 plan): both multiplicands are raw f8 bytes
#: (4 per 32-bit fragment register), the accumulator f32. The bare PTX spelling
#: (``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``) compiles on sm_89 AND sm_120 —
#: probed 2026-08-06; the Blackwell ``.kind::f8f6f4`` qualifier is refused by ptxas on both — but
#: the instruction does not exist below sm_89 and its effective accumulation precision is
#: arch-dependent (reduced on sm_89), so enumeration is gated (``FP8_MMA`` / ``FAST_MATH``).
ATOM_REGISTRY: dict[str, AtomKind] = {
    # One Volta warp instruction performs four independent m8n8k4 operations. The fragment
    # loaders map them onto a 2x2 quadrant grid, so the scheduler tiles one logical 16x16x4 cell
    # while the inline PTX still spells m8n8k4. It is kept off sm_80+ to preserve the existing
    # m16n8k16 search space there, even though later assemblers continue accepting the old form.
    **{
        f"mma_m8n8k4_f16_{acc.name}": AtomKind(
            f"mma_m8n8k4_f16_{acc.name}",
            (16, 16, 4),
            (("a", F16), ("b", F16), ("c", acc)),
            instruction_shape=(8, 8, 4),
            fragment_layout="m8n8k4",
            target_feature="has_volta_mma",
            sync_copy_staging=True,
        )
        for acc in (F32, F16)
    },
    "mma_m16n8k16_f16_f32": AtomKind("mma_m16n8k16_f16_f32", (16, 8, 16), (("a", F16), ("b", F16), ("c", F32))),
    "mma_m16n8k16_bf16_f32": AtomKind(
        "mma_m16n8k16_bf16_f32",
        (16, 8, 16),
        (("a", BF16), ("b", BF16), ("c", F32)),
        target_feature="has_bf16_mma",
    ),
    "mma_m16n8k16_f16_f16": AtomKind("mma_m16n8k16_f16_f16", (16, 8, 16), (("a", F16), ("b", F16), ("c", F16))),
    # The Hopper warp-group cell. One ``wgmma.mma_async.m64nNk16`` is issued by four M-adjacent
    # warps together, and per warp its accumulator is the m16n8 C fragment repeated N/8 times
    # along N, register for register: the logical cell stays the m16n8k16 sub-cell and only
    # ``instruction_shape`` says how many of them one instruction spans
    # (``cells_per_instruction``), so the epilogue, the softmax row statistics and the P→A repack
    # keep the mma.sync lane maps and the drain groups cells per instruction. The register counts
    # are per logical cell (the ``wgmma`` rows of the lane-to-element table): A takes the m16n8k16 register
    # layout (or a descriptor), B always arrives through a shared-memory descriptor. sm_90 only —
    # the two Blackwell families have a different instruction or none (``has_wgmma``). Appended
    # after the ``mma.sync`` family so no option-0 pick moves.
    **{
        f"wgmma_m64n{n}k16_{ab}_f32": AtomKind(
            f"wgmma_m64n{n}k16_{ab}_f32",
            (16, 8, 16),
            (("a", dtype), ("b", dtype), ("c", F32)),
            instruction_shape=(64, n, 16),
            fragment_layout="wgmma",
            target_feature="has_wgmma",
        )
        # The widths between are offered where one of them fits the output to the card (``catalog.fitted_columns``).
        for widths in ((64, 128, 256), (96, 160, 224))
        for ab, dtype in (("f16", F16), ("bf16", BF16))
        for n in widths
    },
    "mma_m16n8k32_e4m3_f32": AtomKind(
        "mma_m16n8k32_e4m3_f32",
        (16, 8, 32),
        (("a", F8E4M3), ("b", F8E4M3), ("c", F32)),
        target_feature="has_fp8_mma",
    ),
    "mma_m16n8k32_e5m2_f32": AtomKind(
        "mma_m16n8k32_e5m2_f32",
        (16, 8, 32),
        (("a", F8E5M2), ("b", F8E5M2), ("c", F32)),
        target_feature="has_fp8_mma",
    ),
    # The warp-group cell of FP8 operands: 32 elements of K, the same 32 bytes a 16-bit cell folds, and the same
    # accumulator. The instruction has no transpose bit at this type, so a schedule takes it only where both operands
    # are stored along K, and its sum is short (``sums_in_parts``): the partial sums of 256 columns and their totals
    # are 256 registers, more than a thread has, so there is no cell that wide. Appended after the ``mma.sync`` FP8
    # cells so no option-0 pick moves.
    **{
        f"wgmma_m64n{n}k32_e4m3_f32": AtomKind(
            f"wgmma_m64n{n}k32_e4m3_f32",
            (16, 8, 32),
            (("a", F8E4M3), ("b", F8E4M3), ("c", F32)),
            instruction_shape=(64, n, 32),
            fragment_layout="wgmma",
            target_feature="has_wgmma",
        )
        for n in (64, 128)
    },
    # The block-scaled fp4 cell. Both multiplicands are PACKED e2m1 pairs, so ``k`` counts 64
    # values in 32 bytes a row, and the instruction applies one ue4m3 scale per 16 of them
    # itself — scales the fragment loaders supply as two extra registers, which is why this atom
    # cannot share the plain mma's three-operand call. Both operands must therefore reach it
    # already quantized; a f16 activation has to be encoded first. The accumulate is f32-only:
    # ptxas refuses an ``.f16 … .f16`` spelling of the block-scaled form (measured on sm_120a,
    # CUDA 12.9 — "Unexpected instruction types"), so the ``F16_MMA_F32_ACC`` precision knob has
    # no sibling of this atom to offer.
    "mma_m16n8k64_e2m1_f32": AtomKind(
        "mma_m16n8k64_e2m1_f32",
        (16, 8, 64),
        (("a", F4E2M1x2), ("b", F4E2M1x2), ("c", F32)),
        target_feature="has_block_scaled_f4_mma",
    ),
    # The TF32 cell: both multiplicands are f32 values, one to a 32-bit fragment register, which the instruction
    # reads at ten bits of mantissa over f32's whole exponent range (``mma.sync.aligned.m16n8k8.row.col.f32.tf32.
    # tf32.f32``, sm_80 and later). A register pair spans eight columns, so K is 8 where a pair of halves makes it
    # 16. The product of two f32 operands otherwise has no tensor-core cell and runs on the scalar tier. It trades
    # precision, so enumeration is gated (``TF32_MMA`` / ``FAST_MATH``). Appended last so no option-0 pick moves.
    "mma_m16n8k8_tf32_f32": AtomKind("mma_m16n8k8_tf32_f32", (16, 8, 8), (("a", F32), ("b", F32), ("c", F32))),
    # The split TF32 cell: the same fragments and the same instruction, three times a step. Each operand is its
    # TF32 rounding and what the rounding left, itself at TF32; the cell sums hi*lo + lo*hi + hi*hi for one step
    # from zero and adds that to the accumulator with a float add, since the instruction truncates as it
    # accumulates (Ootomo and Yokota, 2022). Its sums are as close to the exact one as the scalar tier's, so it
    # trades no precision a gate could speak for. It is three times the plain cell's instructions and has the plain
    # cell's features, so the priors cannot rank it: a row or a pin names it, the catalog does not offer it.
    "mma_m16n8k8_tf32x3_f32": AtomKind(
        "mma_m16n8k8_tf32x3_f32", (16, 8, 8), (("a", F32), ("b", F32), ("c", F32)), ab_token="tf32x3", row_only=True
    ),
}


def atoms_for(ab_dtype: DataType | None, *, acc: DataType = F32, ctx=None) -> tuple[str, ...]:
    """Every registered atom whose MULTIPLICAND dtype is ``ab_dtype`` and whose accumulator is
    ``acc``, in REGISTRY INSERTION ORDER — the schedule offers them in that order, so the first is
    its option-0 and reordering the registry would move a deployed pick.

    ``None`` (an operand whose dtype the caller could not read) yields ``()``, as does any dtype
    with no tensor-core cell: the warp tier simply does not apply."""
    if ab_dtype is None:
        return ()
    # Callers that only inspect the registry retain the established modern-atom view. The
    # scheduler always supplies its target Context explicitly.
    if ctx is None:
        from emmy.compiler.context import Context  # noqa: PLC0415

        ctx = Context(compute_capability=(12, 0))
    return tuple(
        name
        for name, atom in ATOM_REGISTRY.items()
        if atom.available_on(ctx)
        and atom.operand_dtype("a") == ab_dtype
        and atom.operand_dtype("b") == ab_dtype
        and atom.operand_dtype("c") == acc
    )


def wide_accumulate(atom: AtomKind) -> AtomKind:
    """The same cell with an f32 accumulator — ``atom`` itself unless it is a reduced-accumulate
    variant.

    The chunk tier runs its two mma chains at DIFFERENT accumulators: the expectation may take the
    reduced cell at the full consumer-die rate, since its chunk partial promotes into an f32
    carrier once per chunk, while the score feeds the softmax's running max and denominator, which
    stay f32 throughout. The registry supplies the matching f32 cell, including its accumulator
    register count and layout."""
    if atom.operand_dtype("c") == F32:
        return atom
    return next(
        sibling
        for sibling in ATOM_REGISTRY.values()
        if sibling.shape == atom.shape and sibling.operand_dtype("a") == atom.operand_dtype("a") and sibling.operand_dtype("c") == F32
    )


def atom_for(name: str) -> AtomKind:
    """The registered :class:`AtomKind` for its one canonical ``TILE`` codec name."""
    try:
        return ATOM_REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown atom kind {name!r} (have {sorted(ATOM_REGISTRY)})") from None


__all__ = ["ATOM_REGISTRY", "AtomKind", "atom_for", "wide_accumulate"]
