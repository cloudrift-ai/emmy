"""The scalar register tile reads a CELL-varying operand once per cell, not once per row / column.

The tile's reuse — one A read per register row, one B read per column — holds for a gmem ``Load``
edge, which indexes its own axes only. A COMPUTED edge may read the OTHER output axis: the qwen3-0.6b
layer-0 o_proj arrives as ``out[m, n] = Σ_k B[n, k] · A[m, k, n]``, its A cone broadcast over n. Read
once per row, that A is both the wrong value for every column past the first and a reference to a
coordinate nothing binds — the kernel decodes only the ``_b`` / ``_u`` split vars, so the per-copy
rename suffixed the surviving axis name and nvcc rejected the kernel (``identifier "a1__ar9" is
undefined``, 10 errors, one per register row, sm_89).

The emission is exercised the way ``_factor._bind``'s output-tiled arm makes it — the atom's
``reduce_codegen`` + ``store_sink`` sealed through ``grid_tile`` — so the assertions read the same
``Tile`` the CUDA backend renders, without needing a GPU.
"""

from __future__ import annotations

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.schedule import Tile
from emmy.compiler.ir.stmt import Assign, Body, Load, Statement, parse_body
from emmy.compiler.pipeline.passes.lowering.kernel._atom import reduce_codegen, store_sink
from emmy.compiler.pipeline.passes.lowering.kernel._tiling import atomize, grid_tile, register_tile, unit_tile
from tests.compiler.terms import contraction, projection

_M, _N, _K = Axis("m", 8), Axis("n", 8), Axis("k", 4)
_PLAN = Tile(units=(2, 2), regs=(2, 2))  # a scalar 2×2 thread tile of 2×2 register cells


def _a_load() -> Load:
    """The ordinary A edge — indexed by its own ``(m, k)``, so it is shared down the register row."""
    [load] = parse_body("a = load A[m, k]")
    return load


def _b_load() -> Load:
    """The ordinary B edge, ``k``-major — a ``k``-last slab beside a computed edge would be read as
    the pair's A by formation, and these pin what the A side of the tile does with a computed A."""
    [load] = parse_body("b = load B[k, n]")
    return load


def _cone(name: str, buf: str, index: str) -> Fold:
    """A computed operand edge (an inline producer cone) whose load carries ``index`` — the o_proj
    shape's broadcast A when ``index`` mentions n."""
    return projection((), parse_body(f"{name}_l = load {buf}[{index}]\n{name} = multiply({name}_l, {name}_l)"))


def _tile(a, b, *channels):
    """The scalar contraction ``a ⊗ b`` bound to the grid — the ``Tile`` and its ``(m, n)`` sides."""
    c = contraction(_K, a, (b, "acc"), *channels)
    plan = _PLAN.at(_M, _N)
    mn = plan.mn
    state, reduce_region = reduce_codegen(c, plan, k_axis=_K, axes=(_M, _N, _K))
    epilogue = parse_body("\n".join(f"out{i}[m, n] = {acc}" for i, acc in enumerate(c.combine.results)))
    return grid_tile(
        unit_tile(register_tile(atomize(plan.atom.shape[:2]), mn), mn),
        mn=mn,
        block_threads=plan.launch_threads,
        lanes=plan.atom.lanes,
        state_decls=state,
        reduce_region=reduce_region,
        store=store_sink(c, plan, epilogue, k_axis=_K, axes=(_M, _N, _K)),
    ), mn


def _unbound(tile) -> set[str]:
    """The names the tile body reads without defining them or binding them as an axis. Anything left
    is an identifier the rendered kernel would not define."""
    body = Body(tile.body)
    reads = {v for s in body.iter() for v in (*s.deps(), *(fv for e in s.expressions() for fv in e.free_vars()))}
    defined = {n for s in body.iter() for n in s.defines()}
    return reads - defined - set(body.axis_names) - {a.name for a in tile.axes}


def _loads_of(tile, buf: str) -> tuple[Statement, ...]:
    return tuple(s for s in Body(tile.body).loads if s.input == buf)


def _muls(tile) -> list[Statement]:
    return [s for s in Body(tile.body).iter() if isinstance(s, Assign) and s.name.startswith("acc__v")]


def _factors(tile) -> set[frozenset[str]]:
    """The operand pair each cell's product reads. A SET per product: the tier replicates the term's
    own step, so the order the two factors are spelled in is the term's, not the tier's."""
    return {frozenset(operand.name for operand in s.value.operands) for s in _muls(tile)}


def _cells(mn) -> list[tuple[int, int]]:
    return [(i, j) for i in range(mn[0].reg) for j in range(mn[1].reg)]


def test_a_operand_varying_along_n_is_read_per_cell() -> None:
    """The reproducer. A's cone reads n, so each register cell gets its own copy, σ-bound to BOTH
    coordinates — no axis name survives free, and each cell's multiply reads its own value."""
    tile, mn = _tile(_cone("a", "A", "m, k, n"), _b_load())
    assert _unbound(tile) == set()
    assert len(_loads_of(tile, "A")) == len(_cells(mn))
    assert _factors(tile) == {frozenset((f"a__ar{i}_{j}", f"b__bc{j}")) for i, j in _cells(mn)}


def test_b_operand_varying_along_m_is_read_per_cell() -> None:
    """The mirror hazard on the B side — a computed B whose cone reads m cannot be shared across the
    column either."""
    tile, mn = _tile(_a_load(), _cone("b", "B", "n, k, m"))
    assert _unbound(tile) == set()
    assert len(_loads_of(tile, "B")) == len(_cells(mn))
    assert _factors(tile) == {frozenset((f"a__ar{i}", f"b__bc{i}_{j}")) for i, j in _cells(mn)}


def test_computed_a_shared_along_n_is_read_once_per_register_row() -> None:
    """The f32 fallback's useful case: A is computed but independent of n, so the scalar tile
    evaluates it once per register row and every column contracts with that same value."""
    tile, mn = _tile(_cone("a", "A", "m, k"), _b_load())
    assert _unbound(tile) == set()
    assert len(_loads_of(tile, "A")) == mn[0].reg
    assert _factors(tile) == {frozenset((f"a__ar{i}", f"b__bc{j}")) for i, j in _cells(mn)}


def test_materialized_operands_keep_the_row_and_column_reuse() -> None:
    """The common matmul emission is untouched: one A read per register row, one B read per column —
    the arithmetic-intensity reuse the register tile exists for."""
    tile, mn = _tile(_a_load(), _b_load())
    assert _unbound(tile) == set()
    assert len(_loads_of(tile, "A")) == mn[0].reg
    assert len(_loads_of(tile, "B")) == mn[1].reg
    assert _factors(tile) == {frozenset((f"a__ar{i}", f"b__bc{j}")) for i, j in _cells(mn)}


def test_two_product_channels_reuse_a_rows_and_b_columns() -> None:
    tile, mn = _tile(_a_load(), _b_load(), (_cone("b2", "B2", "n, k"), "acc2"))
    assert _unbound(tile) == set()
    assert len(_loads_of(tile, "A")) == mn[0].reg
    assert len(_loads_of(tile, "B")) == len(_loads_of(tile, "B2")) == mn[1].reg
    products = [stmt for stmt in tile.body.iter() if isinstance(stmt, Assign) and stmt.name.startswith("acc2__v")]
    assert {frozenset(o.name for o in stmt.value.operands) for stmt in products} == {
        frozenset((f"a__ar{i}", f"b2__bc{j}")) for i, j in _cells(mn)
    }


def test_a_cell_varying_operand_cannot_share_a_staged_slab() -> None:
    from emmy.compiler.dtype import F32  # noqa: PLC0415
    from emmy.compiler.ir.schedule import Stage  # noqa: PLC0415
    from emmy.compiler.ir.schedule.staging import resolve_scalar_stage  # noqa: PLC0415
    from emmy.compiler.tensor import Tensor  # noqa: PLC0415

    a = _cone("a", "A", "m, k, n")
    c = contraction(_K, a, (_b_load(), "acc"))
    inputs = {"A": Tensor("A", (8, 4, 8), dtype=F32), "B": Tensor("B", (4, 8), dtype=F32)}
    assert resolve_scalar_stage(c, _PLAN.at(_M, _N), Stage(depth=1, transport="smem"), inputs, 48 * 1024, _K) is None


def test_a_tma_box_needs_an_operand_that_reads_its_tile_axis() -> None:
    """A TMA box deposits one gmem row per slab row. An operand that does not read its tile axis is one row every
    cell of the tile shares, so a box of more rows would deposit the rows after it under the other cells: the kernel
    of a walk over rows reads the keys of the row its step takes, whatever row a thread stores, and under a
    sixteen-by-eight work split every thread but the first row's read a later key. The copies that address each slab
    cell broadcast the row, and keep the operand."""
    from emmy.compiler.dtype import F32  # noqa: PLC0415
    from emmy.compiler.ir.schedule import Stage  # noqa: PLC0415
    from emmy.compiler.ir.schedule.staging import resolve_scalar_stage  # noqa: PLC0415
    from emmy.compiler.tensor import Tensor  # noqa: PLC0415

    m, n, k = Axis("m", 64), Axis("n", 64), Axis("k", 16)
    inputs = {"A": Tensor("A", (64, 16), dtype=F32), "B": Tensor("B", (16, 64), dtype=F32)}
    [own], [shared] = parse_body("a = load A[m, k]"), parse_body("a = load A[3, k]")

    def resolves(a: Load, units: tuple[int, int], transport: str) -> bool:
        c = contraction(k, a, (_b_load(), "acc"))
        plan = Tile(units=units, regs=(1, 1)).at(m, n)
        return resolve_scalar_stage(c, plan, Stage(depth=1, transport=transport), inputs, 48 * 1024, k) is not None

    assert resolves(own, (16, 8), "smem-tma")
    assert not resolves(shared, (16, 8), "smem-tma")
    assert resolves(shared, (16, 8), "smem-async") and resolves(shared, (16, 8), "smem")
    # One cell of the tile axis a block: the box is the one row.
    assert resolves(shared, (1, 64), "smem-tma")
