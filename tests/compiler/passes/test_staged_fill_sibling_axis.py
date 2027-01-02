"""The staged fill's gmem σ binds a residual reference to the operand's SIBLING output axis.

A staged operand slab is CTA-shared across the other output axis (B across the m rows, A across the n
columns), so its gmem address must be sibling-invariant in VALUE — but the sibling var can still appear
SYNTACTICALLY, through a flat-index reshape residue: a merged / reshaped projection weight's row index
arrives as ``((m·1024 + n) / 128 % 8) · 128 + (m·1024 + n) % 128``, where the ``m`` contribution is a
multiple of every modulus and folds away. After the tile split the kernel decodes only the ``m_b`` /
``m_u`` split vars, never the bare axis name, so a fill σ that substitutes only its OWN tile axis + K
emitted the unsplit name — nvcc: ``identifier "a0" is undefined`` (the qwen3-8b v_proj ``d1/smem``
greedy pick on sm_80). The fill and TMA box-origin σ now bind the sibling to its block base
(``m_b · tile_m`` — always in-bounds), under which a value-dead residue evaluates unchanged.

A packed weight's block-scale slab carries the same obligation through a second route. Its cells are
COMPUTED — the fill evaluates the decode cone that combines the e4m3 block codes with the weight's
per-tensor scale — and a placement cut can materialize that scale into its own workspace, indexed by
the consuming kernel's outer free axes. The cone then reads ``ws[m]``, and at M=1 the m side is the
elided unit row the matvec recovers, so the leak spelled ``identifier "_um" is undefined`` (nvfp4
Qwen3-8B's M=1 v_proj on sm_120, which degraded every single-token decode to the 32-row bucket)."""

from __future__ import annotations

import pytest

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F16, F32, U8
from emmy.compiler.ir.address import clamped
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Expression, Literal, Var
from emmy.compiler.ir.schedule import Tile, Work
from emmy.compiler.ir.schedule.packing import PackedKBlockB
from emmy.compiler.ir.schedule.staging import copied_b
from emmy.compiler.ir.stmt import Load, parse_body
from emmy.compiler.pipeline.passes.lowering.kernel._atom import _packed_operands, _slab_operands, _sync_operands, _tile_base
from emmy.compiler.pipeline.passes.lowering.kernel._stage import CtaTile
from emmy.compiler.tensor import Tensor
from tests.compiler.terms import contraction, projection

K16 = "mma_m16n8k16_f16_f32"


def _lit(n: int) -> Literal:
    return Literal(n, "int")


def _row_residue(sibling: Expression, own: Expression) -> Expression:
    """The flat-index reshape residue: ``((s·1024 + o) / 128 % 8) · 128 + (s·1024 + o) % 128`` —
    value-equal to ``o`` for ``o < 1024`` (the ``s`` term is a multiple of both moduli)."""
    flat = sibling * _lit(1024) + own
    return (flat / _lit(128)) % _lit(8) * _lit(128) + flat % _lit(128)


def _mn(m: int = 32, n: int = 1024, m_name: str = "m"):
    tile = Tile.parse(f"{K16}/f1x4/k8", Work.parse("w1x1"))
    return tile.at(Axis(m_name, Dim(m)), Axis("n", Dim(n))).mn


def _free(expressions) -> set[str]:
    return set().union(*(set(e.free_vars()) for e in expressions))


def _assert_sibling_bound(op, sibling_name: str, block_name: str) -> None:
    idx = op.index(_lit(0))(Var("_row"), Var("_col"))
    assert sibling_name not in _free(idx), f"{op.tag} fill leaks the unsplit sibling var {sibling_name!r}"
    assert block_name in _free(idx), f"{op.tag} fill does not bind the sibling block var {block_name!r}"
    coords = op.coords(_lit(0))
    assert sibling_name not in _free(coords), f"{op.tag} TMA box origin leaks the unsplit sibling var {sibling_name!r}"


def test_slab_operands_bind_the_sibling_axis_to_its_block_base():
    """Both copy-transport operands: a dead sibling residue in the gmem index substitutes to the
    sibling's ``_b`` block base instead of leaking the unsplit axis name."""
    mn = _mn()
    ka = Axis("k", Dim(2048))
    a_index = (Var("m"), _row_residue(Var("n"), Var("k")) * _lit(0) + Var("k"))  # dead n residue on A
    b_index = (_row_residue(Var("m"), Var("n")), Var("k"))  # the merged-weight row residue on B
    a_op, b_op = _slab_operands(
        index_srcs=(a_index, b_index),
        bufs=("x", "w"),
        mn=mn,
        k_axis=ka,
        bk_elems=128,
        base=_tile_base(mn),
    )
    _assert_sibling_bound(b_op, "m", "m_b")
    _assert_sibling_bound(a_op, "n", "n_b")


def test_sync_transport_async_b_binds_the_sibling_axis():
    """The reproducer's exact path — the ``d1/smem`` transport's async (cp.async) B fill over a
    weight whose row index carries the m residue."""
    mn = _mn()
    ka = Axis("k", Dim(2048))
    a, b = parse_body(f"f16 in1 = load x[m, k]\nf16 in0 = load w[{_row_residue(Var('m'), Var('n'))}, k]")
    c = contraction(ka, a, (b, "acc"))
    cta = CtaTile(linear_tid=Var("_t"), n_threads=32)
    inputs = {"x": Tensor("x", (32, 2048), dtype=F16), "w": Tensor("w", (1024, 2048), dtype=F16)}
    _, _, async_ops, *_ = _sync_operands(c, 128, mn, cta, k_axis=ka, inputs=inputs)
    b_op = next(op for op in async_ops if op.tag == "b")
    _assert_sibling_bound(b_op, "m", "m_b")


def test_a_conditional_inner_coordinate_requires_a_compute_fill():
    ka = Axis("k", 64)
    a, b = parse_body("a = load x[m, k]\nb = load w[k, batch < 1 ? n : 0]")
    c = contraction(ka, a, (b, "acc"))
    inputs = {"x": Tensor("x", (32, 64), dtype=F32), "w": Tensor("w", (64, 128), dtype=F32)}
    assert not copied_b(c, c.operands[1], inputs)


def _packed_matvec():
    """A packed-pair B at the ``_um`` unit row, whose per-tensor scale arrives from a cut workspace.

    ``ws`` stands for the placement cut's workspace: the scale is one value, and the cut indexes
    the buffer by the consuming kernel's outer free axis, so the decode cone reads ``ws[_um]``."""
    ka = Axis("k", Dim(2048))
    [a] = parse_body("f16 in1 = load x[_um, k]")
    cone = parse_body(
        """
        f32 in0 = load ws[_um]
        f32 in3 = load wsb[n, k / 16]
        fac = multiply(in0, in3)
        u8 in2 = load wbits[n, k / 2]
        let i32 low = 4 * (k % 2)
        i32 code = in2 >> low
        f16 in6 = from_f4e2m1(code)
        bv = multiply(in6, fac)
        """
    )
    bits = cone[3]
    b = projection(body=cone, results=("bv",))
    packed = PackedKBlockB(bits=bits, factor=Var("fac"), root="bv", block=16)
    return contraction(ka, a, (b, "acc")), packed, ka


def test_packed_block_scale_fill_binds_the_sibling_axis():
    """The packed weight's COMPUTE-filled block-scale slab: a decode cone reading the per-tensor
    scale out of a cut workspace binds the m coordinate to its block base, not the bare axis."""
    mn = _mn(m=1, m_name="_um")
    c, packed, ka = _packed_matvec()
    cta = CtaTile(linear_tid=Var("_t"), n_threads=128)
    _, filled, *_ = _packed_operands(c, packed, 128, mn, "b128", U8, pad=0, cta=cta, k_axis=ka)
    scale_op = next(op for op in filled if op.tag == "bs")
    stmts, _ = scale_op.value(_lit(0), Var("_row"), Var("_col"))
    reads = [stmt for stmt in stmts if isinstance(stmt, Load) and stmt.input == "ws"]
    assert reads, "the block-scale fill must evaluate the cut workspace read"
    free = _free(reads[0].index)
    assert "_um" not in free, "the block-scale fill leaks the unsplit sibling var '_um'"
    assert "_um_b" in free, "the block-scale fill does not bind the sibling block var '_um_b'"


def test_a_ringed_group_still_publishes_the_slab_it_fills_this_iteration() -> None:
    """A ``depth >= 2`` ring splits the PEER copies into register staging, and the deposit's barrier
    past the drain is that group's whole handshake — the deposit lands in the PREFETCH slot no lane
    is reading. The compute fill is the opposite and does not ring: ``fill`` writes it at the top of
    the body into the CURRENT chunk's single-buffer slab and the drain reads it in the SAME body, so
    the deposit's barrier sits behind both and publishes nothing.

    ``wait`` keyed that skip on ``register_staged``, which is a property of the GROUP, so a group
    holding a ringed peer AND a compute fill lost the compute fill's barrier by association. The
    fill strides across every thread of the CTA while the drain reads per-warp slices of what it
    wrote, so warps read a slab other warps had not written yet: on a V100, nine of sixteen
    warp-grid and fragment combinations of one Qwen3.8 GPTQ projection returned wrong answers at
    ``STAGE=d2/smem``, non-deterministically — the same pin gave rel err 0.996 and 0.081 on two
    runs — while every ``d1/smem`` control, where nothing splits and the barrier was always
    emitted, was correct."""
    from types import SimpleNamespace

    from emmy.compiler.dtype import F16
    from emmy.compiler.ir.kernel.ir import Sync
    from emmy.compiler.pipeline.passes.lowering.kernel._stage import Operand, SyncTransport

    peer = Operand(tag="a", buf="w", shape=(64, 32), index=lambda k0: None, coords=lambda k0: ())

    def transport(operands):
        return SyncTransport(
            operands=operands,
            slab_dtype=F16,
            cta=CtaTile(linear_tid=Var("_t"), n_threads=128),
            copy_operands=(peer,),
            copy_sync=True,
            staged=True,
        )

    def barriers(group):
        return [type(stmt) for stmt in group.wait(in_flight=0, slot=_lit(0), phase=_lit(0))]

    peers_only = transport(())
    assert peers_only.register_staged, "the ring split is what suppresses the group's own barrier"
    assert not peers_only.fills_current_slot
    assert barriers(peers_only) == [], "the deposit's barrier past the drain publishes the peers"

    with_compute_fill = transport((SimpleNamespace(producer=None),))
    assert with_compute_fill.register_staged and with_compute_fill.fills_current_slot
    assert barriers(with_compute_fill) == [Sync], "the compute fill is read this iteration and needs its own"

    scheduled = transport((SimpleNamespace(producer="its own segment"),))
    assert not scheduled.fills_current_slot, "an op with a scheduled producer fills in its own segment"
    assert barriers(scheduled) == []


def test_a_slab_streamed_along_its_sibling_axis_keeps_its_rows():
    """The chunk tier's query slab for a warp-group score: its rows ARE the m axis, which is also
    the sibling side's axis, so the fill streams along the sibling. Binding that sibling to its
    block base overwrote the streamed coordinate, and every query row read row 0 of the tile (the
    Qwen3 attention piece on an H100: 256089 of 262144 outputs wrong)."""
    q = Axis("m", Dim(512))
    d = Axis("d", Dim(64))
    tile = Tile.parse(f"{K16}/f1x4/k8", Work.parse("w1x1"))
    m_side, d_side = tile.at(q, d).mn
    (op,) = _slab_operands(
        index_srcs=(None, (Var("m"), Var("d"))),
        bufs=(None, "q"),
        mn=(m_side, d_side),
        k_axis=q,
        bk_elems=64,
        base=(_lit(0), _lit(0)),
        roles=(1,),
    )
    row_index, col_index = op.index(Var("m_b"))(Var("_row"), Var("_col"))
    assert "_row" in _free((row_index,)), "the query slab's row must select the query row"
    assert "_col" in _free((col_index,)), "the query slab's column must select the head dim"


@pytest.mark.parametrize("rows", [Dim(100), Dim("seq_len")], ids=["static", "symbolic"])
def test_a_query_slab_that_overhangs_its_rows_copies_the_last_row(rows):
    """A 64-row query tile over rows it does not divide, static or symbolic: the fill's row is
    clamped onto the last valid one, so the tail of the last tile reads in bounds. A tile that
    divides the rows keeps its plain index."""

    def row_index(extent: Dim):
        q, d = Axis("m", extent), Axis("d", Dim(64))
        tile = Tile.parse(f"{K16}/f1x4/k8", Work.parse("w4x1"))
        (op,) = _slab_operands(
            index_srcs=(None, (Var("m"), Var("d"))),
            bufs=(None, "q"),
            mn=tile.at(q, d).mn,
            k_axis=q,
            bk_elems=64,
            base=(_lit(0), _lit(0)),
            roles=(1,),
        )
        return op.index(Var("m_b"))(Var("_row"), Var("_col"))[0]

    position, extent = clamped(row_index(rows))
    assert "_row" in position.free_vars() and extent == Axis("m", rows).extent_expression()
    assert clamped(row_index(Dim(128))) is None
