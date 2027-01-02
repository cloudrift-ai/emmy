"""Target selection and schedule legality for the Hopper ``wgmma`` warp-group family.

The ``wgmma_m64n<N>k16_{f16,bf16}_f32`` and ``wgmma_m64n<N>k32_e4m3_f32`` atoms are the 16x8 warp cell, 32
bytes of K deep, whose PTX instruction four M-adjacent warps issue together, so the accumulator, epilogue and
P→A repack keep the mma.sync lane maps and only the schedule carries the group: a ``w<4k>x1`` warp grid, one
fragment row of whole instructions (``f1x<C>``, ``C`` a multiple of ``N/8``), a K chunk of one 128-byte
swizzle row (``k4``) and every operand staged in shared memory. Each rule drops an unpinned row silently and
refuses a pinned one with its own message. An N-contiguous B stages ATOM-MAJOR — its 128-byte swizzle atoms
stacked along the slab rows, one TMA box per atom — which is the descriptor's MN-major canonical layout at any
tile width. sm_90 only. No GPU: the atom registry, the classic domains, and the staged operand geometry the
lowering builds.
"""

from __future__ import annotations

import pytest

from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.dtype import BF16, F8E4M3, F16
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.atom import ATOM_REGISTRY, atoms_for, wide_accumulate
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.frontend.ir import MatmulOp
from emmy.compiler.ir.kernel.ir import Smem, TmaDescriptor, WgmmaDescriptor, WgmmaMma, WgmmaWait
from emmy.compiler.ir.schedule import Stage, Tile, Work
from emmy.compiler.ir.schedule.classic import ClassicProblem, ClassicScheduleContext, ReductionSchedule
from emmy.compiler.ir.schedule.classic import refusals as classic
from emmy.compiler.ir.schedule.classic.refusals import _wgmma_refusal
from emmy.compiler.ir.schedule.classic.sites import _stage_candidates
from emmy.compiler.ir.stmt import Load, parse_body
from emmy.compiler.ir.tile import Placement, TileOp
from emmy.compiler.pipeline import TILE_PASSES, Pipeline
from emmy.compiler.pipeline.passes.lowering.kernel._atom import _slab_operands, _sync_operands, _tile_base, _wgmma_drain
from emmy.compiler.pipeline.passes.lowering.kernel._stage import CtaTile, TmaTransport
from tests.compiler.terms import contraction, projection

WGMMA = tuple(name for name in ATOM_REGISTRY if name.startswith("wgmma_"))
N128 = "wgmma_m64n128k16_bf16_f32"
M, N, K = 512, 1024, 1024


def _family(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(name for name in names if name.startswith("wgmma_"))


def test_family_is_offered_on_hopper_only_and_moves_no_option_0() -> None:
    halves = (64, 128, 256, 96, 160, 224)
    for dtype, tag, widths in ((F16, "k16_f16", halves), (BF16, "k16_bf16", halves), (F8E4M3, "k32_e4m3", (64, 128))):
        offered = atoms_for(dtype, ctx=Context.from_target((9, 0)))
        assert offered[0] == f"mma_m16n8{tag}_f32"
        assert _family(offered) == tuple(f"wgmma_m64n{n}{tag}_f32" for n in widths)
        for cap in ((8, 0), (8, 9), (10, 0), (12, 0)):
            assert _family(atoms_for(dtype, ctx=Context.from_target(cap))) == (), cap
    assert atoms_for(F16) == ("mma_m16n8k16_f16_f32",)


def test_cell_is_the_warp_sub_cell_of_its_instruction() -> None:
    assert len(WGMMA) == 14
    for name in WGMMA:
        atom = ATOM_REGISTRY[name]
        assert atom.shape[:2] == (16, 8) and atom.atom_k * atom.operand_dtype("a").nbytes == 32 and atom.is_wgmma
        assert atom.cells_per_instruction == atom.ptx_shape[1] // 8 in (8, 12, 16, 20, 28, 32)
        assert atom.accumulator_registers_per_lane == 4
        assert atom.c_to_a_repack == (atom.atom_k == 16)
        assert wide_accumulate(atom) is atom
    for name in ("mma_m16n8k16_f16_f32", "mma_m8n8k4_f16_f32"):
        assert not ATOM_REGISTRY[name].is_wgmma and ATOM_REGISTRY[name].cells_per_instruction == 1
    assert wide_accumulate(ATOM_REGISTRY["mma_m16n8k16_f16_f16"]).name == "mma_m16n8k16_f16_f32"


@pytest.mark.parametrize(
    ("work", "tile", "stage", "message"),
    [
        ("w4x1", f"{N128}/f1x16/k4", "d2/smem-tma", None),
        ("w8x1", f"{N128}/f1x32/k4", "d2/smem-async", None),
        ("w2x4", f"{N128}/f1x16/k4", "d2/smem-tma", "w<4k>x1 warp grid"),
        ("w2x1", f"{N128}/f1x16/k4", "d2/smem-tma", "w<4k>x1 warp grid"),
        ("w4x1", f"{N128}/f2x8/k4", "d2/smem-tma", "fragment grid must be f1x<C>"),
        ("w4x1", f"{N128}/f1x8/k4", "d2/smem-tma", "fragment grid must be f1x<C>"),
        ("w4x1", f"{N128}/f1x16/k8", "d2/smem-tma", "K chunk must be 64 elements"),
        ("w4x1", f"{N128}/f1x16/k2", "d2/smem-tma", "K chunk must be 64 elements"),
        ("w4x1", f"{N128}/f1x16/k4", "", "direct stage cannot feed it"),
        ("w4x1", "wgmma_m64n64k32_e4m3_f32/f1x8/k4", "d2/smem-tma", None),
        ("w4x1", "wgmma_m64n64k32_e4m3_f32/f1x8/k2", "d2/smem-tma", "K chunk must be 128 elements"),
        ("w2x4", "mma_m16n8k16_bf16_f32/f2x2/k2", "", None),
    ],
)
def test_rules_read_the_tile_and_its_stage(work, tile, stage, message) -> None:
    plan = Tile.parse(tile, Work.parse(work))
    why = _wgmma_refusal(plan, Stage.parse(stage))
    assert (why is None) if message is None else (message in why), why


def _matmul(b_trans: bool = False, a_dtype: str = "bf16", b_dtype: str = "bf16") -> TileOp:
    """A matmul whose B is N-contiguous (``[K, N]``) or, with ``b_trans``, K-contiguous (``[N, K]``,
    the serving ``F.linear`` weight layout)."""
    m, n, k = Axis("m", M), Axis("n", N), Axis("k", K)
    b_index, b_shape = ("n, k", (N, K)) if b_trans else ("k, n", (K, N))
    a, b = parse_body(f"a_e = load a[m, k]\nb_e = load b[{b_index}]")
    root = contraction(k, a, (b, "acc"))
    return TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={"a": Tensor("a", (M, K), a_dtype), "b": Tensor("b", b_shape, b_dtype)},
        outputs={"out": Tensor("out", (M, N), "bf16")},
    )


def _problem(monkeypatch, b_trans: bool = False):
    """The bf16 matmul's sm_90 problem over a catalog cut to three warp grids and one TMA stage."""
    moves = classic.warp_tile_moves
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [plan for plan in moves(atoms) if plan.units in ((2, 4), (4, 1), (8, 1))])
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [Stage(depth=2, transport="smem-tma")])
    tile, target = _matmul(b_trans), Context.from_target((9, 0))
    return tile, target, ClassicProblem(tile, target)


@pytest.mark.parametrize("b_trans", [False, True])
def test_a_weight_stored_as_bytes_is_no_16_bit_operand_of_a_descriptor(b_trans: bool) -> None:
    """An FP8 weight beside a 16-bit activation is staged as its bytes, which the ``mma.sync`` fragment loads convert and a
    descriptor reads as 16-bit values, twice as far as the slab goes: such a kernel ended in an illegal address on an H100."""
    target = Context.from_target((9, 0))
    wide, stored = (_matmul(b_trans, b_dtype=dtype) for dtype in ("bf16", "f8e4m3"))
    assert len(_family(classic._warp_atoms(wide, target, wide.op))) == 6
    assert classic._warp_atoms(stored, target, stored.op) == ("mma_m16n8k16_bf16_f32",)


@pytest.mark.parametrize("b_trans", [False, True])
def test_bytes_take_the_warp_group_cell_only_where_both_operands_are_stored_along_k(b_trans: bool) -> None:
    """The FP8 form of the instruction has no transpose bit, so a weight stored along N keeps the ``mma.sync`` cell."""
    tile = _matmul(b_trans, "f8e4m3", "f8e4m3")
    atoms = classic._warp_atoms(tile, Context.from_target((9, 0)), tile.op)
    assert atoms[0] == "mma_m16n8k32_e4m3_f32" and len(_family(atoms)) == (2 if b_trans else 0)


def test_a_slab_of_bytes_a_descriptor_reads_has_no_pad() -> None:
    """One 128-byte swizzle row a tile row, whatever fills it: the pad of a slab the fragment loads read would put the
    rows off the layout the descriptor states."""
    from emmy.compiler.ir.schedule.staging import resolve_warp_stage

    tile = _matmul(True, "f8e4m3", "f8e4m3")
    for name, pad in (("wgmma_m64n64k32_e4m3_f32/f1x8/k4", 0), ("mma_m16n8k32_e4m3_f32/f1x8/k4", 16)):
        placed = Tile.parse(name, Work.parse("w4x1")).at(Axis("m", Dim(M)), Axis("n", Dim(N)))
        slot = (placed.m.tile + placed.n.tile) * (128 + pad)
        for budget, depth in ((2 * slot, 2), (2 * slot - 1, 1)):
            stage = resolve_warp_stage(tile.op, placed, Stage.parse("d2/smem-async"), budget, tile.inputs, k_axis=Axis("k", Dim(K)))
            assert stage.choice.depth == depth


FULL_WGMMA_ROWS = {
    (64, (1, 8), 4),
    (64, (1, 16), 4),
    (64, (1, 32), 4),
    (128, (1, 16), 4),
    (128, (1, 32), 4),
    (256, (1, 32), 4),
}


@pytest.mark.parametrize("b_trans", [False, True])
def test_domain_offers_only_group_aligned_wgmma_rows_and_stages_them(monkeypatch, b_trans: bool) -> None:
    """The catalog keeps every wgmma row whose grid, fragment grid and K chunk the group allows,
    whatever the B orientation (an N-contiguous B stages atom-major, so its tile is not bound to
    one swizzle atom), and the compatibility join lets none of them read a direct stage — while
    the mma.sync rows beside them still do, so the drop is the rule's, not the stage domain's."""
    tile, target, offers = _problem(monkeypatch, b_trans=b_trans)
    site = tile.node_sites[0]

    rows = tuple(choice.tile for choice in offers.node_site(site).nodes if isinstance(choice, ReductionSchedule) and choice.tile.is_warp)
    wgmma = tuple(plan for plan in rows if plan.atom.is_wgmma)
    assert {plan.units for plan in wgmma} == {(4, 1), (8, 1)}
    assert {(plan.atom.ptx_shape[1], plan.regs, plan.bk) for plan in wgmma} == FULL_WGMMA_ROWS
    assert {(2, 4), (4, 1), (8, 1)} <= {plan.units for plan in rows if not plan.atom.is_wgmma}
    assert any(plan.bk == 8 for plan in rows if not plan.atom.is_wgmma)

    context = ClassicScheduleContext(tile, target, ClassicProblem(tile, target, allow_f16_accumulate=False, allow_fp8=False))
    picks = tuple(context.extensions())
    staged = {pick.nodes[site].tile.atom.name for pick in picks if all(not choice.stage.is_direct for choice in pick.edges.values())}
    direct = {pick.nodes[site].tile.atom.name for pick in picks if any(choice.stage.is_direct for choice in pick.edges.values())}
    assert {f"wgmma_m64n{n}k16_bf16_f32" for n in (64, 128, 256)} <= staged
    assert not set(WGMMA) & direct and "mma_m16n8k16_bf16_f32" in direct


@pytest.mark.parametrize(
    ("columns", "b_trans", "widths"),
    [
        (3072, True, {(96, 12)}),
        (12288, True, {(64, 24), (96, 12)}),
        (28672, True, {(64, 24), (224, 28)}),
        (8192, True, set()),
        (3072, False, set()),
    ],
)
def test_a_width_between_is_offered_where_it_fills_the_card(columns: int, b_trans: bool, widths: set[tuple[int, int]]) -> None:
    """Four rows of blocks of a 512-row output on the H100's 132 SMs: 96 columns make 128 blocks of 3072, 192 make 256 of
    12288, and a power of two fills the card at 8192. Such a width is one instruction, and a B with N along its rows, a
    stack of swizzle atoms of 64 columns, is not cut inside one."""
    m, n, k = Axis("m", 512), Axis("n", columns), Axis("k", 3072)
    a, b = parse_body(f"a_e = load a[m, k]\nb_e = load b[{'n, k' if b_trans else 'k, n'}]")
    tile = TileOp(
        op=contraction(k, a, (b, "acc")),
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={"a": Tensor("a", (512, 3072), "f16"), "b": Tensor("b", (columns, 3072) if b_trans else (3072, columns), "f16")},
        outputs={"out": Tensor("out", (512, columns), "f16")},
    )
    problem = ClassicProblem(tile, Context.from_target((9, 0), gpu_name="NVIDIA H100 80GB"))
    plans = [choice.tile for choice in problem.node_site(tile.node_sites[0]).nodes if isinstance(choice, ReductionSchedule)]
    found = {(plan.atom.ptx_shape[1], plan.reg_n) for plan in plans if plan.is_warp and plan.atom.is_wgmma and plan.units == (8, 1)}
    assert {(wide, cells) for wide, cells in found if cells & (cells - 1)} == widths


def test_a_row_past_the_register_envelope_is_not_offered(monkeypatch) -> None:
    """Sixteen warps leave each lane 128 registers: an m64n128 row's 64 accumulators fit, a 128-accumulator
    row does not (ptxas refuses such a kernel outright rather than spilling)."""
    moves = classic.warp_tile_moves
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(
        classic, "warp_tile_moves", lambda atoms: [plan for plan in moves(atoms) if plan.units == (16, 1) and plan.atom.is_wgmma]
    )
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [Stage(depth=2, transport="smem-tma")])
    tile, target = _matmul(), Context.from_target((9, 0))
    site = tile.node_sites[0]
    rows = [choice.tile for choice in ClassicProblem(tile, target).node_site(site).nodes if isinstance(choice, ReductionSchedule)]
    widths = {plan.reg_n for plan in rows if plan.is_warp}
    assert 16 in widths and 32 not in widths


@pytest.mark.parametrize(
    ("pins", "message"),
    [
        ({"WORK": "w2x4", "TILE": f"{N128}/f1x16/k4"}, "w<4k>x1 warp grid"),
        ({"WORK": "w4x1", "TILE": f"{N128}/f2x8/k4"}, "fragment grid must be f1x<C>"),
        ({"WORK": "w4x1", "TILE": f"{N128}/f1x16/k8"}, "K chunk must be 64 elements"),
        ({"WORK": "w4x1", "TILE": f"{N128}/f1x16/k4", "STAGE": ""}, "direct stage cannot feed it"),
        ({"TILE": f"{N128}/f1x16/k4", "STAGE": ""}, "direct stage cannot feed it"),
    ],
)
def test_pinned_wgmma_row_refuses_with_its_rule(monkeypatch, pins, message) -> None:
    """A pin the catalog never offered is refused with the rule's message, not as an unsupported
    pin; a wgmma TILE with no WORK pin still meets the rules that do not read the grid."""
    tile, target, _offers = _problem(monkeypatch)
    with pytest.raises(ValueError, match=message):
        _ = [site.nodes for site in ClassicProblem(tile, target, row=pins).node_sites]


def _graph(m: int, n: int, k: int) -> Graph:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (m, k), dtype=BF16), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (k, n), dtype=BF16), node_id="b")
    graph.add_node(MatmulOp(), ["a", "b"], Tensor("c", (m, n), dtype=BF16), node_id="c")
    graph.inputs, graph.outputs = ["a", "b"], ["c"]
    return graph


def test_env_pins_reach_the_wgmma_rules_and_a_legal_row_schedules(monkeypatch) -> None:
    monkeypatch.setenv("EMMY_TILE", f"{N128}/f1x16/k4")
    monkeypatch.setenv("EMMY_STAGE", "d2/smem-tma")
    monkeypatch.setenv("EMMY_REDUCE", "")
    monkeypatch.setenv("EMMY_WORK", "w2x4")
    with pytest.raises(ValueError, match="w<4k>x1 warp grid"):
        Pipeline.build(TILE_PASSES).run(_graph(128, 256, 256), ctx=Context.from_target((9, 0)))
    monkeypatch.setenv("EMMY_WORK", "w4x1")
    out = Pipeline.build(TILE_PASSES).run(_graph(128, 256, 256), ctx=Context.from_target((9, 0)))
    tile_op = next(node.op for node in out.nodes.values() if isinstance(node.op, TileOp))
    (placed,) = tile_op.materialization.tiles.values()
    assert placed.choice.atom.name == N128 and placed.choice.units == (4, 1)


def test_a_pinned_tile_an_operand_cannot_feed_is_refused_with_the_reason(monkeypatch) -> None:
    """The ``STAGE`` pin beside it fails first, and its message alone said nothing of the tile."""
    graph = _graph(128, 256, 256)
    graph.nodes["b"].output.dtype = F8E4M3
    for knob, value in {"TILE": f"{N128}/f1x16/k4", "WORK": "w4x1", "REDUCE": "", "STAGE": "d2/smem-tma"}.items():
        monkeypatch.setenv(f"EMMY_{knob}", value)
    with pytest.raises(ValueError, match="a 1-byte operand stays a byte slab"):
        Pipeline.build(TILE_PASSES).run(graph, ctx=Context.from_target((9, 0)))


def _lit(n: int) -> Literal:
    return Literal(n, "int")


def _at(expression, **env: int) -> int:
    return expression.eval(dict(env))


def _atom_major_operands():
    """The ``w8x1 n128/f1x16/k4`` tile's staged operands over the bf16 matmul with an N-contiguous B: a
    128 x 128 CTA tile whose B slab is two swizzle atoms wide."""
    mn = Tile.parse(f"{N128}/f1x16/k4", Work.parse("w8x1")).at(Axis("m", Dim(M)), Axis("n", Dim(N))).mn
    ka = Axis("k", Dim(K))
    ops = _slab_operands(
        index_srcs=((Var("m"), Var("k")), (Var("k"), Var("n"))),
        bufs=("a", "b"),
        mn=mn,
        k_axis=ka,
        bk_elems=64,
        base=_tile_base(mn),
        swizzles=("B128", "B128"),
        b_atoms=2,
    )
    return mn, ka, ops


def test_an_n_contiguous_b_stages_atom_major() -> None:
    """The B slab stacks its atoms along the rows — slab row ``r`` is K row ``r % 64`` of the atom whose
    columns start at ``(r / 64)·64`` — so its own row is one swizzle row; the TMA fill deposits one
    ``(64, 64)`` box per atom, 64 rows down the slot and 64 columns along the weight, under one
    expect-tx for the whole slot; and the drain's B descriptors read each k16 step 16 rows down the
    atom, with the atom stride (8 KiB) as the leading offset and the eight-row core group (1 KiB) as
    the stride."""
    mn, _, (a_op, b_op) = _atom_major_operands()
    assert (a_op.shape, a_op.atoms, b_op.shape, b_op.atoms, b_op.box_extents) == ((128, 64), 1, (128, 64), 2, (64, 64))
    k, n = b_op.index(_lit(0))(_lit(70), _lit(3))
    assert (_at(k), _at(n, n_b=2)) == (6, 2 * 128 + 64 + 3)

    transport = TmaTransport(operands=(a_op, b_op), slab_dtype=BF16, cta=CtaTile(linear_tid=Var("_t"), n_threads=256))
    decls = transport.slab_decls(ring=2)
    assert next(d for d in decls if isinstance(d, TmaDescriptor) and d.name == b_op.desc).box_extents == (64, 64)
    assert next(d for d in decls if isinstance(d, Smem) and d.name == b_op.slab).extents == (2 * 128, 64)
    (cond,) = transport.fill(k0=Var("k0"), slot=Var("_s"))
    expect, *loads = cond.body
    assert expect.bytes_ == 2 * 128 * 64 * 2
    assert [load.smem for load in loads] == [a_op.slab, b_op.slab, b_op.slab]
    assert [_at(load.smem_index[0], _s=1) for load in loads[1:]] == [128, 128 + 64]
    assert [(_at(load.coords[0], k0=64), _at(load.coords[1], n_b=2)) for load in loads[1:]] == [(64, 256), (64, 256 + 64)]

    drain = _wgmma_drain(operands=(a_op, b_op), slot=Var("_s"), mn=mn, atom=ATOM_REGISTRY[N128], bk_elems=64, frag_ns="", n_folds=1)
    descs = [s for s in drain if isinstance(s, WgmmaDescriptor) and s.smem == b_op.slab]
    assert len(descs) == 4 and {(d.lbo_bytes, d.sbo_bytes, d.swizzle) for d in descs} == {(64 * 128, 1024, "B128")}
    assert [_at(d.smem_index, **{mn[1].unit: 0, "_s": 1}) for d in descs] == [(128 + 16 * step) * 64 for step in range(4)]


def test_the_sum_of_an_fp8_cell_ends_every_64_terms() -> None:
    """The unit keeps about 14 bits of the running sum of FP8 products, so every 64 terms start a sum of their own, which
    is added in f32 once its group is over. A 16-bit cell carries one sum through the whole contraction."""
    for name, parts in (("wgmma_m64n64k32_e4m3_f32", True), ("wgmma_m64n64k16_f16_f32", False)):
        atom = ATOM_REGISTRY[name]
        mn = Tile.parse(f"{name}/f1x8/k4", Work.parse("w4x1")).at(Axis("m", Dim(M)), Axis("n", Dim(N))).mn
        ops = _slab_operands(
            index_srcs=((Var("m"), Var("k")), (Var("n"), Var("k"))),
            bufs=("a", "b"),
            mn=mn,
            k_axis=Axis("k", Dim(K)),
            bk_elems=4 * atom.atom_k,
            base=_tile_base(mn),
            swizzles=("B128", "B128"),
            b_trans=True,
        )
        drain = _wgmma_drain(operands=ops, slot=Var("_s"), mn=mn, atom=atom, bk_elems=4 * atom.atom_k, frag_ns="", n_folds=1)
        cells = [stmt for stmt in drain if isinstance(stmt, WgmmaMma)]
        assert [cell.scale_d for cell in cells] == ([0, 1, 0, 1] if parts else [1, 1, 1, 1])
        waits = [at for at, stmt in enumerate(drain) if isinstance(stmt, WgmmaWait)]
        assert len(waits) == (2 if parts else 1)
        for at in waits:
            added = [(stmt.out, stmt.op.name) for stmt in drain[at + 1 : at + 9]]
            assert added == ([(f"_c0_{j}", "add") for j in range(8)] if parts else [])
        assert set(cells[0].c_frags) == {f"_ch0_{j}" if parts else f"_c0_{j}" for j in range(8)}
        assert atom.sums_in_parts == parts and atom.sum_registers == (8 if parts else 4)


def test_a_computed_n_contiguous_b_fills_atom_major() -> None:
    """The ``smem`` compute fill writes the same stacked slab: cell ``(70, 3)`` of the two-atom B evaluates
    its producer at K row 6, column 3 of the second atom."""
    mn, ka, _ = _atom_major_operands()
    [a] = parse_body("bf16 a_e = load a[m, k]")
    b = projection(body=parse_body("bf16 w_e = load w[k, n]\nbv = multiply(w_e, w_e)"), results=("bv",))
    c = contraction(ka, a, (b, "acc"))
    _, sync_ops, _, _ = _sync_operands(c, 64, mn, CtaTile(linear_tid=Var("_t"), n_threads=256), ("B128", "B128"), k_axis=ka, b_atoms=2)
    b_op = next(op for op in sync_ops if op.tag == "b")
    assert b_op.shape == (128, 64)
    stmts, _ = b_op.value(_lit(0), _lit(70), _lit(3))
    read = next(s for s in stmts if isinstance(s, Load) and s.input == "w")
    assert (_at(read.index[0]), _at(read.index[1], n_b=2)) == (6, 2 * 128 + 64 + 3)


def test_a_choice_is_fed_only_by_the_transports_it_offers(monkeypatch) -> None:
    """A site's edge catalog is the union over its node choices, so a row can name any of them, but a choice's
    supports pair it with its own candidates only. The 8-deep ring is wgmma's alone; paired with an mma tile it
    made a leaf the draw could reach and no narrowed descent could rebuild (``leaf_for`` found nothing for the
    drawn row)."""
    moves = classic.warp_tile_moves
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [plan for plan in moves(atoms) if plan.units in ((1, 1), (4, 1))])
    tile, target = _matmul(True), Context.from_target((9, 0))
    site = ClassicProblem(tile, target).node_site(next(iter(tile.contractions)))
    deep = {edge.stage for edge in site.edges if edge.stage.depth >= 8}
    assert deep, "the union catalog carries wgmma's 8-deep ring"
    mma = [choice for choice in site.choices if choice.node.tile.is_warp and not choice.node.tile.atom.is_wgmma]
    assert mma
    for choice in site.choices:
        fed = {edge.stage for support in choice.supports for edge in support.edges.values()}
        assert fed <= set(_stage_candidates(tile, target, site.node, choice.node))
        if choice in mma:
            assert not fed & deep


def test_a_paged_operand_is_never_fed_by_tma(monkeypatch) -> None:
    """A paged buffer has no fixed base address: a TMA descriptor encodes one on the host, so the catalog keeps
    TMA off a choice that reads one; a buffer of several pages resolves a page per element, so cp.async's
    per-thread addresses cannot feed it either. Paging the output changes nothing — nothing stages a write."""
    moves = classic.warp_tile_moves
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [plan for plan in moves(atoms) if plan.units == (4, 1)])
    tile, target = _matmul(True), Context.from_target((9, 0))
    site = next(iter(tile.contractions))

    def transports(paged):
        node_site = ClassicProblem(tile, target, paged=paged).node_site(site)
        return {edge.stage.transport for choice in node_site.choices for support in choice.supports for edge in support.edges.values()}

    assert {"smem-tma", "smem-async"} <= transports({})
    one_page = transports({"b": (0, N)})
    assert "smem-tma" not in one_page and "smem-async" in one_page
    assert not {"smem-tma", "smem-async"} & transports({"b": (0, 16)})
    assert "smem-tma" in transports({"out": (0, M)})
