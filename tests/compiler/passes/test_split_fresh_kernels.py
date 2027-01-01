"""A cross-CTA split mints BRAND-NEW kernels — the invariant ``030_cut`` realizes.

The split is a STRUCTURAL fork inside ``030_cut``, decided BEFORE scheduling (a ``REDUCE`` pin's
``g<n>[a|k]`` half is authoritative over it); its rewrite returns a different set of nodes, and
those nodes are new kernels:

- they carry NO knob, NO placement and NO schedule slice of the kernel they replace;
- each reaches ``040_schedule`` and decides its own row, exactly like a newly lifted Fold tree;
- each carries structural features re-derived from its OWN body, so it is separately identifiable
  to the evidence store;
- the split is CONSUMED by the kernel that realizes it — the sliced axis is a window of its
  parent, so nothing partitions it again and a pin's remaining row is what reaches the pieces.

Off-GPU except where noted: the pieces compile through the full CUDA pass list, so kernel sets and
knob rows are asserted without a device. Numerics for every carrier and both arms live in the
``e2e`` reduce-coverage matrix.
"""

from __future__ import annotations

import re
from itertools import permutations

import pytest

from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.dtype import BF16, F16, F32
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.frontend.ir import MatmulOp
from emmy.compiler.ir.kernel.ir import FragmentApply, MmaSyncPtx
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.stmt import Body, Loop, parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp, ReduceOp
from emmy.compiler.ir.tile import OutputSpec, Placement
from emmy.compiler.ir.tile.ir import TileOp
from emmy.compiler.ir.tile.ops import sched_of
from emmy.compiler.pipeline import CUDA_PASSES, TILE_PASSES, Pipeline
from emmy.compiler.pipeline.fork import leaf_knobs
from emmy.compiler.pipeline.knob import family_of
from emmy.compiler.pipeline.pipeline import Run
from tests.compiler.helpers import compile_with_kernels, statements, text
from tests.compiler.terms import contraction

_CTX = Context.from_target((12, 0))


def _folds_on_the_chunk_tier(kernel) -> bool:
    """Whether ``kernel`` folds a chunked stream with the ``m16n8k16`` product: products under a chunk loop."""
    products = [mma for mma in statements(kernel, MmaSyncPtx) if tuple(mma.shape) == (16, 8, 16)]
    return bool(products) and any("__ck" in loop.axis.name for loop in statements(kernel, Loop))


def _matmul(m: int = 128, k: int = 512, n: int = 128, *, out_dtype=F16) -> Graph:
    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (Dim(m), Dim(k)), dtype=F16), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (Dim(k), Dim(n)), dtype=F16), node_id="b")
    g.add_node(MatmulOp(), ["a", "b"], Tensor("o", (Dim(m), Dim(n)), dtype=out_dtype), node_id="o")
    g.inputs, g.outputs = ["a", "b"], ["o"]
    return g


def _sum(*, dtype=F16) -> Graph:
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (Dim(4), Dim(512)), dtype=dtype), node_id="x")
    g.add_node(ReduceOp(axis=1), ["x"], Tensor("s", (Dim(4), Dim(1)), dtype=dtype), node_id="s")
    g.inputs, g.outputs = ["x"], ["s"]
    return g


def _multi_output_matmul() -> Graph:
    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (Dim(128), Dim(512)), dtype=F16), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (Dim(512), Dim(512)), dtype=F16), node_id="b")
    g.add_node(MatmulOp(), ["a", "b"], Tensor("o", (Dim(128), Dim(512)), dtype=F16), node_id="o")
    g.add_node(ElementwiseOp("negative"), ["o"], Tensor("o_neg", (Dim(128), Dim(512)), dtype=F16), node_id="o_neg")
    g.inputs, g.outputs = ["a", "b"], ["o", "o_neg"]
    return g


def _resolve(passes, graph=None):
    """Option-0 resolution — the no-evidence emission-order pick, so the assertions are about what
    the pipeline BUILDS rather than about what a prior happens to rank first."""
    return Run(pipeline=Pipeline.build(passes), ctx=_CTX).resolve(graph or _matmul(), lambda fp: next(fp.leaves()))


def _kernels(out) -> dict[str, dict]:
    return {nid: dict(n.op.knobs) for nid, n in out.nodes.items() if getattr(n.op, "kernel_source", None)}


def _stamps(out) -> dict[str, dict]:
    """Each lowered kernel's ``S_*`` row, computed from the kernel it realizes."""
    from emmy.compiler.pipeline.search.features import stamps

    return {nid: stamps(n.op) for nid, n in out.nodes.items() if getattr(n.op, "kernel_source", None)}


def _tile_pieces(graph=None) -> list[TileOp]:
    loop, _ = _resolve(
        ["frontend/decomposition", "frontend/optimization", "loop/lowering", "loop/fusion"],
        graph,
    )
    tiled, _ = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut", "tile/schedule"]), ctx=_CTX).resolve(
        loop,
        lambda fp: next(fp.leaves()),
    )
    return [node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp)]


def _contains_raw_loop(value) -> bool:
    if isinstance(value, Loop):
        return True
    if isinstance(value, Fold):
        return any(_contains_raw_loop(edge) for edge in value.operands) or any(_contains_raw_loop(stmt) for stmt in value.lift.body)
    return any(_contains_raw_loop(stmt) for body in value.nested() for stmt in body)


def test_the_split_returns_two_kernels(monkeypatch) -> None:
    """The deferred arm splices a partial + finalize; the atomic arm one kernel. Either way the
    rewrite returns a GRAPH — including the one-node atomic arm, which replaces the kernel rather
    than deciding it further. An op rebind would merge the replaced kernel's knobs forward and
    would not restart the pass scan, so the piece would never reach its own schedule fork."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    assert set(_kernels(_resolve(CUDA_PASSES)[0])) == {"o", "o__partial"}
    monkeypatch.setenv("EMMY_REDUCE", "g2a")
    assert set(_kernels(_resolve(CUDA_PASSES, _matmul(out_dtype=F32))[0])) == {"o"}


def test_split_preserves_every_fused_output(monkeypatch) -> None:
    """The finalize kernel retains all ports of the fused kernel, not only its primary output."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    out, _ = _resolve(TILE_PASSES, _multi_output_matmul())
    assert out.outputs == ["o", "o_neg"]
    owner = out.producer("o")
    assert owner is not None and owner is out.producer("o_neg")
    assert set(owner.buffer_names()) == {"o", "o_neg"}
    assert f"{owner.id}__partial" in out.nodes
    out.validate()


@pytest.mark.parametrize("free_order", list(permutations(("head", "row", "channel"))))
def test_split_workspace_preserves_output_axis_order(monkeypatch, free_order) -> None:
    """A split must not turn a channel tile into a padded tile across four heads."""
    axes = {name: Axis(name, extent) for name, extent in (("head", 4), ("row", 64), ("channel", 256))}
    k = Axis("k", 512)
    a, b = parse_body("a = load a[row, k]\nb = load b[head, channel, k]")
    root = contraction(k, a, (b, "acc"))
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (64, 512), F16), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (4, 256, 512), F16), node_id="b")
    graph.add_node(
        TileOp(
            op=root,
            place=Placement(free=tuple(axes[name] for name in free_order)),
            axes=(*axes.values(), k),
            output_specs=(OutputSpec(*parse_body("out[head, row, channel] = acc")),),
        ),
        ["a", "b"],
        Tensor("out", (4, 64, 256), F32),
        node_id="out",
    )
    graph.inputs, graph.outputs = ["a", "b"], ["out"]
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    result, _ = _resolve(["tile/lift", "tile/cut", "tile/schedule"], graph)
    partial = result.nodes["out__partial"]
    assert tuple(dim.as_static() for dim in partial.output.shape) == (2, 4, 64, 256)
    # The piece is formed as its own kernel, which names its axes afresh: the tile axes are told by extent. Head and
    # channel fuse into one column axis, contiguous in ``b``; the row stays its own.
    assert {axis.extent.as_static() for axis in sched_of(partial.op).mn_of(partial.op.op)} == {64, 4 * 256}
    result.validate()


@pytest.mark.parametrize("dtype", [F16, BF16])
def test_low_precision_output_refuses_direct_atomic_split(monkeypatch, dtype) -> None:
    """F16/BF16 outputs would round every CTA partial; contraction and plain reduce fail closed."""
    monkeypatch.setenv("EMMY_REDUCE", "g2a")
    for graph in (_matmul(out_dtype=dtype), _sum(dtype=dtype)):
        with pytest.raises(ValueError, match="direct atomic REDUCE.*output storage"):
            _resolve(TILE_PASSES, graph)


@pytest.mark.parametrize(("dtype", "atomic"), [(F16, False), (BF16, False), (F32, True)])
def test_the_split_offer_has_an_atomic_arm_only_into_f32(dtype, atomic) -> None:
    """The unpinned offer, not only a pin, withholds the direct atomic arm from a 16-bit output: each
    CTA's partial would round into the output storage, in whatever order the CTAs land. On a V100
    an f16 GEMV (1 x 4096 x 4096) split g4a missed eager at rtol=atol=1e-3 on 13% of its outputs and
    g16a on 28%, where g4k and g16k passed. The deferred f32 finalize stays offered."""
    offered: set[str] = set()

    def decide(fp):
        for option in fp.options:
            offered.update(value for key, value in leaf_knobs(option).items() if family_of(key) == "REDUCE" and value.startswith("g"))
        return next(fp.leaves())

    Run(pipeline=Pipeline.build(TILE_PASSES), ctx=_CTX).resolve(_matmul(out_dtype=dtype), decide)
    assert any(value.endswith("k") for value in offered), offered
    assert any(value.endswith("a") for value in offered) == atomic, offered


def test_finalize_keeps_projection_input_edges(monkeypatch) -> None:
    """A deferred finalize keeps every external buffer its projection reads. The CUDA op's
    argument order cannot name a buffer absent from the graph node's inputs."""
    graph = _matmul()
    graph.add_node(InputOp(), [], Tensor("bias", (Dim(128),), dtype=F16), node_id="bias")
    graph.add_node(ElementwiseOp("add"), ["o", "bias"], Tensor("biased", (Dim(128), Dim(128)), dtype=F16), node_id="biased")
    graph.inputs, graph.outputs = ["a", "b", "bias"], ["biased"]
    monkeypatch.setenv("EMMY_REDUCE", "g2k")

    out, _ = _resolve(CUDA_PASSES, graph)
    finalize = out.nodes["biased"]
    assert finalize.inputs == ["biased__partial", "bias"]
    assert sorted(finalize.op.arg_order) == ["bias", "biased", "biased__partial"]


def test_no_piece_inherits_the_kernel_it_replaces(monkeypatch) -> None:
    """The pieces leave the rewrite UNSCHEDULED: no placement, no schedule slice, no decided knob.
    (The partial used to arrive wearing the pre-split kernel's whole row — 21 ``S_*`` features
    describing a body it no longer had — and the finalize already-placed with no knobs at all:
    no fork, no identity, untunable.) A piece's features are computed from its own body."""
    from emmy.compiler.pipeline.search.features import stamps

    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    pieces = _tile_pieces()
    assert len(pieces) == 2, "the split must have produced two kernels"
    for piece in pieces:
        # Each SCHEDULED itself — so what it carries is its own row, keyed against its own tree.
        assert piece.place.is_mapped, "040_schedule must pick each piece up"
        assert not any(str(v).startswith("g") for k, v in piece.knobs.items() if family_of(k) == "REDUCE"), (
            f"a piece must not carry the split it came from: {dict(piece.knobs)}"
        )
        assert stamps(piece), "…and its body has features of its own"


@pytest.mark.parametrize("graph", [_matmul(), _sum()])
def test_split_reductions_remain_fold_trees(monkeypatch, graph) -> None:
    """Both split-K and plain-reduce pieces preserve Fold trees without embedded Loop IR."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    pieces = _tile_pieces(graph)
    assert len(pieces) == 2
    assert not any(_contains_raw_loop(piece.op) for piece in pieces)


def test_a_matvec_partial_tiles_its_unit_row_not_the_partition(monkeypatch) -> None:
    """Both operands of a matvec's partial read the partition coordinate, so it is the pair's only
    shared axis and never a row: B changes with it. The partial keeps the unit row its kernel had,
    and that row, not the partition, is the tile's M."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    (partial,) = [piece for piece in _tile_pieces(_matmul(m=1)) if len(piece.place.free) > 1]
    (node,) = [node for node in partial.views if node.as_contraction() is not None]
    m, _ = sched_of(partial).mn_of(node)
    assert m.extent == Dim(1) and m.name not in node.as_contraction().shared_axes


def test_each_piece_decides_its_own_row(monkeypatch) -> None:
    """The pieces reach the schedule fork independently — each gets its own decision in the trace
    and leaves with a full schedule row. (Before, the partial arrived pre-decided and the finalize
    arrived with no row at all; neither was ever offered a fork.) A row spells
    ``RASTER`` only where its piece offers more than one raster."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    out, trace = _resolve(CUDA_PASSES)
    kernels = _kernels(out)
    assert set(kernels) == {"o", "o__partial"}
    for row in kernels.values():
        families = {family_of(k) for k in row}
        assert {"WORK", "REDUCE"} <= families, row
    scheduled = {d.node_id for d in trace if "schedule" in d.rule_name}
    assert scheduled >= {"o", "o__partial"}, f"each piece must be offered its own schedule fork, saw {scheduled}"


def test_each_piece_carries_its_own_structural_identity(monkeypatch) -> None:
    """A piece featurizes as ITSELF, and is its own kernel. Without this the partial joined the pre-split
    kernel's evidence — the same signature for a kernel doing half the reduction."""
    from emmy.compiler.wire import kernel_identity

    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    out = _resolve(CUDA_PASSES)[0]
    stamps = list(_stamps(out).values())
    assert all(stamps), "every piece has a structural row"
    assert stamps[0] != stamps[1], "the pieces are structurally different kernels"
    identities = {kernel_identity(n.op) for n in out.nodes.values() if getattr(n.op, "kernel_source", None)}
    assert len(identities) == 2 and None not in identities


def test_a_pieces_features_are_read_off_its_reconstituted_body(monkeypatch) -> None:
    """A piece stays in Tile IR, so identity temporarily lowers its Fold with the output specifications
    restored and the free axes nested around it. Both halves matter:

    - the STORES must come back, or a piece reports ``S_n_write = 0`` while every kernel that
      reached the stamp through Loop IR reports its writes;
    - the FREE AXES must be re-nested, since recognition peels them onto the placement — a piece
      stamped off the bare lowered body reports ``S_ext_n_free_axis = 0`` and every extent feature
      the occupancy and wave models are built on collapses to 1.

    And the finalize's cross-partition fold must READ as a reduce: the loop carries an explicit
    ``PLANAR`` role rather than leaning on ``Loop.is_reduce``'s structural ``Accum`` fallback —
    without a stated role the finalize would featurize as a 3-deep parallel nest that reduces
    nothing whenever the fallback missed. (Annotating it is emission-neutral: the kernel source
    digests identically across both arms and both carrier kinds.)

    Read against the pieces' known geometry: the partial's frees are ``(ksplit=2, m=128, n=128)``
    and the finalize's the grid over a 2-wide fold — one ``m·n`` axis, the form its own program takes, since
    every access it makes folds through the buffers' row-major layout."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    kernels = _stamps(_resolve(CUDA_PASSES)[0])
    partial, finalize = kernels["o__partial"], kernels["o"]
    for name, row in (("partial", partial), ("finalize", finalize)):
        assert row.get("S_n_write") == 1.0, f"{name}: the boundary store must come back as a Write — {row.get('S_n_write')}"
    assert (partial["S_ext_n_free_axis"], partial["S_ext_free_prod"]) == (3.0, 2.0 * 128 * 128), partial
    assert (finalize["S_ext_n_free_axis"], finalize["S_ext_free_prod"]) == (1.0, 128.0 * 128), finalize
    assert finalize["S_ext_reduce_prod"] == 2.0, f"the cross-partition fold must read as a reduce — {finalize}"


@pytest.mark.parametrize("pin", ["g2k", "g4k", "g2a"])
def test_the_split_is_consumed_by_the_kernel_that_realizes_it(monkeypatch, pin) -> None:
    """One split per axis. The pieces are indistinguishable from fresh kernels, so a pin that
    applies to fresh kernels applies to them too — and the sliced axis is the only thing that
    records the partition already happened. Without that reading the partial re-splits its own
    slice on every sweep: K=512 → 256 → … → 1, ending in a raise."""
    monkeypatch.setenv("EMMY_REDUCE", pin)
    graph = _matmul(out_dtype=F32) if pin.endswith("a") else _matmul()
    kernels = _kernels(_resolve(CUDA_PASSES, graph)[0])
    assert len(kernels) <= 2, f"{pin}: the split must not cascade — {sorted(kernels)}"
    assert not [v for row in kernels.values() for k, v in row.items() if family_of(k) == "REDUCE" and str(v).startswith("g")]


def test_a_pin_hands_its_remaining_row_to_the_pieces(monkeypatch) -> None:
    """Only the cross-CTA half is consumed. ``g2k/coop`` splits the kernel AND asks each piece for
    the cooperative fold — which is what a pin means: a statement about how kernels run, minus the
    part that has already been realized."""
    monkeypatch.setenv("EMMY_REDUCE", "g2k/coop")
    monkeypatch.setenv("EMMY_WORK", "t64")
    from emmy.compiler.ir.tensor.ir import ReduceOp

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (Dim(4), Dim(1024)), dtype=F32), node_id="x")
    g.add_node(ReduceOp(axis=1), ["x"], Tensor("s", (Dim(4), Dim(1)), dtype=F32), node_id="s")
    g.inputs, g.outputs = ["x"], ["s"]
    kernels = _kernels(_resolve(CUDA_PASSES, g)[0])
    assert len(kernels) == 2
    partial = next(row for nid, row in kernels.items() if nid.endswith("__partial"))
    assert any(str(v) == "coop" for k, v in partial.items() if family_of(k) == "REDUCE"), partial


def _softmax_scale_chain() -> Graph:
    """``softmax(x · c)`` with a broadcast scalar provider before the reducing operand.
    The split must find the reduction and keep the scalar its lift reads."""
    from emmy.compiler.ir.frontend.ir import SoftmaxOp

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (Dim(4), Dim(512)), dtype=F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("c", (Dim(1),), dtype=F16), node_id="c")
    g.add_node(ElementwiseOp("multiply"), ["x", "c"], Tensor("xs", (Dim(4), Dim(512)), dtype=F16), node_id="xs")
    g.add_node(SoftmaxOp(axis=-1), ["xs"], Tensor("y", (Dim(4), Dim(512)), dtype=F16), node_id="y")
    g.inputs, g.outputs = ["x", "c"], ["y"]
    return g


def test_chain_split_carries_the_captured_prologue_and_strips_the_finalize(monkeypatch) -> None:
    """The head fold behind a captured scalar splits WHOLE: the partial carries the prologue
    cone its slice still captures (the ``c`` load — a bare sliced fold would leave ``in0``
    dangling, the ``k_softmax__partial`` nvcc miscompile), and the finalize's epilogue DROPS the
    original fold (keeping it would re-run the whole reduction per cell and shadow the workspace
    states — its only remaining axis fold is the ``_state_fold`` over the two partitions)."""
    from emmy.compiler.ir.stmt import Body
    from emmy.compiler.ir.tile.path import sites

    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    out, _ = _resolve(TILE_PASSES, _softmax_scale_chain())
    tiles = {nid: n.op for nid, n in out.nodes.items() if isinstance(n.op, TileOp)}
    partial = next(op for nid, op in tiles.items() if nid.endswith("__partial"))
    finalize = next(op for nid, op in tiles.items() if not nid.endswith("__partial"))
    assert "c" in {load.input for load in Body.coerce(tuple(partial.op.lower(axes=partial.axes))).loads}, (
        "the partial must carry the captured prologue's defining load"
    )
    extents = {
        finalize.axis_of(s.node.axis).extent.as_static()
        for s in sites(finalize.op)
        if s.node.axis is not None and finalize.axis_of(s.node.axis).extent.is_static
    }
    assert extents == {2}, f"the finalize may fold only the two partitions, got axis extents {sorted(extents)}"


def test_sweep_resident_head_fold_refuses_the_split(monkeypatch) -> None:
    """A head fold that READS the boundary store's sweep axis lands inside the sweep ``Loop``
    ``Fold.lower`` opens for it — the split realization cannot strip it from the epilogue, so the
    split declines at the offer (a pin raises the recorded refusal; the catalog arm keeps the
    unsplit tree)."""
    from types import SimpleNamespace

    from emmy.compiler.ir.axis import Axis
    from emmy.compiler.ir.tile import OutputSpec, Placement
    from emmy.compiler.ir.tile.ops import head
    from emmy.compiler.pipeline.passes.tile._split import _projection_refusal, split_forks
    from tests.compiler.terms import projection, reduction, slab

    # The fold reads the prologue value ``c[j]`` as its own slab operand, and that read indexes the
    # sweep axis ``j``, so the fold is evaluated over ``j`` and lands inside the sweep ``Loop``.
    # ``stat`` is the row's own statistic, folded over ``r`` without reading ``j``: it is what keeps
    # ``j`` a sweep at all, since a kernel whose every fold reads the sweep binds it to the grid
    # instead (``promoted_sweep``) and then has no sweep-resident fold to refuse.
    i, j, k, r = Axis("i", Dim(4)), Axis("j", Dim(8)), Axis("k", Dim(16)), Axis("r", Dim(4))
    product = parse_body("acc__v = multiply(v, in0)")
    fold = reduction(k, (slab("v", "x", "k", "j"), slab("in0", "c", "j")), product, ("acc",))
    stat = reduction(r, (slab("s", "s", "i", "r"),), parse_body("stat__v = copy(s)"), ("stat",))
    wrapper = projection((fold, stat), parse_body("in0 = load c[j]\nscaled = multiply(acc, in0)\ny = multiply(scaled, stat)"))
    tile = TileOp(
        op=wrapper,
        place=Placement(free=(i,)),
        axes=(i, j, k, r),
        output_specs=(OutputSpec(*parse_body("o[i, j] = y"), sweep=(j,)),),
    )
    node = head(tile.op)
    assert node is not None and node.axis is not None
    why = _projection_refusal(tile, node)
    assert why is not None and "cannot strip" in why
    root = SimpleNamespace(op=tile, id="o")
    for var in ("EMMY_REDUCE", "EMMY_WORK"):
        monkeypatch.delenv(var, raising=False)
    options = split_forks(None, root)
    assert options is not None and len(options) == 1, "only the unsplit arm may survive the residence refusal"
    monkeypatch.setenv("EMMY_REDUCE", "g2k")
    with pytest.raises(ValueError, match="cannot strip"):
        split_forks(None, root)


@pytest.mark.parametrize(
    "code",
    [
        "(x - x.max(-1, keepdim=True).values).exp().sum(-1)",
        "x.exp().sum(-1)",
        "w = torch.randn(512, 8, dtype=torch.float16); (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()) @ w",
        "w = torch.randn(512, 8, dtype=torch.float16); x @ w",
    ],
)
def test_a_fold_over_a_whole_row_statistic_splits(code, monkeypatch) -> None:
    """A statistic of the row walks an axis of its own, so a slice of the fold's axis leaves it whole."""
    from types import SimpleNamespace

    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline import LOOP_PASSES
    from emmy.compiler.pipeline.passes.tile._split import split_forks

    lowered = Pipeline.build(LOOP_PASSES).run(graph_from_code(f"x = torch.randn(4, 512, dtype=torch.float16); {code}")[0], ctx=_CTX)
    lifted = Pipeline.build(["tile/lift"], select={"lift", "twisted"}).run(lowered, ctx=_CTX)
    ((node_id, tile),) = [(node.id, node.op) for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    root = SimpleNamespace(op=tile, id=node_id)
    for var in ("EMMY_REDUCE", "EMMY_WORK"):
        monkeypatch.delenv(var, raising=False)
    options = split_forks(None, root)
    assert options is not None and len(options) > 1
    monkeypatch.setenv("EMMY_REDUCE", "g4k")
    assert len(split_forks(None, root)) == 1, "the pinned split is the one arm"


def test_a_split_sum_reads_the_maximum_of_the_whole_row(monkeypatch) -> None:
    from emmy.commands.trace import graph_from_code

    monkeypatch.setenv("EMMY_REDUCE", "g4k")
    # A sum of distances from the maximum, with no exponential, is no softmax carrier.
    code = "x = torch.randn(4, 512, dtype=torch.float16); (x - x.max(-1, keepdim=True).values).abs().sum(-1)"
    partial, _merge = _tile_pieces(graph_from_code(code)[0])
    tile = partial.scheduled()

    def folds(term) -> list[Fold]:
        return [term, *(fold for edge in term.operands if isinstance(edge, Fold) for fold in folds(edge))]

    extents = {axis.name: axis.extent.as_static() for axis in tile.axes}
    assert [extents[fold.axis] for fold in folds(tile.op) if fold.axis is not None] == [128, 512]


def test_a_split_sum_over_the_maximum_of_the_whole_row_computes_the_sum(monkeypatch) -> None:
    """The maximum of a row lies in one of its four parts, so a part that took its own would sum other distances."""
    import numpy as np

    from emmy.commands.trace import graph_from_code
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline import LOOP_PASSES

    code = "x = torch.randn(4, 512, dtype=torch.float16); (x - x.max(-1, keepdim=True).values).abs().sum(-1)"
    monkeypatch.setenv("EMMY_PLACE", "fuse")
    monkeypatch.setenv("EMMY_REDUCE", "g4k")
    graph = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph_from_code(code)[0], ctx=_CTX)
    kernels = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
    assert len(kernels) == 2, "the partial sums, and their sum"
    for node in kernels:
        node.op = LoopOp(body=node.op.loop_body)
    x = np.random.default_rng(0).standard_normal((4, 512)).astype(np.float16)
    backend = NumpyBackend()
    (got,) = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x})[0].outputs.values()
    wide = x.astype(np.float32)
    want = np.abs(wide - wide.max(-1, keepdims=True)).sum(-1)
    np.testing.assert_allclose(got.reshape(4), want, rtol=5e-3)


def test_a_split_piece_computes_a_per_chunk_statistic_once_a_block(monkeypatch) -> None:
    """A block that lies inside one chunk reads the chunk by the block's coordinate alone in the form a tier takes,
    so the tier computes the chunk's statistic once a block. Read at ``(length * block + k) / chunk`` it moved with
    every position, and the piece computed the statistic again for each."""
    from emmy.commands.trace import graph_from_code

    monkeypatch.setenv("EMMY_REDUCE", "g8k")
    code = (
        "x = torch.randn(4, 4, 512, dtype=torch.float16); w = torch.randn(2048, 8, dtype=torch.float16); "
        "(x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).reshape(4, 2048) @ w"
    )
    partial, _merge = _tile_pieces(graph_from_code(code)[0])
    tile = partial.scheduled()
    block, row, _column = tile.place.free
    assert re.search(rf"load x\[{row.name}, {block.name} / 2, \w+\]", tile.pretty_body())
    # The statistic says so too: a tier puts ahead of its staging loop only what does not name the block's axis.
    statistic = tile.op.operands[0].operands[0]
    assert sorted(map(str, statistic.free_axes)) == sorted((block.name, row.name))


@pytest.mark.parametrize("stat_axis", ["k", "r"])
def test_a_contraction_statistic_must_not_share_the_sliced_axis(stat_axis, monkeypatch) -> None:
    """A cut piece can reuse one axis name for two lexical binders. Its statistic must stay whole."""
    from types import SimpleNamespace

    from emmy.compiler.pipeline.passes.tile._split import split_forks
    from tests.compiler.terms import projection, reduction, slab

    m, n, k, r = (Axis(name, Dim(extent)) for name, extent in (("m", 4), ("n", 8), ("k", 512), ("r", 512)))
    stat = reduction(
        stat_axis,
        (slab("s", "x", "m", stat_axis),),
        parse_body("stat__v = multiply(s, s)"),
        ("stat",),
    )
    normalized = projection(
        (slab("xv", "x", "m", "k"), stat),
        parse_body("scaled = divide(xv, stat)"),
    )
    fold = contraction(k, normalized, (slab("wv", "w", "k", "n"), "acc"))
    assert fold.as_contraction() is not None
    tile = TileOp(op=fold, place=Placement(free=(m, n)), axes=(m, n, k, r))
    root = SimpleNamespace(op=tile, id="out")
    for var in ("EMMY_REDUCE", "EMMY_WORK"):
        monkeypatch.delenv(var, raising=False)
    assert (len(split_forks(None, root)) > 1) == (stat_axis != "k")
    monkeypatch.setenv("EMMY_REDUCE", "g4k")
    if stat_axis == "k":
        with pytest.raises(ValueError, match="reduces the split axis itself"):
            split_forks(None, root)
    else:
        assert len(split_forks(None, root)) == 1


def test_a_twisted_carrier_split_partial_binds_a_tensor_core_tile() -> None:
    """The key-range split of a fused attention kernel (FlashAttention-2's split-KV): the partial
    stores the carrier's three states — pivot, denominator, expectation — to the workspace, so the
    chunk tier must write its per-row states whole, broadcast into a fragment, beside the
    expectation's own fragment. Before, that write fell the partial to scalar tiles."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    q, kv = "torch.randn(1, 16, 1, 64, dtype=torch.float16)", "torch.randn(1, 2, 256, 64, dtype=torch.float16)"
    code = (
        f"q={q}; k={kv}; v={kv}; F.scaled_dot_product_attention(q.reshape(1, 2, 8, 1, 64), k.reshape(1, 2, 1, 256, 64), "
        "v.reshape(1, 2, 1, 256, 64), is_causal=False).reshape(1, 16, 1, 64)"
    )
    pins = {
        "PLACE": "fuse",
        "REDUCE@map.1/twist": "g2k",
        "TILE@twist": "mma_m16n8k16_f16_f32/f1x8/k2",
        "TILE@twist.1/inner": "mma_m16n8k16_f16_f32/f1x4",
        "STAGE@twist": "d2/smem-async",
        "STAGE@twist.1/inner": "",
        "WORK": "w1x1",
    }
    with pinned_knobs(pins):
        _, kernels = compile_with_kernels(graph_from_code(code)[0], ctx=_CTX)
    partial = next(kernel for nid, kernel in kernels.items() if nid.endswith("__partial"))
    assert len(kernels) == 2, sorted(kernels)
    assert _folds_on_the_chunk_tier(partial), "the partial folds its key slice on the chunk tier"
    # A per-row state reaches the workspace as a fragment its two row registers are broadcast into.
    whole = {
        arg.names for apply in statements(partial, FragmentApply) if apply.op.name == "copy" for arg in apply.args if arg.kind == "row"
    }
    states = {top.removesuffix("__r0_0") for top, _ in whole}
    assert len(states) == 2, "the pivot and denominator each keep a per-row register"
    assert whole == {(f"{state}__r0_0", f"{state}__r0_1") for state in states}, "each state reaches the workspace whole"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, mask-range): a causal mask no longer bounds the range of the sum it guards, so a split "
        "of 512 keys folds 256 a part where main folds 64; the mask itself is right"
    ),
)
def test_a_causal_split_piece_masks_its_absolute_key_on_the_chunk_tier() -> None:
    """A key split's piece reads the absolute key through its partition coordinate; the chunk tier reads that
    coordinate as uniform over the CTA, like the batch axes, so the sliced causal mask lands as the coordinate mask the
    tier evaluates per element — before, the partition in the predicate refused every causal split off the tier."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    q, kv = "torch.randn(1, 16, 128, 64, dtype=torch.float16)", "torch.randn(1, 2, 512, 64, dtype=torch.float16)"
    code = (
        f"q={q}; k={kv}; v={kv}; F.scaled_dot_product_attention(q.reshape(1, 2, 8, 128, 64), k.reshape(1, 2, 1, 512, 64), "
        "v.reshape(1, 2, 1, 512, 64), is_causal=True).reshape(1, 16, 128, 64)"
    )
    pins = {
        "PLACE": "fuse",
        "REDUCE@map.1/twist": "g2k",
        "TILE@twist": "mma_m16n8k16_f16_f32/f1x16/k4",
        "TILE@twist.1/inner": "mma_m16n8k16_f16_f32/f1x8",
        "STAGE@twist": "",
        "STAGE@twist.1/inner": "",
        "WORK": "w4x1",
    }
    with pinned_knobs(pins):
        _, kernels = compile_with_kernels(graph_from_code(code)[0], ctx=_CTX)
    partial = next(kernel for nid, kernel in kernels.items() if nid.endswith("__partial"))
    assert len(kernels) == 2, sorted(kernels)
    assert _folds_on_the_chunk_tier(partial), "the partial folds its key slice on the chunk tier"
    # The mask is a predicate over each element's coordinates: its key is the chunk's column past the slice's base.
    masks = [text(Body([apply])) for apply in statements(partial, FragmentApply) if any(arg.kind == "coord" for arg in apply.args)]
    # 128 queries fold no key past the first 128 of the 512, so the key axis is 128 long and a partition holds 64.
    absolute = all(re.search(r"__frow - 64 \* _a\d+_ks < __fcol", mask) and re.search(r"col_base=a\d+__ck", mask) for mask in masks)
    assert masks and absolute, "the mask compares the slice's absolute key, 64 keys per partition"


@pytest.mark.parametrize(
    ("operation", "args", "expected"),
    [
        ("divide", ("state", "count"), True),
        ("divide", ("count", "state"), False),
        ("divide", ("state", "state"), False),
        ("multiply", ("state", "count"), True),
        ("multiply", ("count", "state"), True),
        ("multiply", ("state", "state"), False),
        ("add", ("state", "count"), False),
    ],
)
def test_projection_distributes(operation, args, expected):
    from emmy.compiler.pipeline.passes.tile._split import projection_distributes

    body = list(parse_body(f"scaled = {operation}({', '.join(args)})\nout[] = scaled"))
    assert projection_distributes(body, ("state",)) is expected


@pytest.mark.parametrize("count,expected", [("1024.0", True), ("size", True), ("state", False)])
def test_projection_distributes_with_a_state_independent_binding(count, expected):
    from emmy.compiler.pipeline.passes.tile._split import projection_distributes

    body = list(parse_body(f"let f32 count = {count}\nscaled = divide(state, count)\nout[] = scaled"))
    assert projection_distributes(body, ("state",)) is expected


@pytest.mark.parametrize("dtype,expected", [("f32", True), ("i32", False), ("i64", False), ("bool", False)])
def test_a_projection_to_a_whole_number_does_not_distribute(dtype, expected):
    """The parts of ``x.sum(-1).int()``, each cut to a whole number, do not add up to the sum cut to one."""
    from emmy.compiler.pipeline.passes.tile._split import projection_distributes

    body = list(parse_body(f"{dtype} whole = state\nf32 back = whole\nout[] = back"))
    assert projection_distributes(body, ("state",)) is expected


@pytest.mark.parametrize(
    "beside,expected",
    [
        ("scaled = multiply(state, count)\nother[] = scaled", True),
        ("root = sqrt(state)\nother[] = root", False),
        ("other[] = count", False),
        ("for i in 0..4:\n  other[i] = state", False),
    ],
)
def test_every_store_of_a_projection_has_to_distribute(beside, expected):
    from emmy.compiler.pipeline.passes.tile._split import projection_distributes

    body = list(parse_body(f"out[] = state\n{beside}"))
    assert projection_distributes(body, ("state",)) is expected


def test_a_pinned_atomic_split_of_a_sum_stored_whole_is_refused() -> None:
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph = graph_from_code("torch.randn(4, 1024).sum(-1).int()")[0]
    with pinned_knobs({"PLACE": "fuse", "REDUCE": "g2a"}), pytest.raises(ValueError, match="must distribute over the add"):
        compile_with_kernels(graph, ctx=_CTX)
