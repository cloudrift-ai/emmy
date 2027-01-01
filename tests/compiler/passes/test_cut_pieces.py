"""The pieces of a cut: the output regions a kernel with independent stores offers, the pins that name a piece, the
full-projection cut, the restamp of nested cuts, and the cross-CTA splits of a cut kernel set."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.backend.cuda.backend import CudaBackend
from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.ir.frontend.ir import SdpaOp, SoftmaxOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.stmt import Accum, Call, Load, Select, Statement, Write, parse_body, written_out
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, TILE_PASSES, Match, Pipeline, Rule
from emmy.compiler.pipeline.knob import kernel_scoped, pinned_kernel
from emmy.compiler.pipeline.passes.tile._subroutine import (
    PIECE,
    Seam,
    _ahead_of_a_sweep,
    cuttable_seams,
    full_projection_seams,
    outlined,
    realize,
    reduction,
    stored_as,
)
from emmy.compiler.pipeline.pipeline import ForkPoint, Run, _is_structural_option, _structural_domain
from emmy.compiler.pipeline.search.db import RoutingRow, can_price, left_text
from emmy.compiler.pipeline.search.golden import Measurements, Row, mint, restamp
from emmy.compiler.pipeline.search.pins import (
    pinned_knobs,
    spelled_arm,
    tracking_place_keys,
    unmatched_place_pins,
    unreproducible_pin_flag,
)
from tests.compiler.helpers import case_target_tile, direct_classic_leaf, inventory_document, requires_cuda
from tests.compiler.terms import contraction, slab

_CTX = Context.from_target((12, 0))
_CUT = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut")


def _input(graph: Graph, name: str, shape, dtype="f16") -> None:
    graph.add_node(InputOp(), [], Tensor(name, shape, dtype), node_id=name)


def _stmt(text: str) -> Statement:
    """The one statement ``text`` spells."""
    (stmt,) = parse_body(text)
    return stmt


def _lifted(body: str, inputs: dict, outputs: dict, dtype: str = "f16", *, stored: str | None = None) -> tuple[Graph, Node]:
    """The kernel the Loop ``body`` spells, lifted: its graph and its node, as the cut pass is offered them. A seam is a
    subroutine of the Loop body the lift keeps, so a kernel with seams is written as that body. Its buffers are
    ``dtype``, its outputs ``stored`` where that is another."""
    graph = Graph()
    for name, shape in inputs.items():
        _input(graph, name, shape, dtype)
    ports = tuple(Tensor(name, shape, stored or dtype) for name, shape in outputs.items())
    graph.add_node(LoopOp(body=parse_body(body)), list(inputs), outputs=ports, node_id=ports[0].name)
    graph.inputs, graph.outputs = list(inputs), list(outputs)
    lifted = Pipeline.build(["tile/lift"]).run(graph, ctx=_CTX)
    (node,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    node.op = node.op.with_io(lifted, node)
    return lifted, node


def _is_reduction(seam: Seam) -> bool:
    """Whether ``seam`` is a subroutine whose value is a reduction, as it is folded or as its reader rounds it."""
    return seam.target is not None and reduction(seam.target) is not None


def _match(graph: Graph, node: Node) -> Match:
    return Match(graph=graph, root_node_id=node.id, rule=Rule(name="test", pattern=[]))


def _sdpa_graph() -> Graph:
    graph = Graph()
    for name in ("q", "k", "v"):
        _input(graph, name, (1, 2, 8, 16))
    graph.add_node(SdpaOp(), ["q", "k", "v"], Tensor("out", (1, 2, 8, 16), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["q", "k", "v"], ["out"]
    return graph


def _softmax_graph() -> Graph:
    graph = Graph()
    _input(graph, "x", (4, 32))
    graph.add_node(SoftmaxOp(axis=-1), ["x"], Tensor("out", (4, 32), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    return graph


def _lower(graph: Graph, placement: dict[str, str], ctx: Context = _CTX) -> Graph:
    """``graph`` lowered under ``placement`` for ``ctx``'s card: a test that runs the kernels names the card it runs
    on."""
    with pinned_knobs(placement):
        lowered, _ = Run(Pipeline.build(CUDA_PASSES), ctx).resolve(graph, direct_classic_leaf)
    lowered.validate()
    return lowered


def _case_match(case: str) -> tuple[Match, Graph]:
    """A one-node match on a corpus case's lifted target — the fork point the cut pass rewrites."""
    tile = case_target_tile(case)
    graph = Graph()
    for name, tensor in tile.inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    primary = next(iter(tile.outputs))  # addressed by its primary output, as a graph node is
    graph.add_node(tile, list(tile.inputs), tile.outputs[primary], node_id=primary)
    return _match(graph, graph.nodes[primary]), graph


def _sdpa_document(gpu_name: str | None = None):
    """The sdpa program's inventory on a 12.0 card: one target kernel, one traced-only row."""
    return inventory_document(_sdpa_graph(), (12, 0), gpu_name=gpu_name)


def _routed(document, arm: dict, *, measured: bool = True, target=None):
    """``document`` with the decision ``arm`` taken on its target and recorded as the DB holds it: the routing row, the
    pieces it minted, and a row per piece (measured at one microsecond when ``measured``)."""
    if target is None:
        [target] = document.targets()
    probe = RoutingRow(target.ref, arm, ("a piece",))
    ctx = Context.from_target((12, 0), gpu_name=document.gpu_name or None)
    taken = [kernels for route, _same, kernels in mint(target, [probe], ctx) if route is probe]
    if not taken:
        return document, None
    pieces = [document.add_kernel(piece) for piece in taken[0]]
    route = RoutingRow(target.ref, dict(arm), tuple(piece.ref for piece in pieces))
    document.add_routing(route)
    stand_in = Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="torch") if measured else None
    for piece in pieces:
        document.rows.append(Row(name=f"sdpa.{piece.exact_identity[:12]}", kernel=piece.ref, knobs={}, measurements=stand_in))
    return document, route


_ROUTING_CARD = "NVIDIA GeForce RTX 5090"


def _norm_residual_graph(squared: str = "y.pow(2)") -> Graph:
    """``y = x @ w`` read twice: under the norm's statistic reduce and at the residual add — the
    shape of a fused decoder half, whose o_proj result feeds the post-attention norm and the
    residual stream. ``squared`` is what the statistic averages."""
    from emmy.commands.trace import graph_from_code

    code = (
        f"(lambda y: y * torch.rsqrt({squared}.mean(-1, keepdim=True) + 1e-6) + y)"
        "(torch.matmul(torch.randn(16, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16)))"
    )
    return graph_from_code(code)[0]


def _matmul(tile: TileOp) -> Seam:
    """The matmul of the norm-and-residual kernel among its seams: its one reduction over rows and columns."""
    (seam,) = [seam for seam in cuttable_seams(tile) if _is_reduction(seam) and len(seam.target.params) == 2]
    return seam


def _lifted_parent(graph: Graph) -> TileOp:
    """The one fused kernel of ``graph`` as the cut pass first sees it."""
    lowered = Pipeline.build(LOOP_PASSES).run(graph, ctx=_CTX)
    lifted = Pipeline.build(["tile/lift"], select={"lift", "twisted"}).run(lowered, ctx=_CTX)
    (tile,) = [node.op for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    return tile


def test_a_scalar_operand_is_no_seam() -> None:
    """A value uniform over the kernel — an sdpa scale beside its mask fill — offers no cut. The
    piece would be a kernel writing scalars to a workspace so its reader could read them back, and
    a seam nothing realizes costs the greedy an arm per rank."""
    _, node = _lifted(
        """
for m in 0..8:
  for n in 0..8:
    for k in 0..8:
      qv = load q[m, k]
      kv = load k[n, k]
      p = multiply(qv, kv)
      acc <- add(acc, p) over k
    s0 = load sdpa_scale[0]
    s1 = load sdpa_mask_fill[0]
    v0 = multiply(acc, s0)
    v1 = add(v0, s1)
    out[m, n] = v1
""",
        {"q": (8, 8), "k": (8, 8), "sdpa_scale": (1,), "sdpa_mask_fill": (1,)},
        {"out": (8, 8)},
    )
    (scores,) = cuttable_seams(node.op)
    assert _is_reduction(scores) and set(scores.target.buffers) == {"q", "k"}


def test_every_seam_is_an_unpinned_arm() -> None:
    """The unpinned fork offers every cuttable seam as its own structural arm, spelled by the same key the pin path
    resolves, in the order of the walk."""
    match, graph = _case_match("attention/rmsnorm-qk-sdpa-composed-cut.json")
    node = next(node for node in graph.nodes.values() if isinstance(node.op, TileOp))
    options = _CUT.rewrite(match, node)
    arms = [dict(option.knobs) for option in options if "cut" in option.knobs.values()]
    seams = cuttable_seams(node.op)
    assert len(seams) > 1 and [set(arm) for arm in arms] == [{seam.spelling} for seam in seams]


# ---- the output regions ----------------------------------------------------------------------- #


def _mimo_case(case: str) -> tuple[Graph, Node]:
    """A corpus case's multi-output target as a graph node carrying ALL of its output ports.

    ``_case_match`` keeps one port, which is enough for a single-output target; an output region
    hands ports between pieces, so this one has to declare them."""
    tile = case_target_tile(case)
    graph = Graph()
    for name, tensor in tile.inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    primary, *others = tile.outputs
    graph.add_node(tile, list(tile.inputs), outputs=tuple(tile.outputs[name] for name in (primary, *others)), node_id=primary)
    return graph, graph.nodes[primary]


def _region(tile: TileOp, output: str) -> Seam:
    """The output region of ``tile``'s kernel that takes ``output``."""
    (seam,) = [seam for seam in cuttable_seams(tile) if output in seam.outputs]
    return seam


def _piece_ops(fragment: Graph) -> list[TileOp]:
    return [node.op for node in fragment.nodes.values() if isinstance(node.op, TileOp)]


def _grid(piece: TileOp) -> list[int]:
    """The extents of the grid axes ``piece`` binds. Formed as its own kernel, a piece names its axes afresh, so the
    grid is read by extent."""
    return [axis.extent.as_static() for axis in piece.place.free]


def test_two_outputs_that_share_a_value_are_one_region_until_it_is_cut() -> None:
    """The NVFP4 encode stores one scale per block of 16 features and the codes of the block's features, which read
    that scale. The two stores stand under one loop over the blocks, and the kernel computes each scale once, so they
    are one region. A cut of the scale leaves two that share nothing, and each is a kernel's own again."""
    _, node = _mimo_case("fused/nvfp4-gate-up-requant-place-cut.json")

    assert sorted(_grid(node.op)) == [32, 128]
    assert not [seam for seam in cuttable_seams(node.op) if seam.outputs]
    body = outlined(node.op)
    (stored,) = [write.value for write in body.iter_of_type(Write) if write.output == "mul_static_fp4_scale_bits"]
    (scale,) = [call.target for call in body.iter_of_type(Call) if call.name == stored]
    (seam,) = [seam for seam in cuttable_seams(node.op) if seam.target == scale]
    (rest,) = [piece for piece in _piece_ops(realize(node, (seam,))) if len(piece.output_specs) == 2]
    assert len([seam for seam in cuttable_seams(rest) if seam.outputs]) == 2


def test_an_output_region_cut_leaves_single_output_pieces_that_promote() -> None:
    """Realizing it gives two kernels, each writing ONE of the kernel's own outputs — no workspace
    between them — and each binding the sweep its store rides as a grid axis. Rank two is what the
    contraction sites need to name an ``(m, n)`` pair at all."""
    _, node = _requant_kernel()
    fragment = realize(node, (_region(node.op, _CODES),))
    pieces = [piece for piece in fragment.nodes.values() if isinstance(piece.op, TileOp)]

    assert len(pieces) == 2
    assert sorted(fragment.outputs) == ["codes__placed", "scales__placed"]
    for piece in pieces:
        assert set(piece.inputs) <= set(node.inputs), f"{piece.id} reads a workspace"
        assert len(piece.op.output_specs) == 1
        assert len(piece.op.place.free) >= 2, f"{piece.id} kept a rank-1 placement"
        assert not any(spec.sweep for spec in piece.op.output_specs), f"{piece.id} still sweeps its store"
    # The codes' column may be one axis or the block and the place in it, whose statistic they divide by.
    cells = {math.prod(_grid(piece.op)) for piece in pieces}
    assert cells == {128 * 128, 8 * 128}, "each piece binds its OWN store's width, not the other's"


def test_an_output_region_is_numbered_by_the_role_its_buffer_fills_not_by_its_name() -> None:
    """Two kernels of one identity name one cut by one seam: ``store.<n>`` is the region of the buffer that fills
    the ``n``-th output role of the identity, whatever the buffers are called. A cut piece's outputs are workspaces
    named by a digest of its parent, so one piece reached from two targets stores its values in another order from
    each; numbered by that order, one name meant two cuts, and the two targets' records wrote decisions that
    contradict each other on one kernel (the RTX 5090 golden's k_cfbd82666734)."""

    def kernel(names: tuple[str, str, str]) -> TileOp:
        body = "for m in 0..16:\n" + "".join(
            f"""
  for k in 0..128:
    v{row} = load x[{row}, 128 * m + k]
    sq{row} = multiply(v{row}, v{row})
    acc{row} <- add(acc{row}, sq{row}) over k
  {name}[m] = acc{row}
"""
            for row, name in enumerate(names)
        )
        return _lifted(body, {"x": (3, 2048)}, {name: (16,) for name in sorted(names)})[1].op

    one, other = kernel(("b", "c", "a")), kernel(("a", "b", "c"))
    assert one.identity_key(with_io=True) == other.identity_key(with_io=True)

    def rows(tile: TileOp, names: tuple[str, str, str]) -> dict[str, int]:
        return {seam.spelling: names.index(seam.outputs[0]) for seam in cuttable_seams(tile) if seam.outputs}

    assert len(rows(one, ("b", "c", "a"))) == 3
    assert rows(one, ("b", "c", "a")) == rows(other, ("a", "b", "c"))


def test_a_subroutine_seam_is_named_alike_whatever_its_buffers_are_called() -> None:
    """Two kernels of one identity offer one set of subroutine seams. A subroutine is named by its content, and the
    form of that content orders what commutes by name: formed over the buffers' own names, a projection whose weight
    sorts after its other operand took another name than its sibling, so the kernel that reads ``v_a`` offered a seam
    the one that reads ``q_a`` did not, and a decision recorded on one named no seam of the other (the A100 golden's
    k_6051f232685b)."""

    def kernel(weights: tuple[str, str]) -> TileOp:
        body = "for m in 0..16:\n" + "".join(
            f"""
  for n{at} in 0..8:
    for k in 0..128:
      v{at} = load r[m, k]
      w{at} = load {weight}[k, n{at}]
      p{at} = multiply(v{at}, w{at})
      acc{at} <- add(acc{at}, p{at}) over k
    sq{at} = multiply(acc{at}, acc{at})
    out{at}[m, n{at}] = sq{at}
"""
            for at, weight in enumerate(weights)
        )
        return _lifted(body, {"r": (16, 128), **{weight: (128, 8) for weight in weights}}, {"out0": (16, 8), "out1": (16, 8)})[1].op

    one, other = kernel(("k_a", "q_a")), kernel(("k_a", "v_a"))
    assert one.identity_key(with_io=True) == other.identity_key(with_io=True)

    def roles(tile: TileOp) -> dict[str, tuple[int, ...]]:
        listed = tile.canonical_buffers()
        return {seam.spelling: tuple(sorted(map(listed.index, seam.target.buffers))) for seam in cuttable_seams(tile) if seam.target}

    assert len(roles(one)) == 2
    assert roles(one) == roles(other)


def test_peeling_all_but_one_output_leaves_every_piece_single_output() -> None:
    """Three outputs on three widths: peeling TWO of them in one decision has to leave the sibling
    holding the third, not nothing. The serving post blocks that emit codes, block scales and a mean
    take this shape, and one peel there would still leave a two-output sibling."""
    widths = {"wide": 16, "mid": 8, "narrow": 4}
    body = "for m in 0..8:\n" + "".join(
        f"""
  for n_{out} in 0..{width}:
    for k in 0..16:
      a_{out} = load a[m, k]
      b_{out} = load {out}_w[k, n_{out}]
      p_{out} = multiply(a_{out}, b_{out})
      {out}_acc <- add({out}_acc, p_{out}) over k
    {out}[m, n_{out}] = {out}_acc
"""
        for out, width in widths.items()
    )
    _, root = _lifted(
        body,
        {"a": (8, 16), **{f"{out}_w": (16, width) for out, width in widths.items()}},
        {out: (8, width) for out, width in widths.items()},
    )
    regions = [seam for seam in cuttable_seams(root.op) if seam.outputs]
    assert sorted(seam.outputs for seam in regions) == [("mid",), ("narrow",), ("wide",)], "each store shares nothing: a region each"

    fragment = realize(root, tuple(regions[:2]))
    pieces = _piece_ops(fragment)

    assert len(pieces) == 3, "two peeled pieces and the sibling that keeps the third output"
    assert all(len(op.output_specs) == 1 for op in pieces)
    assert {_grid(op)[-1] for op in pieces} == {16, 8, 4}, "each piece binds its own width"


def _epilogue_kernel(shared: bool) -> tuple[Graph, Node]:
    """Two stores, each of a contraction's negation.

    Both NVFP4 encode shapes store a value per branch with nothing after it. This shape gives each
    store an epilogue: a statement per store over a contraction of its own width when ``shared`` is
    false, and one negated contraction both stores read when it is true: the second store reads its
    exponential, so cut apart, each piece would compute the contraction."""
    if shared:
        second = """
    narrow_out = exp(wide_out)
    narrow[m, n] = narrow_out
"""
    else:
        second = """
  for n2 in 0..4:
    for k in 0..8:
      cv = load c[m, k]
      dv = load d[k, n2]
      p2 = multiply(cv, dv)
      second <- add(second, p2) over k
    narrow_out = negative(second)
    narrow[m, n2] = narrow_out
"""
    body = f"""
for m in 0..8:
  for n in 0..16:
    for k in 0..8:
      av = load a[m, k]
      bv = load b[k, n]
      p = multiply(av, bv)
      first <- add(first, p) over k
    wide_out = negative(first)
    wide[m, n] = wide_out
{second}"""
    inputs = {"a": (8, 8), "b": (8, 16)} if shared else {"a": (8, 8), "b": (8, 16), "c": (8, 8), "d": (8, 4)}
    return _lifted(body, inputs, {"wide": (8, 16), "narrow": (8, 16) if shared else (8, 4)})


def test_an_output_region_piece_takes_the_epilogue_statements_its_store_reads() -> None:
    """The kernel's body divides with the outputs: each piece keeps the statements only its own store
    reads, so it still computes the value it writes."""
    _, node = _epilogue_kernel(shared=False)
    assert [seam.outputs for seam in cuttable_seams(node.op) if seam.outputs] == [("wide",), ("narrow",)]

    fragment = realize(node, (_region(node.op, "wide"),))
    wide = fragment.nodes["wide__placed"]
    assert wide.inputs == ["a", "b"], "the piece takes its OWN branch, not the sibling's"
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((8, 8)).astype(np.float16), rng.standard_normal((8, 16)).astype(np.float16)
    np.testing.assert_allclose(wide.op.loop.forward(a, b), -(a.astype(np.float32) @ b.astype(np.float32)), rtol=1e-2, atol=1e-2)


def test_an_output_region_piece_carries_its_epilogue_into_a_lowerable_kernel() -> None:
    """Realizing it: two single-output kernels, each rank two, each still computing its epilogue."""
    _, node = _epilogue_kernel(shared=False)
    fragment = realize(node, (_region(node.op, "wide"),))
    pieces = {piece.id: piece.op for piece in fragment.nodes.values() if isinstance(piece.op, TileOp)}

    assert sorted(pieces) == ["narrow__placed", "wide__placed"]
    assert _grid(pieces["wide__placed"]) == [8, 16]
    assert _grid(pieces["narrow__placed"]) == [8, 4]
    for name, piece in pieces.items():
        stored = {value for spec in piece.output_specs for value in spec.write.values}
        defined = {name for stmt in piece.op.lower(axes=piece.axes) for name in stmt.defines()}
        assert stored <= defined, f"{name} stores a value its term never defines: {sorted(stored - defined)}"


def test_a_shared_epilogue_statement_refuses_the_output_region_cut() -> None:
    """One statement both stores read belongs to no single piece: the two stores are one region, and a kernel of one
    region offers none — its pieces would each compute the shared value."""
    _, node = _epilogue_kernel(shared=True)

    assert not [seam for seam in cuttable_seams(node.op) if seam.outputs]


# ---- the full-projection cut --------------------------------------------------------------------- #


#: The gate and the up contraction of a serving MLP and their product, stored as codes over its block's largest
#: magnitude; the block is 16 features of the row ``m``.
_REQUANT_CODES = """
for m in 0..128:
  for n in 0..128:
    for k in 0..256:
      xv = load x[m, k]
      gv = load p_gate_weight[k, n]
      gp = multiply(xv, gv)
      gate <- add(gate, gp) over k
    for k2 in 0..256:
      xu = load x[m, k2]
      uv = load p_up_weight[k2, n]
      u = multiply(xu, uv)
      up <- add(up, u) over k2
    product = multiply(gate, up)
    for r in 0..16:
      for k3 in 0..256:
        xg = load x[m, k3]
        gw = load p_gate_weight[k3, 16 * (n / 16) + r]
        gq = multiply(xg, gw)
        gate2 <- add(gate2, gq) over k3
      for k4 in 0..256:
        xw = load x[m, k4]
        uw = load p_up_weight[k4, 16 * (n / 16) + r]
        uq = multiply(xw, uw)
        up2 <- add(up2, uq) over k4
      element = multiply(gate2, up2)
      magnitude = abs(element)
      scale <- maximum(scale, magnitude) over r
    code = divide(product, scale)
    codes[m, n] = code
"""

_REQUANT_IO = {"x": (128, 256), "p_gate_weight": (256, 128), "p_up_weight": (256, 128)}


def _requant_kernel() -> tuple[Graph, Node]:
    """The requant codes and the block magnitude stored beside them: a projection that owns more outputs than the
    binder can bind. The two stores read the same reductions and share nothing past them."""
    return _lifted(
        _REQUANT_CODES
        + """
  for b in 0..8:
    for r2 in 0..16:
      for k5 in 0..256:
        xh = load x[m, k5]
        gh = load p_gate_weight[k5, 16 * b + r2]
        gg = multiply(xh, gh)
        gate3 <- add(gate3, gg) over k5
      for k6 in 0..256:
        xv3 = load x[m, k6]
        uh = load p_up_weight[k6, 16 * b + r2]
        ug = multiply(xv3, uh)
        up3 <- add(up3, ug) over k6
      element3 = multiply(gate3, up3)
      magnitude3 = abs(element3)
      scale3 <- maximum(scale3, magnitude3) over r2
    scales[m, b] = scale3
""",
        _REQUANT_IO,
        {"codes": (128, 128), "scales": (128, 8)},
    )


def _requant_beside_a_row_maximum() -> tuple[Graph, Node]:
    """The requant codes beside the largest gate value of each row. Nothing else reads the block, so the codes keep
    their column whole and read the block magnitude through the quotient ``n / 16``: each block's 16 cells call it."""
    return _lifted(
        _REQUANT_CODES
        + """
  for c in 0..128:
    for k7 in 0..256:
      xr = load x[m, k7]
      gr = load p_gate_weight[k7, c]
      gz = multiply(xr, gr)
      g7 <- add(g7, gz) over k7
    top <- maximum(top, g7) over c
  rows[m] = top
""",
        _REQUANT_IO,
        {"codes": (128, 128), "rows": (128,)},
    )


#: The codes the requant kernel stores; its other output is the block scales.
_CODES = "codes"

#: A subroutine key no kernel offers.
_NO_SEAM = "s_0123456789ab"


def _cut_arms(graph: Graph, node) -> list:
    """The unpinned placement fork's cut arms on ``node``, each paired with its knob row."""
    return [(option, dict(option.knobs)) for option in _CUT.rewrite(_match(graph, node), node) if "cut" in option.knobs.values()]


def _composed_arm(graph: Graph, node):
    """The one arm that cuts the FULL projection: its knob row marks every output region ``cut``."""
    regions = {seam.spelling for seam in cuttable_seams(node.op) if seam.outputs}
    composed = [(option, knobs) for option, knobs in _cut_arms(graph, node) if len(knobs) > 1 and regions <= set(knobs)]
    assert len(composed) == 1, f"expected one full-projection arm, got {[sorted(knobs) for _, knobs in composed]}"
    return composed[0]


def _contractions(tile: TileOp) -> int:
    """How many contractions the kernel's term holds."""
    from emmy.compiler.ir.tile.path import sites  # noqa: PLC0415

    return sum(site.node.as_contraction() is not None for site in sites(tile.op))


def _first(tile: TileOp) -> Seam:
    """The first subroutine seam of ``tile``'s kernel, in the walk's order."""
    return next(seam for seam in cuttable_seams(tile) if seam.target is not None)


def _site(seam: Seam) -> str:
    """``seam`` as a kernel pin names it after the kernel: ``PLACE@<kernel name>/<site>``."""
    return "/" + seam.spelling.removeprefix("PLACE@")


def _cuts(trace) -> list[dict]:
    """The cut decisions of a resolution, in order."""
    return [decision.knob_delta for decision in trace if "cut" in decision.knob_delta.values()]


def _named(fork, pins: dict[str, str]) -> bool:
    """Whether ``pins`` address the fork's kernel: a kernel pin naming it, else, for a kernel no cut minted, a pin
    every kernel reads; a piece of a cut is past those."""
    if any(pinned_kernel(key) == fork.root_op.name for key in pins):
        return True
    return not fork.match.root.hints.has(PIECE) and any(not kernel_scoped(key) for key in pins)


def _pinned_requant_cut(pins: dict[str, str], *, allow_unpinned: bool = False):
    result, trace, unmatched = _pinned_requant_graph(pins, allow_unpinned=allow_unpinned)
    return _piece_ops(result), trace, unmatched


def _pinned_requant_graph(pins: dict[str, str], *, allow_unpinned: bool = False):
    graph, root = _requant_kernel()
    graph.inputs, graph.outputs = list(root.inputs), list(root.buffer_names())

    def decide(fork):
        if _structural_domain(fork.options) == ("PLACE",) and not allow_unpinned and _named(fork, pins):
            assert len(fork.options) == 1, f"{fork.node_id} still offers an unpinned placement choice"
        return fork.options[0]  # a piece no pin names takes its own fork: its first arm keeps it whole

    with pinned_knobs(pins), tracking_place_keys() as resolved:
        result, trace = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, decide)
        unmatched = unmatched_place_pins(resolved)
    return result, trace, unmatched


def _piece_on(pins: dict[str, str], node_id: str) -> TileOp:
    """The piece the requant cut under ``pins`` leaves on node ``node_id``."""
    result, _, _ = _pinned_requant_graph(pins)
    return result.nodes[node_id].op


def _codes_child() -> tuple[dict[str, str], TileOp]:
    """The parent cut at the packed codes' region, and the piece that takes them: a kernel with both gate/up
    contractions and the block statistic as seams of its own."""
    _, root = _requant_kernel()
    parent = {_region(root.op, _CODES).spelling: "cut"}
    return parent, _piece_on(parent, _CODES)


def _projections(seam: Seam) -> set[str]:
    """The projections whose weights ``seam``'s subroutine reads: the gate's, the up's, or both."""
    return {name for name in ("gate", "up") if any(buffer.startswith(f"p_{name}_weight") for buffer in seam.target.buffers)}


def _gate_contraction(tile: TileOp) -> Seam:
    """The gate projection's contraction among ``tile``'s seams."""
    (seam,) = [seam for seam in cuttable_seams(tile) if _is_reduction(seam) and _projections(seam) == {"gate"}]
    return seam


def _statistic(tile: TileOp) -> Seam:
    """The block statistic among ``tile``'s seams: the reduction that reads both projections."""
    (seam,) = [seam for seam in cuttable_seams(tile) if _is_reduction(seam) and _projections(seam) == {"gate", "up"}]
    return seam


def test_parent_and_child_site_pins_cut_only_the_named_piece() -> None:
    """A named child can cut one of its nested contractions after the parent cut; its sibling stays put."""
    parent, producer = _codes_child()
    before, parent_trace, unmatched = _pinned_requant_cut(parent)
    gate = _gate_contraction(producer)
    child = {f"PLACE@{producer.name}{_site(gate)}": "cut"}

    result, trace, unmatched_with_child = _pinned_requant_graph({**parent, **child})
    after = _piece_ops(result)

    assert not unmatched and not unmatched_with_child
    assert len(before) == 2 and producer.placement_decided, "parent-only pins leave the nested producer to its own fork"
    assert len(after) == 3 and all(piece.placement_decided for piece in after if cuttable_seams(piece))
    assert len(trace) < 20, "the two levels of cuts must reach a fixpoint"
    assert _cuts(trace) == [parent, {gate.spelling: "cut"}]
    assert len(_cuts(parent_trace)) == 1
    siblings = {piece.name: piece for piece in before if piece.name != producer.name}
    assert {piece.name for piece in after if piece.name in siblings} == set(siblings)
    assert all(
        {spec.write.output for spec in next(piece for piece in after if piece.name == name).output_specs}
        == {spec.write.output for spec in sibling.output_specs}
        for name, sibling in siblings.items()
    ), "the sibling keeps the outputs it owned"
    cut = [node for node in result.nodes.values() if isinstance(node.op, TileOp) and node.op.name not in siblings]
    [stored] = [node for node in cut if "p_gate_weight" in node.inputs]
    [reader] = [node for node in cut if node is not stored]
    assert stored.id in reader.inputs and "p_up_weight" in reader.inputs, "the gate contraction alone left the child"


def test_a_piece_a_pinned_cut_mints_takes_its_own_fork() -> None:
    """Pins name the kernel they cut; a piece the cut mints is a new kernel no pin names,
    so it takes the fork an unpinned compile's piece takes, and evidence or the prior decides it. The recorded GDN
    routes compiled every piece whole under their own pins, so no piece's own seam was ever measured."""
    parent, producer = _codes_child()
    graph, root = _requant_kernel()
    graph.inputs, graph.outputs = list(root.inputs), list(root.buffer_names())
    offered: list[str] = []

    def cut_whatever_is_offered(fork):
        if _structural_domain(fork.options) == ("PLACE",) and len(fork.options) > 1:
            offered.append(fork.root_op.name)
            return next(option for option in fork.options if _is_structural_option(option))
        return fork.options[0]

    with pinned_knobs(parent):
        result, _ = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, cut_whatever_is_offered)
    assert producer.name in offered, "the piece is offered its own seams"
    assert len(_piece_ops(result)) > 2


def test_a_bare_fuse_beside_a_named_cut_keeps_every_piece_whole() -> None:
    """Beside named cuts a bare ``PLACE=fuse`` means those cuts and no other: each piece is offered one arm, the whole
    kernel, and the check of the pins finds both of them realized."""
    parent, producer = _codes_child()
    pins = {**parent, "PLACE": "fuse"}
    graph, root = _requant_kernel()
    graph.inputs, graph.outputs = list(root.inputs), list(root.buffer_names())
    offered: dict[str, int] = {}

    def decide(fork):
        if _structural_domain(fork.options) == ("PLACE",):
            offered[fork.root_op.name] = len(fork.options)
        return fork.options[0]

    with pinned_knobs(pins):
        result, trace = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, decide)
    assert offered[producer.name] == 1 and set(offered.values()) == {1}
    assert len(_piece_ops(result)) == 2 and _cuts(trace) == [parent]
    receipts = [dict(decision.knob_delta) for decision in trace]
    assert unreproducible_pin_flag(pins, [{}], placement_knobs=receipts) is None


def test_the_piece_left_on_the_cut_kernels_node_takes_its_own_fork() -> None:
    """A scoped pin decides one fork. The piece that takes over the cut kernel's node is a kernel of its own name,
    offered its own fork as every piece is, and the decider's arm is taken there. The pin once decided that piece
    fused, silently, so a record under it stored the piece whole with no fork ever asked."""
    graph, root = _requant_kernel()
    parent = {_region(root.op, _CODES).spelling: "cut"}
    piece = _piece_on(parent, root.id)
    graph.inputs, graph.outputs = list(root.inputs), list(root.buffer_names())
    offered: list[tuple[str, int]] = []

    def cut_the_piece(fork):
        if _structural_domain(fork.options) == ("PLACE",):
            offered.append((fork.root_op.name, len(fork.options)))
            if fork.root_op.name == piece.name:
                return next(option for option in fork.options if _is_structural_option(option))
        return fork.options[0]

    with pinned_knobs(parent):
        _, trace = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, cut_the_piece)

    assert offered[0] == (root.op.name, 1), "the pin leaves the kernel one arm"
    assert any(name == piece.name and options > 1 for name, options in offered), "the piece takes its own fork"
    assert len(_cuts(trace)) == 2 and _cuts(trace)[0] == parent


@pytest.mark.parametrize("pin", ["PLACE", "kernel"])
def test_a_cut_pin_that_names_no_seam_is_refused(pin: str) -> None:
    """``cut`` names its seam: a bare ``PLACE=cut``, and ``PLACE@<name>=cut`` with no seam after the kernel's name,
    say which seam of no kernel."""
    _, root = _requant_kernel()
    with pytest.raises(ValueError, match="'cut' or 'keep' at a seam"):
        _pinned_requant_cut({"PLACE" if pin == "PLACE" else f"PLACE@{root.op.name}": "cut"})


def _child_piece(parent: dict[str, str], child: TileOp) -> tuple[dict[str, str], TileOp]:
    """The pin that cuts ``child``'s statistic, and the piece that cut leaves on the child's node."""
    first = {f"PLACE@{child.name}{_site(_statistic(child))}": "cut"}
    before, _, _ = _pinned_requant_graph(parent)
    [node_id] = [node.id for node in before.nodes.values() if isinstance(node.op, TileOp) and node.op.name == child.name]
    return first, _piece_on({**parent, **first}, node_id)


def test_each_piece_down_a_chain_of_cuts_takes_a_pin_of_its_own() -> None:
    """Every piece is a kernel of its own name, so a pin names one piece of a chain of cuts alone: here the child's
    statistic is cut, then a piece that cut leaves, at a seam of its own."""
    parent, child = _codes_child()
    first, piece = _child_piece(parent, child)
    seam = _first(piece)
    pins = {**parent, **first, f"PLACE@{piece.name}{_site(seam)}": "cut"}

    pieces, trace, unmatched = _pinned_requant_cut(pins)

    assert not unmatched
    assert len(trace) < 20
    assert len(pieces) == 4
    assert _cuts(trace) == [parent, {_statistic(child).spelling: "cut"}, {seam.spelling: "cut"}]
    assert all(piece.placement_decided for piece in pieces if cuttable_seams(piece))


@requires_cuda
def test_staged_child_cut_preserves_both_requant_outputs() -> None:
    graph, root = _requant_kernel()
    graph.inputs, graph.outputs = list(root.inputs), list(root.buffer_names())
    parent, child = _codes_child()
    first, piece = _child_piece(parent, child)
    second = {f"PLACE@{piece.name}{_site(_first(piece))}": "cut"}
    inputs = {
        name: np.full(tuple(dim.as_static() for dim in tensor.shape), 1, dtype=tensor.dtype.np) for name, tensor in root.op.inputs.items()
    }
    backend = CudaBackend()
    single = backend.run(_lower(graph.copy(), {**parent, **first}, Context.probe()), input_data=inputs)[0].outputs
    staged = backend.run(_lower(graph.copy(), {**parent, **first, **second}, Context.probe()), input_data=inputs)[0].outputs

    for name in graph.outputs:
        np.testing.assert_array_equal(staged[name], single[name])


def test_unknown_child_site_pin_stays_unmatched_and_terminates() -> None:
    parent, child = _codes_child()
    stale = f"PLACE@{child.name}/{_NO_SEAM}"

    pieces, trace, unmatched = _pinned_requant_cut({**parent, f"PLACE@{child.name}{_site(_statistic(child))}": "cut", stale: "cut"})

    assert unmatched == [stale]
    assert len(trace) < 20
    assert len(pieces) == 3


def test_stale_child_site_pin_is_reported_unmatched() -> None:
    from emmy.compiler.pipeline.search.pins import unreproducible_pin_flag

    graph, root = _requant_kernel()
    _, parent = _composed_arm(graph, root)
    stale = f"PLACE@k_deadbeef0000/{_NO_SEAM}"

    pieces, trace, unmatched = _pinned_requant_cut({**parent, stale: "cut"})

    assert unmatched == [stale]
    assert unreproducible_pin_flag({stale: "cut"}, [{}], placement_knobs=[decision.knob_delta for decision in trace])
    assert len(_cuts(trace)) == 1
    # The gate and the up contraction read the same inputs, so one kernel stores both; the block's statistic and the
    # two output regions are a kernel each.
    assert len(pieces) == 4 and sum(bool(_contractions(piece)) for piece in pieces) == 1


def test_a_guessed_child_site_pin_is_answered_with_the_seams_the_piece_offers() -> None:
    """A piece-scoped pin whose site is not on that piece decides nothing, and the audit names the spellings the
    piece does offer, so the next spelling is read off the message, not guessed."""
    from emmy.compiler.pipeline.search.strategy.greedy import piece_seams

    parent, child = _codes_child()
    guessed = f"PLACE@{child.name}/{_NO_SEAM}"
    graph, root = _requant_kernel()
    graph.inputs, graph.outputs = list(root.inputs), list(root.buffer_names())
    with pinned_knobs({**parent, guessed: "cut"}), tracking_place_keys() as resolved:
        result, _ = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, lambda fork: fork.options[0])
        assert unmatched_place_pins(resolved) == [guessed]

    offered = sorted({seam.spelling for seam in cuttable_seams(child)})
    assert offered and piece_seams(result, guessed) == f"; that kernel offers {', '.join(offered)}"
    assert piece_seams(result, "PLACE@k_deadbeef0000") == "; no kernel of the compile is k_deadbeef0000"
    assert piece_seams(result, next(iter(parent))) == ""


def test_a_pin_on_a_piece_cuts_that_piece_alone() -> None:
    """A pin on a child opens that piece, without cutting the parent's remaining matmul again."""
    graph, root = _lifted(
        """
for m in 0..8:
  for n in 0..8:
    for k in 0..16:
      raw = load computed[m, k]
      scaled = multiply(raw, raw)
      dv = load direct[k, n]
      p = multiply(scaled, dv)
      acc <- add(acc, p) over k
    for k2 in 0..16:
      bx = load computed[m, k2]
      bw = load direct[k2, n]
      p2 = multiply(bx, bw)
      acc2 <- add(acc2, p2) over k2
    sum = add(acc, acc2)
    out[m, n] = sum
""",
        {"computed": (8, 16), "direct": (16, 8)},
        {"out": (8, 8)},
    )
    pipeline = Pipeline.build(["tile/cut"])
    # Of the two matmuls, the one whose piece has a seam of its own: the one that reads a squared input.
    found = []
    for matmul in filter(_is_reduction, cuttable_seams(root.op)):
        parent = {f"PLACE@{root.op.name}{_site(matmul)}": "cut"}
        with pinned_knobs(parent):
            before, _ = Run(pipeline, _CTX).resolve(graph.copy(), lambda fork: fork.options[0])
        (child,) = [node.op for node in before.nodes.values() if isinstance(node.op, TileOp) and "__place_" in node.id]
        found += [(parent, child, seam) for seam in cuttable_seams(child) if not _is_reduction(seam)]
    ((parent, child, squared),) = found
    with pinned_knobs({**parent, f"PLACE@{child.name}{_site(squared)}": "cut"}):
        after, trace = Run(pipeline, _CTX).resolve(graph.copy(), lambda fork: fork.options[0])

    pieces = _piece_ops(after)
    assert len(pieces) == 3, "the piece on the parent's node keeps its matmul and epilogue together"
    kept = after.nodes["out"].op
    assert kept.placement_decided and _contractions(kept) == 1
    assert len(_cuts(trace)) == 2


def test_the_piece_on_the_cut_kernels_node_takes_a_pin_of_its_own() -> None:
    _, root = _requant_kernel()
    parent = {_region(root.op, _CODES).spelling: "cut"}
    piece = _piece_on(parent, root.id)
    seam = _first(piece)
    result, trace, unmatched = _pinned_requant_graph({**parent, f"PLACE@{piece.name}{_site(seam)}": "cut"})

    assert not unmatched
    assert len(trace) < 20
    assert _cuts(trace) == [parent, {seam.spelling: "cut"}]
    assert len(_piece_ops(result)) == 3
    assert "scales" in result.nodes


@requires_cuda
def test_two_staged_cuts_preserve_norm_residual_values() -> None:
    first = {_matmul(_lifted_parent(_norm_residual_graph())).spelling: "cut"}
    with pinned_knobs(first):
        once, _ = Run(Pipeline.build([*TILE_PASSES[:-1]]), _CTX).resolve(_norm_residual_graph(), lambda fork: fork.options[0])
    [piece] = [once.nodes[output].op for output in once.outputs]
    (statistic,) = [seam for seam in cuttable_seams(piece) if _is_reduction(seam)]
    pins = {**first, f"PLACE@{piece.name}{_site(statistic)}": "cut"}
    cut = _lower(_norm_residual_graph(), pins, Context.probe())
    assert sum(isinstance(node.op, CudaOp) for node in cut.nodes.values()) == 3

    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 64)).astype(np.float16)
    w = rng.standard_normal((64, 32)).astype(np.float16)
    got = CudaBackend().run(cut, input_data=dict(zip(cut.inputs, (x, w), strict=True)))[0].outputs[cut.outputs[0]]
    y = x.astype(np.float32) @ w.astype(np.float32)
    expected = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) + y
    np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-1)


def test_unknown_later_root_pin_stays_unmatched_and_terminates() -> None:
    _, root = _requant_kernel()
    stale = f"PLACE@{_NO_SEAM}"
    pieces, trace, unmatched = _pinned_requant_cut({_region(root.op, _CODES).spelling: "cut", stale: "cut"}, allow_unpinned=True)

    assert unmatched == [stale]
    assert len(trace) < 20
    assert len(pieces) == 2


def test_a_projection_owning_more_than_it_binds_offers_one_full_projection_cut() -> None:
    """The requant kernel stores the codes and the block scales over two sweeps, and folds three reductions: the gate
    and the up contraction, and the block's largest magnitude, once ahead of the sweep over the block. The placement
    fork offers taking the whole projection apart as ONE decision, every reduction and every output region its own
    kernel, spelled by seams it already offers one at a time."""
    graph, node = _requant_kernel()
    _, knobs = _composed_arm(graph, node)
    seams = cuttable_seams(node.op)

    assert set(knobs.values()) == {"cut"}
    assert sorted(knobs) == sorted(seam.spelling for seam in seams if seam.outputs or _is_reduction(seam))
    assert sorted(knobs) == sorted(seam.spelling for seam in full_projection_seams(node.op, seams))


def test_the_pinned_full_projection_cut_is_the_arm_the_fork_offers() -> None:
    """A piece that stores several values writes them in the order of the cut, and its exact identity is of that order. Pins
    are read in the order of their names and take the arm the fork offers all the same, which a golden's decision is
    read as: a kernel recorded under pins is the kernel a later compile builds."""
    from emmy.compiler.pipeline.search.features import kernel_pieces

    graph, node = _lifted(
        """
for m in 0..8:
  for j in 0..4:
    for k in 0..16:
      ev = load a[m, k]
      fv = load e[k, j]
      p2 = multiply(ev, fv)
      third <- add(third, p2) over k
    out1[m, j] = third
  for n in 0..8:
    for k in 0..16:
      av = load a[m, k]
      bv = load b[k, n]
      p0 = multiply(av, bv)
      first <- add(first, p0) over k
    for k in 0..16:
      cv = load c[m, k]
      dv = load d[k, n]
      p1 = multiply(cv, dv)
      second <- add(second, p1) over k
    both = multiply(first, second)
    out0[m, n] = both
""",
        {"a": (8, 16), "b": (16, 8), "c": (8, 16), "d": (16, 8), "e": (16, 4)},
        {"out0": (8, 8), "out1": (8, 4)},
    )
    offered, knobs = _composed_arm(graph, node)

    def identities(arm) -> list[str]:
        return [op.identity_key(with_io=True) for op, _ in kernel_pieces(arm.expand()[0])]

    assert list(knobs) != sorted(knobs), "the pins, read in the order of their names, stand in another order"
    with pinned_knobs(knobs):
        assert identities(_CUT.rewrite(_match(graph, node), node, _CTX)) == identities(offered)


def _mimo_kernel() -> tuple[Graph, Node]:
    """Two matmuls over their own inputs, each stored to an output of its own."""
    return _lifted(
        """
for m in 0..8:
  for n in 0..8:
    for k in 0..16:
      av = load a[m, k]
      bv = load b[k, n]
      p0 = multiply(av, bv)
      first <- add(first, p0) over k
    out0[m, n] = first
    for k2 in 0..16:
      cv = load c[m, k2]
      dv = load d[k2, n]
      p1 = multiply(cv, dv)
      second <- add(second, p1) over k2
    out1[m, n] = second
""",
        {"a": (8, 16), "b": (16, 8), "c": (8, 16), "d": (16, 8)},
        {"out0": (8, 8), "out1": (8, 8)},
    )


def test_an_output_region_and_its_complement_label_the_same_exact_kernel_set() -> None:
    """Of two output regions, cutting either leaves the same two pieces, and so does cutting both: the fork offers the
    first region's arm alone, and a decision that names both is the same kernel set under another spelling."""
    from emmy.compiler.pipeline.passes.tile._subroutine import arm
    from emmy.compiler.pipeline.search.features import kernel_pieces
    from emmy.compiler.pipeline.search.ranking import _place_ballot

    graph, node = _mimo_kernel()
    match = _match(graph, node)
    first, second = (seam.spelling for seam in cuttable_seams(node.op) if seam.outputs)
    leaves = [*_CUT.rewrite(match, node, _CTX), arm(node, {first: "cut", second: "cut"})]
    with pinned_knobs({second: "cut"}):
        complement = _CUT.rewrite(match, node, _CTX)
    rows = [dict(leaf.knobs) for leaf in leaves]
    cuts = [i for i, row in enumerate(rows) if "cut" in row.values() and set(row) <= {first, second}]
    assert [set(rows[i]) for i in cuts] == [{first}, {first, second}]

    def identities(arm) -> list[str]:
        return sorted(op.identity_key(with_io=True) for op, _ in kernel_pieces(arm.expand()[0]))

    assert identities(leaves[cuts[0]]) == identities(leaves[cuts[1]]) == identities(complement)

    identity = node.op.identity_key(with_io=True)
    positives, _, _ = _place_ballot(leaves, rows, identity, Counter(identities(complement)), frozenset())

    assert sorted(positives) == cuts


def test_a_statistic_read_through_a_quotient_is_a_kernel_of_its_own_in_the_full_projection() -> None:
    """The block magnitude the codes read through ``n / 16`` is computed once ahead of the block's 16 cells, though
    the call names as many loops as stand around it. The full projection makes it a kernel of its own, one cell a
    block, and the codes' kernel folds nothing: left in it, each cell would fold its block's magnitude again."""
    _, node = _requant_beside_a_row_maximum()
    seams = full_projection_seams(node.op, cuttable_seams(node.op))
    statistic = [seam for seam in seams if seam.target is not None and seam.target.axes[-1].extent == 8]
    assert len(statistic) == 1

    pieces = _piece_ops(realize(node, seams))
    folds = {piece.name: {stmt.op.name for stmt in written_out(piece.loop.body).iter() if isinstance(stmt, Accum)} for piece in pieces}
    (codes,) = [piece for piece in pieces if [spec.write.output for spec in piece.output_specs] == ["codes__placed"]]
    assert not folds[codes.name]
    assert [math.prod(_grid(piece)) for piece in pieces if "maximum" in folds[piece.name]] == [128 * 8, 128]


@pytest.mark.parametrize(
    ("args", "extent", "repeats"),
    [
        ("a1 / 16, 0", "128", True),  # a quotient by a number: 8 values over 128 positions
        ("a1 % 16, 0", "128", True),  # a remainder: 16 values
        ("a1 / 1, 0", "128", False),  # a quotient that takes every position
        ("a1 / 256, a1", "128", False),  # one value beside an argument that takes every position
        ("a1 / 16, a1 % 16", "128", False),  # together they take every position, though neither does alone
        ("0, 0", "n", True),  # a loop of a run-time size that no argument names
        ("a1 / 16, 0", "n", False),  # a loop of a run-time size that an argument names: no range to bound it by
    ],
)
def test_a_call_is_ahead_of_a_sweep_where_its_arguments_take_fewer_values_than_the_sweep_positions(
    args: str, extent: str, repeats: bool
) -> None:
    body = parse_body(
        f"""
sub s_block(p0 in 0..128, p1 in 0..16) -> acc0:
  for a0 in 0..16:
    v0 = load x[p0, 16 * p1 + a0]
    acc0 <- maximum(acc0, v0) over a0
for a1 in 0..{extent}:
  v1 = call s_block[x]({args})
  y[a1] = v1
"""
    )
    assert bool(_ahead_of_a_sweep(body)) == repeats


def test_what_a_repeated_value_computes_is_ahead_of_the_sweep_with_it() -> None:
    """A row's maximum is folded once for the scale taken from it, and the scale is read at every cell of the row: the
    maximum is repeated as often. What a repeated reduction folds is not asked: its own kernel folds it once."""
    body = parse_body(
        """
sub s_inner(p0 in 0..8, p1 in 0..4) -> acc0:
  for a0 in 0..16:
    v0 = load x[p0, p1, a0]
    acc0 <- maximum(acc0, v0) over a0
sub s_peak(p0 in 0..8) -> acc0:
  for a0 in 0..4:
    v0 = call s_inner[x](p0, a0)
    acc0 <- maximum(acc0, v0) over a0
sub s_scale(p0 in 0..8) -> v1:
  v0 = call s_peak[x](p0)
  v1 = 127.0 / v0
for a0 in 0..8:
  for a1 in 0..32:
    v0 = call s_scale[x](a0)
    v1 = load y[a0, a1]
    v2 = v1 * v0
    out[a0, a1] = v2
"""
    )
    # The names follow the content, so each is told by whether it folds and whether it loads: the scale does neither, the
    # row's maximum folds what the inner one loads.
    folds_and_loads = [{type(stmt) for stmt in target.body.iter()} & {Accum, Load} for target in _ahead_of_a_sweep(body)]
    assert sorted(folds_and_loads, key=len) == [set(), {Accum}]


def test_the_full_projection_cut_leaves_one_contraction_per_piece_on_a_grid() -> None:
    """The cut fixpoint terminates after output cuts separate the fused producers again."""
    graph, node = _requant_kernel()
    graph.inputs, graph.outputs = list(node.inputs), list(node.buffer_names())
    _, knobs = _composed_arm(graph, node)
    parent = node.op.identity_key(with_io=True)
    decisions = 0

    def decide(fork):
        nonlocal decisions
        decisions += 1
        assert decisions < 30, "cut/fuse did not reach a fixpoint"
        regions = [seam for seam in cuttable_seams(fork.root_op) if seam.outputs]
        row = knobs if fork.root_op.identity_key(with_io=True) == parent else {regions[0].spelling: "cut"} if regions else {}
        arm = spelled_arm(fork, row)
        assert arm is not None
        return arm[0]

    fragment, _ = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, decide)
    pieces = _piece_ops(fragment)

    assert len(pieces) == 5, "a producer per reduction and the two output regions"
    for piece in pieces:
        assert _contractions(piece) <= 1, f"{piece.name} still holds several contractions"
        # A pointwise piece forms with its free coordinates fused into one axis, as its own program does.
        assert not _contractions(piece) or len(piece.place.free) >= 2, f"{piece.name} kept a one-axis placement"


def _one_root_kernel() -> tuple[Graph, Node]:
    """Two output regions, one binder root — the serving post-attention shape in miniature.

    The wide store multiplies a contraction by two folds, so it reads several reduces and the
    binder has no single node to build it around; ``kernel_roots`` therefore sees only the narrow
    store's contraction and reports one. The outputs still share nothing computed, and the fused
    kernel still cannot tile the wide store — which is why the offer asks ownership, not how many
    roots the binder found.

    The two folds are deliberately different. ``stat`` does not read the wide store's sweep: it is
    the row statistic, evaluated once ahead of the sweep, the shape of the rms mean in the
    serving kernel. ``blockmax`` does read it, so each cell of the sweep folds its own — the shape
    of the NVFP4 encode's per-block maximum.
    """
    return _lifted(
        """
for m in 0..8:
  for r in 0..4:
    sv = load s[m, r]
    stat <- add(stat, sv) over r
  for n in 0..16:
    for k in 0..8:
      av = load a[m, k]
      bv = load b[k, n]
      p = multiply(av, bv)
      acc <- add(acc, p) over k
    for q in 0..4:
      tv = load t[m, n, q]
      blockmax <- maximum(blockmax, tv) over q
    scaled = multiply(acc, stat)
    wide_out = multiply(scaled, blockmax)
    wide[m, n] = wide_out
  for n2 in 0..4:
    for k in 0..8:
      cv = load c[m, k]
      dv = load d[k, n2]
      p2 = multiply(cv, dv)
      narrow_out <- add(narrow_out, p2) over k
    narrow[m, n2] = narrow_out
""",
        {"a": (8, 8), "b": (8, 16), "c": (8, 8), "d": (8, 4), "s": (8, 4), "t": (8, 16, 4)},
        {"wide": (8, 16), "narrow": (8, 4)},
    )


def test_the_offer_reads_ownership_not_how_many_roots_the_binder_found() -> None:
    """A projection can own two outputs it cannot bind while ``kernel_roots`` reports ONE: a store
    reading several reduces is no root of its own, so counting roots misses the kernel entirely. The
    serving post-attention output+norm+requant kernel is that shape, and it is the one this cut
    exists for. Asking ownership finds it."""
    from emmy.compiler.ir.tile.ops import kernel_roots, owns_outputs_it_cannot_bind, refused_roots  # noqa: PLC0415

    graph, node = _one_root_kernel()
    tile = node.op

    assert len(kernel_roots(tile.op)) == 1 and refused_roots(tile.op, tile.output_specs) == ()
    assert owns_outputs_it_cannot_bind(tile.op, tile.output_specs)
    assert len(_composed_arm(graph, node)[1]) > 1


def test_the_cut_takes_a_row_statistic_but_leaves_a_per_cell_fold() -> None:
    """Which folds the cut hands away, and why each answer is the one the piece needs.

    A reduce evaluated once ahead of a store's sweep keeps that store's piece at one grid
    axis — the sweep-promotion rule will not replicate a row statistic per cell, and it is right not
    to — so the cut hands it its own kernel and the piece reads the one value back. A reduce each
    cell of the sweep folds for itself replicates nothing, so it stays where it is and the piece
    binds its sweep around it.
    """
    graph, node = _one_root_kernel()
    folds = {next(iter(seam.target.buffers)): seam.spelling for seam in cuttable_seams(node.op) if _is_reduction(seam)}

    arm, knobs = _composed_arm(graph, node)
    assert folds["s"] in knobs, "the row statistic is part of the decision, not left behind"
    assert folds["t"] not in knobs, "the per-cell fold is the piece's own work"

    owning = arm.materialize().nodes["wide__placed"].op
    assert _grid(owning) == [8, 16], "the piece binds its store's sweep around what it kept"


def _nested_norm_residual_cuts():
    """The norm-and-residual program's inventory with two recorded decisions: its kernel cut at the matmul, and the
    piece that reads the matmul's workspace cut again at the statistic it holds. Returns the document and the nested
    routing row."""
    document = inventory_document(_norm_residual_graph())
    [target] = document.targets()
    document, route = _routed(document, {_matmul(target.op()).spelling: "cut"})
    assert route is not None
    # The parent route alone keeps the norm statistic fused. A route on that fresh piece
    # takes its cut; unrelated pieces remain whole under the replay's ordinary decisions.
    unchanged, report = restamp(document)
    assert unchanged == document and not report.changed
    [(child, statistic)] = [
        (kernel, seam)
        for kernel in map(document.kernel, route.children)
        if any("__place_" in name for name in kernel.op().inputs)
        for seam in cuttable_seams(kernel.op())
        if _is_reduction(seam)
    ]
    document, nested = _routed(document, {statistic.spelling: "cut"}, target=child)
    assert nested is not None
    return document, nested


def test_restamp_replays_nested_cuts_when_the_fresh_child_identity_changes() -> None:
    """A fresh lowering re-keys the pieces that hold what changed, and moves the keys of their seams, which are their
    content's. Each recorded cut is taken again on the fresh kernel, by the seams whose pieces read and write what the
    stored ones do; a row keeps its microseconds where its kernel kept its body."""
    document, nested = _nested_norm_residual_cuts()
    unchanged, report = restamp(document)
    assert unchanged == document and not report.changed

    changed = replace(document, programs=inventory_document(_norm_residual_graph("y.abs().pow(2)")).programs)
    fresh, report = restamp(changed)

    def rekeyed(ref: int) -> bool:
        return fresh.kernel(ref).exact_identity != document.kernel(ref).exact_identity

    assert len(fresh.routing) == 2 and not report.dropped_routes
    assert rekeyed(nested.parent) and report.rekeyed and report.demoted
    for stored, row in zip(document.rows, fresh.rows, strict=True):
        assert row.kernel == stored.kernel and (row.measurements is None) is (rekeyed(row.kernel) or stored.measurements is None)


@pytest.mark.parametrize("traced", [None, 0])
@pytest.mark.parametrize("change", ["none", "child"])
def test_restamp_invalidates_whole_target_latency_when_a_descendant_changes(change: str, traced: int | None) -> None:
    from emmy.compiler.pipeline.search.golden import Latency

    document, nested = _nested_norm_residual_cuts()
    affected = {kernel.ref for kernel in document.kernels}
    unrelated = inventory_document(_softmax_graph())
    document.programs.extend(unrelated.programs)
    other = document.add_kernel(replace(unrelated.targets()[0], traced=1))
    document.rows.append(Row(name="unrelated", kernel=other.ref))
    measurement = Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="torch")

    def timed(row: Row) -> dict:  # the whole recorded set of the row's target, as a record run names it
        path = document.path_to(row.kernel)
        return {"test card": Latency(emmy_us=3.0, tcompile_us=4.0, kernels=document.kernel_set(path[0].parent if path else row.kernel))}

    document.rows[:] = [replace(row, knobs={}, measurements=measurement, latency=timed(row)) for row in document.rows]
    latencies = {row.name: row.latency for row in document.rows}
    changed = nested.children[0]
    if change == "child":
        document.kernels[:] = [
            replace(kernel, loop_ir=other.loop_ir, formed=other.formed) if kernel.ref == changed else kernel for kernel in document.kernels
        ]
    document.routing.reverse()  # Descendants must be followed regardless of stored route order.

    fresh, report = restamp(document, traced=traced)

    assert report.changed is (change != "none")
    assert fresh.kernel(document.targets()[0].ref) == document.targets()[0], "the root itself did not change"
    for row in fresh.rows:
        assert row.latency == (None if change != "none" and row.kernel in affected else latencies[row.name])
        assert row.measurements == (None if change == "child" and row.kernel == changed else measurement)
    assert bool(report.cleared_latencies) is (change != "none")
    assert all("unrelated" not in line for line in report.lines())


def test_a_recorded_route_selects_the_arm_spelling_its_whole_cut_set() -> None:
    """A row is one decision: a row spelling the whole cut set selects the composed arm, a row spelling one seam
    that seam's own arm, and a row of seams the ballot holds no arm of the arm that takes it."""
    graph, node = _requant_kernel()
    match = _match(graph, node)
    options = _CUT.rewrite(match, node)
    fork = ForkPoint(match=match, options=options, root_op=node.op, ctx=_CTX)
    _, whole = _composed_arm(graph, node)

    composed = spelled_arm(fork, dict.fromkeys(whole, "cut"))
    assert composed is not None and sorted(composed[1]) == sorted(whole) and any(composed[0] is option for option in options)

    one, other = sorted(whole)[:2]
    single = spelled_arm(fork, {one: "cut"})
    assert single is not None and list(single[1]) == [one]
    pair = spelled_arm(fork, {one: "cut", other: "cut"})
    assert pair is not None and pair[1] == {one: "cut", other: "cut"} and not any(pair[0] is option for option in options)
    assert spelled_arm(fork, {one: "cut", "PLACE@s_ffffffffffff": "cut"}) is None, "a key of another kernel: not this one's"


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.usefixtures("room_for_workers")
def test_an_offered_cut_that_cannot_be_built_is_left_out(monkeypatch, workers: int) -> None:
    """A compile goes on without an offered cut the compiler refuses, and says so once with the kernel and the cut: whether
    the cut is built to be rated, to be priced, or because a stored decision names it. A cut a pin names stops it."""
    from emmy.compiler.pipeline.fork import ArmLeftOut
    from emmy.compiler.pipeline.passes.tile import _subroutine
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB

    graph, node = _requant_kernel()
    bad, good = sorted(_composed_arm(graph, node)[1])[:2]
    realize = _subroutine.realize

    def refusing(root, seams, **rest):
        if bad in {seam.spelling for seam in seams}:
            raise ValueError("a load is not behind the store of its cell")
        return realize(root, seams, **rest)

    def compiled(pins: dict, db=None) -> list[TileOp]:
        with pinned_knobs({"REDUCE": "", **pins}):  # no split beside the cuts
            cut = Pipeline.build(["tile/cut"]).run(graph.copy(), ctx=_CTX, db=db)
        return [piece.op.with_io(cut, piece) for piece in cut.nodes.values() if isinstance(piece.op, TileOp)]

    def stored(*taken: str) -> SearchDB:
        """A DB with a time for the kernels of each cut of ``taken``, the first the fastest, and with the cuts as decisions."""
        db = SearchDB()
        kernels = {seam: [kernel_row(op) for op in compiled({seam: "cut"})] for seam in taken}
        for kernel in (kernel_row(node.op), *(row for rows in kernels.values() for row in rows)):
            db.record_kernel(kernel)
        for us, (seam, rows) in enumerate(kernels.items(), start=1):
            for row in rows:
                db.record_perf(_CTX, row.exact_identity, bindings={}, knobs={}, status="ok", us=float(us))
            db.record_routing(RoutingRow(node.op.identity_key(with_io=True), {seam: "cut"}, tuple(row.exact_identity for row in rows)))
        return db

    both = stored(bad, good)
    monkeypatch.setattr(_subroutine, "realize", refusing)
    monkeypatch.setenv("EMMY_WORKERS", str(workers))
    for db in (None, both):
        with pytest.warns(ArmLeftOut) as said:
            assert compiled({}, db)
        of_the_kernel = [str(w.message) for w in said if str(w.message).startswith(f"{node.op.name}: {bad}=cut is left out")]
        assert len(of_the_kernel) == 1 and "a load is not behind the store" in of_the_kernel[0]
    with pytest.raises(ValueError, match="a load is not behind the store"):
        compiled({bad: "cut"})


@pytest.mark.parametrize("cuts", [1, 2])
def test_a_stored_cut_does_not_win_over_a_placement_pin(cuts: int) -> None:
    """A compile takes the cheapest decision stored on a kernel, the ballot's own or one it holds no arm of, and under a
    pin the decision the pin names: a stored cut of another set of values is not built beside it."""
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB

    graph, node = _requant_kernel()
    seams = sorted(_composed_arm(graph, node)[1])[:3]
    stored, other = dict.fromkeys(seams[:cuts], "cut"), {seams[2]: "cut"}

    def pieces(pins: dict, db) -> list[str]:
        with pinned_knobs({"REDUCE": "", **pins}):  # no split beside the cuts
            cut = Pipeline.build(["tile/cut"]).run(graph.copy(), ctx=_CTX, db=db)
        kernels = [kernel_row(piece.op.with_io(cut, piece)) for piece in cut.nodes.values() if isinstance(piece.op, TileOp)]
        for kernel in kernels:
            db.record_kernel(kernel)
        return sorted(kernel.exact_identity for kernel in kernels)

    db = SearchDB()
    (whole,), by_stored, by_other = (pieces({"PLACE": "fuse", **pins}, db) for pins in ({}, stored, other))
    for identity in (whole, *by_stored):
        db.record_perf(_CTX, identity, bindings={}, knobs={}, status="ok", us=100.0 if identity == whole else 1.0)
    db.record_routing(RoutingRow(whole, stored, tuple(by_stored)))

    assert pieces({}, db) == by_stored, "the stored cut is the cheapest"
    assert pieces({"PLACE": "fuse"}, db) == [whole]
    assert pieces({"PLACE": "fuse", **other}, db) == by_other


def test_a_retry_replays_a_cut_the_ballot_offers_as_no_arm(monkeypatch) -> None:
    """A fork's pick can be an arm the ballot holds no leaf of (a recurrence's cut of its steps is one): a retry
    sharing the decision memo takes it from the memo, as the arm that takes the stored decision, and ranks nothing."""
    from emmy.compiler.pipeline.fork import leaf_knobs
    from emmy.compiler.pipeline.search.policy import greedy

    graph, node = _requant_kernel()
    _, whole = _composed_arm(graph, node)
    one, other = sorted(whole)[:2]
    pair = {one: "cut", other: "cut"}
    ranked: list[int] = []
    monkeypatch.setattr(greedy, "kernel_set_ranking", lambda fp, *_: (ranked.append(1), [spelled_arm(fp, pair)[0]])[1])

    def fork() -> ForkPoint:
        match = _match(graph, node)
        return ForkPoint(match=match, options=_CUT.rewrite(match, node), root_op=node.op, ctx=_CTX)

    memo: dict = {}
    first = greedy.greedy_decide(memo=memo)(fork())
    assert leaf_knobs(first) == pair and ranked == [1]
    retry = greedy.greedy_decide(memo=memo)(fork())
    assert ranked == [1], "the retry takes the cut from the memo"
    assert leaf_knobs(retry) == pair


def test_cut_piece_sweeps_the_axis_its_row_statistic_is_invariant_in() -> None:
    """``out[m, j] = sum_n (sum_k x[m, k]^2) * w[n] * v[j, n]``: the scaled operand is a value over ``(m, n)`` that
    holds a ROW statistic the sweep over ``n`` is invariant in, which is the shape every norm-plus-rotation operand
    has. Its piece's grid binds ``m`` and sweeps ``n``: binding ``n`` too would re-fold the statistic once per
    output cell, which is what a materialized q/k RoPE operand did — one cooperative block per element."""
    _, root = _lifted(
        """
for m in 0..8:
  for k in 0..32:
    xv = load x[m, k]
    sq = multiply(xv, xv)
    acc <- add(acc, sq) over k
  for j in 0..4:
    for n in 0..16:
      wv = load w[n]
      scaled = multiply(acc, wv)
      vv = load v[j, n]
      p = multiply(scaled, vv)
      out_v <- add(out_v, p) over n
    out[m, j] = out_v
""",
        {"x": (8, 32), "w": (16,), "v": (4, 16)},
        {"out": (8, 4)},
    )
    (scaled,) = [seam for seam in cuttable_seams(root.op) if not _is_reduction(seam)]

    fragment = realize(root, (scaled,))

    producer = next(node.op for name, node in fragment.nodes.items() if isinstance(node.op, TileOp) and "__place_" in name)
    # Formed as its own kernel, the piece names its axes afresh: ``m`` is the 8-row axis, ``n`` the 16-column one.
    assert _grid(producer) == [8]
    assert [axis.extent.as_static() for store in producer.output_specs for axis in store.sweep] == [16]


def _mlp_graph() -> Graph:
    """``exp(down(silu(x @ wg) * (x @ wu)))`` at one token: cut at the gate and up projections and at the down
    projection, the down piece's A operand is the computed SiLU product and its weight is laid out
    ``[k, n]``."""
    from emmy.commands.trace import graph_from_code

    code = (
        "(lambda x, wg, wu, wd: torch.matmul(torch.nn.functional.silu(torch.matmul(x, wg)) * torch.matmul(x, wu), wd).exp())"
        "(torch.randn(1, 64, dtype=torch.float16), torch.randn(64, 256, dtype=torch.float16),"
        " torch.randn(64, 256, dtype=torch.float16), torch.randn(256, 128, dtype=torch.float16))"
    )
    return graph_from_code(code)[0]


def _mlp_cuts() -> dict[str, str]:
    """Every contraction cut: the gate and the up projection, which one kernel stores, and the down projection."""
    return {seam.spelling: "cut" for seam in cuttable_seams(_lifted_parent(_mlp_graph())) if _is_reduction(seam)}


def _mlp_down() -> TileOp:
    with pinned_knobs(_mlp_cuts()):
        lowered = Pipeline.build(LOOP_PASSES).run(_mlp_graph(), ctx=_CTX)
        cut, _ = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=_CTX).resolve(lowered, lambda fork: fork.options[0])
    (down,) = [
        node.op
        for node in cut.nodes.values()
        if isinstance(node.op, TileOp)
        and any("__place_" in buffer for buffer in node.op.inputs)
        and any(t.shape[0] == 256 for t in node.op.inputs.values())
    ]
    return down


def test_a_computed_input_is_a_formed_gemv_pieces_a_operand() -> None:
    """A GEMV with a computed input and a ``[k, n]`` weight orients, fused or formed, so the
    computed operand is A. With the weight as A no fragment loader reads its k column, and the SiLU
    down projection lost every tensor-core tier (the RTX 5090 s1 layer: 48 -> 65 us with the prologue
    fused; 41 us once it is A)."""
    from emmy.compiler.ir.schedule.classic.refusals import _warp_atoms
    from emmy.compiler.ir.tile.path import sites

    down = _mlp_down()
    (site,) = [site for site in sites(down.op) if site.node.as_contraction() is not None]
    assert site.node.operands[0].as_slab() is None, "the SiLU product is A"
    assert _warp_atoms(down, _CTX, site.node), "the tensor-core tier is offered"


def test_a_split_projection_sibling_takes_a_pin_by_its_own_name() -> None:
    """An unsplit projection sibling is a kernel of its own name when its twin splits K, so a pin names it alone."""
    graph, _ = _mimo_kernel()
    with pinned_knobs({"REDUCE": "g2k"}):
        result, _ = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, lambda fork: fork.options[0])

    sibling = result.producer("out1").op
    assert isinstance(sibling, TileOp)
    assert sibling.name != result.producer("out0").op.name
    with pinned_knobs({f"PLACE@{sibling.name}/{_NO_SEAM}": "cut"}):
        scoped, sources = _CUT._placement_pins(sibling, True)
    assert scoped == ((f"PLACE@{_NO_SEAM}", "cut"),)
    assert sources == {f"PLACE@{_NO_SEAM}": f"PLACE@{sibling.name}/{_NO_SEAM}"}


def test_a_splits_partial_and_finalize_are_kernels_of_their_own_names() -> None:
    """A pin naming a piece splits that piece; its partial and finalize are two new kernels, each named by its own
    identity and launched under it."""
    from emmy.compiler.pipeline.fork import iter_leaves

    down = _mlp_down()
    with pinned_knobs({**_mlp_cuts(), f"REDUCE@{down.name}": "g4k"}):
        lowered, _ = Run(Pipeline.build(CUDA_PASSES), _CTX).resolve(_mlp_graph(), lambda fork: next(iter_leaves(fork.options)))
    cuda = [node for node in lowered.nodes.values() if type(node.op).__name__ == "CudaOp"]
    [partial] = [node for node in cuda if node.id.endswith("__partial")]
    [finalize] = [node for node in cuda if partial.id in node.inputs]
    assert down.name not in {node.op.kernel_name for node in cuda}
    assert partial.op.kernel_name != finalize.op.kernel_name


def test_a_kernel_pin_that_leaves_no_row_is_refused_by_name() -> None:
    """A kernel-scoped pin the named piece cannot take fails the compile with the pins that did it,
    instead of leaving the piece unscheduled and the pin realized by nothing."""
    with pytest.raises(ValueError, match="leave no schedule row"):
        _lower(_mlp_graph(), {**_mlp_cuts(), f"TILE@{_mlp_down().name}": "mma_m16n8k16_f16_f32/f64x64"})


@pytest.mark.parametrize("rows", [1, 2])
def test_computed_operand_cut_keeps_bf16_before_fp8_output(rows) -> None:
    """A later FP8 encode cannot change the precision of an earlier contraction operand."""
    from emmy.compiler.backend.cuda.ptxas import compile_to_cubin, ptxas_path
    from emmy.compiler.dtype import BF16, F8E4M3

    graph, root = _lifted(
        f"""
for m in 0..{rows}:
  for n in 0..4:
    for k in 0..8:
      xv = load x[m, k]
      squared = multiply(xv, xv)
      bf16 rounded = copy(squared)
      wv = load w[k, n]
      p = multiply(rounded, wv)
      acc <- add(acc, p) over k
    f8e4m3 encoded = to_f8e4m3(acc)
    out[m, n] = encoded
""",
        {"x": (rows, 8), "w": (8, 4)},
        {"out": (rows, 4)},
        "bf16",
        stored="f8e4m3",
    )
    (rounded,) = [seam for seam in cuttable_seams(root.op) if not _is_reduction(seam)]
    assert stored_as(root.op, (rounded,))[rounded][0] == "bf16"
    lowered = _lower(graph, {rounded.spelling: "cut"})
    producer = next(node for node in lowered.nodes.values() if isinstance(node.op, CudaOp) and "__place_" in node.id)
    assert producer.output.dtype == BF16
    assert lowered.buffer("out").dtype == F8E4M3
    if ptxas_path() is None:
        pytest.skip("ptxas unavailable")
    for node in lowered.nodes.values():
        if isinstance(node.op, CudaOp):
            assert compile_to_cubin(node.op.kernel_source, node.op.kernel_name, arch="sm_120a").exists()


def test_a_padded_read_is_stored_at_the_promotion_of_its_branches() -> None:
    """A padded read selects between a bf16 load and an f32 one, as an addition's operands promote: the value is
    f32, and so is the workspace a cut at it stores. The pieces compute what the fused kernel does."""
    padded = """
      xv{s} = load x[m, {k} < 4 ? {k} : 0]
      let f32 one{s} = 1.0
      padded{s} = select:
        xv{s} when {k} < 4
        one{s} when true
      yv{s} = load y[m, {k}]
      v{s} = multiply(yv{s}, padded{s})"""
    body = f"""
for m in 0..8:
  for n in 0..8:
    for k in 0..8:{padded.format(s="", k="k")}
      wv = load w[k, n]
      p = multiply(v, wv)
      acc <- add(acc, p) over k
    out[m, n] = acc
  for k2 in 0..8:{padded.format(s="2", k="k2").replace("\n  ", "\n")}
    side[m, k2] = v2
"""
    shapes = {"x": (8, 4), "y": (8, 8), "w": (8, 8)}
    graph = Graph()
    for name, dtype in (("x", "bf16"), ("y", "f32"), ("w", "f32")):
        _input(graph, name, shapes[name], dtype)
    ports = (Tensor("out", (8, 8), "f32"), Tensor("side", (8, 8), "f32"))
    graph.add_node(LoopOp(body=parse_body(body)), ["x", "y", "w"], outputs=ports, node_id="out")
    graph.inputs, graph.outputs = ["x", "y", "w"], ["out", "side"]
    lifted = Pipeline.build(["tile/lift"]).run(graph, ctx=_CTX)
    (root,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    root.op = root.op.with_io(lifted, root)
    (seam,) = [
        seam
        for seam in cuttable_seams(root.op)
        if seam.target is not None and any(isinstance(stmt, Select) for stmt in seam.target.body.definitions.values())
    ]
    assert stored_as(root.op, (seam,))[seam][0] == "f32"

    fragment = realize(root, (seam,))
    rng = np.random.default_rng(0)
    values = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()}
    fused = dict(zip(root.op.loop.outputs, root.op.loop.forward(*(values[name] for name in root.op.loop.inputs)), strict=True))
    pieces = [fragment.nodes[name].op.loop for name in fragment.topological_order() if isinstance(fragment.nodes[name].op, TileOp)]
    assert len(pieces) == 2
    for piece in pieces:
        got = piece.forward(*(values[name] for name in piece.inputs))
        values.update(zip(piece.outputs, got if isinstance(got, tuple) else (got,), strict=True))
    for name, expected in fused.items():
        np.testing.assert_allclose(values[f"{name}__placed"], expected, rtol=1e-6)


@pytest.mark.usefixtures("room_for_workers")
def test_a_worker_built_arm_brings_its_pieces_facts_back() -> None:
    """An arm built on a worker comes back with every piece's derived body, exact identity and stamps memoized on
    the piece, so the pick featurizes and prices a hundred arms without lowering each piece again on the parent;
    the pieces the featurizer reads are those very instances."""
    from emmy.compiler.pipeline.fork import _PIECE_FACTS, parallel_expand
    from emmy.compiler.pipeline.search import features
    from emmy.compiler.pipeline.search.features import kernel_pieces

    match, graph = _case_match("attention/rmsnorm-gqa-b-cut.json")
    arms = [option for option in _CUT.rewrite(match, graph.nodes[match.root_node_id]) if _is_structural_option(option)]
    assert len(arms) > 1
    parallel_expand(arms, workers=2)
    for arm in arms:
        (fragment,) = arm.expand()
        pieces = kernel_pieces(fragment)
        assert pieces and all(op is fragment.nodes[name].op for name, op in ((op.name, op) for op, _ in pieces) if name in fragment.nodes)
        for op, _ in pieces:
            assert set(_PIECE_FACTS) <= set(op.__dict__), op.name
            assert features.stamps(op) is op.__dict__["_stamps"]


@pytest.mark.usefixtures("room_for_workers")
def test_parallel_split_preserves_every_output_buffer() -> None:
    """Worker-built split arms redirect the secondary port before a later cut reads it."""
    from emmy.compiler.pipeline.fork import parallel_expand

    n, k = Axis("n", 4), Axis("k", 256)
    tile = TileOp(
        op=contraction(k, slab("xv", "x", "k"), (slab("av", "a", "k", "n"), "first"), (slab("bv", "b", "k", "n"), "second")),
        place=Placement(free=(n,)),
        axes=(n, k),
        output_specs=tuple(OutputSpec(_stmt(f"{name}[n] = {value}")) for name, value in (("out0", "first"), ("out1", "second"))),
        placement_decided=True,
    )
    graph = Graph()
    _input(graph, "x", (256,))
    for name in ("a", "b"):
        _input(graph, name, (256, 4))
    graph.add_node(tile, ["x", "a", "b"], outputs=(Tensor("out0", (4,), "f16"), Tensor("out1", (4,), "f16")))
    graph.add_node(ElementwiseOp("negative"), ["out1"], Tensor("consumer", (4,), "f16"))
    graph.inputs, graph.outputs = ["x", "a", "b"], ["out0", "consumer"]

    def choose(point):
        point.match.graph.validate()
        arms = [option for option in point.options if _is_structural_option(option)]
        if point.node_id == "out0":
            assert len(arms) > 1
            parallel_expand(arms, workers=2)
            return next(arm for arm in arms if "g2k" in arm.knobs.values())
        return point.options[0]

    result, _ = Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, choose)
    result.validate()
    assert result.outputs == ["out0", "consumer"]
    assert result.nodes["consumer"].inputs == ["out1"]
    assert result.buffer("out1") is not None


def _piece_identities(fragment: Graph) -> list[str]:
    pieces = [node.op.with_io(fragment, node) for node in fragment.nodes.values() if isinstance(node.op, TileOp)]
    return [piece.identity_key(with_io=True) for piece in pieces]


def test_no_cut_hands_the_kernel_back_as_one_of_its_pieces() -> None:
    """A kernel that stores one reduction's sums has that reduction as a subroutine. Cutting it there makes the
    reduction a kernel that writes a workspace laid out as the kernel's own output, which is the kernel again, and
    leaves a copy. A tune stored that as a decision whose piece is its parent, and every later compile that priced
    the kernel ran without end. The cut is not offered, and neither is it where the store narrows the sums to BF16:
    what is left would only convert them."""
    body = """
for a0 in 0..64:
  in5 = load s[a0]
  v2 = rsqrt(in5)
  for a1 in 0..128:
    for a2 in 0..256:
      in0 = load x[a0, a2]
      v3 = in0 * v2
      in1 = load k[a1, a2]
      v0 = in1 * v3
      acc0 <- add(acc0, v0) over a2
    out[a0, a1] = acc0
"""
    for dtype in ("f32", "bf16"):
        graph, root = _lifted(body, {"s": (64,), "x": (64, 256), "k": (128, 256)}, {"out": (64, 128)}, "f32", stored=dtype)
        whole = root.op.identity_key(with_io=True)
        cuts = [arm for arm in _CUT.rewrite(_match(graph, root), root) if "cut" in arm.knobs.values()]
        assert cuts and not any(_is_reduction(seam) for seam in cuttable_seams(root.op))
        assert all(whole not in _piece_identities(arm.materialize()) for arm in cuts)


def test_an_operand_decoded_from_codes_the_kernel_quantized_is_cut_at_the_codes() -> None:
    """A contraction that reads the kernel's own quantized activation decoded offers the codes as its seam: the cut
    stores them at the storage dtype and the reader decodes them."""
    _, root = _lifted(
        """
for m in 0..2:
  for n in 0..4:
    for k in 0..8:
      xv = load x[m, k]
      squared = multiply(xv, xv)
      f8e4m3 codes = to_f8e4m3(squared)
      f16 decoded = from_f8e4m3(codes)
      wv = load w[k, n]
      p = multiply(decoded, wv)
      acc <- add(acc, p) over k
    out[m, n] = acc
""",
        {"x": (2, 8), "w": (8, 4)},
        {"out": (2, 4)},
    )
    (codes,) = [seam for seam in cuttable_seams(root.op) if not _is_reduction(seam)]
    assert stored_as(root.op, (codes,))[codes][0] == "f8e4m3"
    pieces = [node.op.loop.body for node in realize(root, (codes,)).nodes.values() if isinstance(node.op, TileOp)]
    assert sorted("from_f8e4m3" in str(body) for body in pieces) == [False, True]


def test_a_recurrence_whose_step_reads_decoded_codes_keeps_its_seed() -> None:
    """The codes a kernel quantized are a seam inside a recurrence's step too. Reading the step through the codes
    gives the recurrence another step and the seed it had: a recurrence without one is no subroutine."""
    _, root = _lifted(
        """
sub zero(p0 in 0..4) -> v0:
  let f16 v0 = 0.0
sub state(p0 in 0..3, p1 in 0..4) -> v3 seed zero[]:
  for k in 0..8:
    xv = load x[p0, k]
    squared = multiply(xv, xv)
    f8e4m3 codes = to_f8e4m3(squared)
    f16 decoded = from_f8e4m3(codes)
    wv = load w[k, p1]
    p = multiply(decoded, wv)
    acc <- add(acc, p) over k
  v1 = recur(p0 - 1, p1)
  f16 v3 = acc + v1
for a0 in 0..3:
  for a1 in 0..4:
    v0 = call state[x, w](a0, a1)
    out[a0, a1] = v0
""",
        {"x": (3, 8), "w": (8, 4)},
        {"out": (3, 4)},
    )
    (codes,) = [seam for seam in cuttable_seams(root.op) if not _is_reduction(seam)]
    assert stored_as(root.op, (codes,))[codes][0] == "f8e4m3"
    assert len([target for target in definitions(outlined(root.op)) if target.seed is not None]) == 1


def test_a_cut_of_a_recurrence_from_a_number_stores_its_steps_at_the_promotion_of_the_number_and_the_step() -> None:
    """A recurrence cut into the kernel of its steps stores them in a workspace of the state's type: the promotion of
    its seed and its step. An integer zero written in place and a 16-bit step make an f32 state."""
    _, root = _lifted(
        """
sub zero(p0 in 0..4) -> v0:
  let v0 = 0
sub walk(p0 in 0..3, p1 in 0..4) -> v1 seed zero[]:
  back = recur(p0 - 1, p1)
  x = load a[p0, p1]
  v1 = x + back
for a0 in 0..2:
  for a1 in 0..4:
    last = call walk[a](2, a1)
    y = load c[a0, a1]
    o = last * y
    out[a0, a1] = o
""",
        {"a": (3, 4), "c": (2, 4)},
        {"out": (2, 4)},
    )
    (walk,) = cuttable_seams(root.op)
    # The number has a type of its own and no buffer gives it one, whether it is written in place or as a subroutine.
    assert str(walk.target.seed.dtype) in ("int", "i32")
    fragment = realize(root, (walk,))
    (steps,) = (node for node in fragment.nodes.values() if isinstance(node.op, TileOp) and node.output.name != "out")
    assert [str(tensor.dtype) for tensor in steps.outputs] == ["f32"]


def test_a_measured_decision_of_two_seams_is_picked_from_the_db_with_no_pin() -> None:
    """A decision of several seams is no arm of the ballot, but a measured one is still a candidate: its routing row
    and its pieces' rows in the DB price it at the fork, and the compile takes it, with no pin, over the unmeasured
    fused kernel. The pieces are the kernels the decision minted."""
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden import import_rows
    from emmy.compiler.pipeline.search.policy.greedy import greedy_decide

    graph = _norm_residual_graph()
    document = inventory_document(graph)
    [target] = document.targets()
    tile = target.op()
    two = [seam for seam in cuttable_seams(tile) if seam.target is not None][:2]
    decision = {seam.spelling: "cut" for seam in two}
    assert len(decision) == 2
    alone = Graph()
    for name, tensor in tile.inputs.items():
        alone.add_node(InputOp(), [], tensor, node_id=name)
    root = alone.add_node(tile, list(tile.inputs), next(iter(tile.outputs.values())), node_id=next(iter(tile.outputs)))
    ballot = [option.knobs for option in _CUT._placement_forks(alone.nodes[root], tile)]
    assert decision not in ballot, "the decision of two seams is no arm of the ballot"
    document, route = _routed(document, decision)
    assert route is not None and len(route.children) >= 2
    ctx = Context.from_target((12, 0), gpu_name=document.gpu_name or None)
    db = SearchDB()
    import_rows(db, ctx, document, document.rows, source="golden:test")

    def built(evidence) -> set[str]:
        lowered = Pipeline.build(LOOP_PASSES).run(graph.copy(), ctx=ctx)
        decide = greedy_decide(prior=None, placement_prior=None, db=evidence)
        terminal, _ = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=ctx).resolve(lowered, decide)
        return {node.op.identity_key(with_io=True) for node in terminal.nodes.values() if isinstance(node.op, TileOp)}

    pieces = {document.kernel(ref).exact_identity for ref in route.children}
    assert pieces <= built(db)
    assert not pieces <= built(None), "with nothing measured the fork takes its first arm, the fused kernel"


_LAST_STEP = """
sub zero(p0 in 0..4) -> v0:
  let v0 = 0
sub walk(p0 in 0..3, p1 in 0..4) -> v1 seed zero[]:
  back = recur(p0 - 1, p1)
  x = load a[p0, p1]
  v1 = x + back
for a0 in 0..2:
  for a1 in 0..4:
    last = call walk[a](2, a1)
    y = load c[a0, a1]
    o = last * y
    out[a0, a1] = o
"""


@pytest.mark.parametrize(
    ("body", "stored"),
    [(_LAST_STEP, (4,)), (_LAST_STEP.replace("walk[a](2, a1)", "walk[a](a0 + 1, a1)"), (3, 4))],
    ids=["the last step alone", "more than one step"],
)
def test_a_cut_of_a_recurrence_says_the_shape_of_the_steps_it_stores(body: str, stored: tuple[int, ...]) -> None:
    _, root = _lifted(body, {"a": (3, 4), "c": (2, 4)}, {"out": (2, 4)})
    assert _held_to_what_they_leave(root) == [left_text([(((2, 4),), (stored,)), ((stored,), ())])]


def _held_to_what_they_leave(root: Node) -> list[str]:
    """What each cut of the ballot says it leaves (``DeferredFork.leaves_kernels``), each held to the kernels it leaves
    once built: as many, over the same buffers."""
    said = []
    for option in _CUT._placement_forks(root, root.op):
        if option.leaves_kernels is not None:
            nodes = [node for node in option.expand()[0].nodes.values() if isinstance(node.op, TileOp)]
            named = {tensor.name: tuple(tensor.shape) for node in nodes for tensor in node.outputs}
            built = [
                (tuple(tuple(tensor.shape) for tensor in node.outputs), tuple(named[name] for name in node.inputs if name in named))
                for node in nodes
            ]
            left = option.leaves_kernels()
            assert sum(bool(writes) for writes, _ in left) == len(built), option.knobs
            kernels = [
                (Counter(map(str, writes)), frozenset(map(str, reads))) for writes, reads in json.loads(left_text(built)[len("left ") :])
            ]
            assert can_price(left_text(left), kernels), option.knobs
            said.append(left_text(left))
    return said


def test_only_a_cut_a_measured_kernel_can_price_is_built_and_the_cheapest_is_picked() -> None:
    """A cut has a price where each of its pieces is a measured kernel, so one that leaves a kernel over buffers no
    measured kernel has the shapes of has none: the pick does not build it to learn that. The cut whose pieces are
    measured keeps its price. What was asked in vain is part of what the compile read, so a row that changes the answer
    moves the digest."""
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.policy.greedy import _route_candidates, evidence_reads

    document = inventory_document(_norm_residual_graph())
    [target] = document.targets()
    tile = target.op()
    alone = Graph()
    for name, tensor in tile.inputs.items():
        alone.add_node(InputOp(), [], tensor, node_id=name)
    root = alone.add_node(tile, list(tile.inputs), next(iter(tile.outputs.values())), node_id=next(iter(tile.outputs)))
    left = _held_to_what_they_leave(alone.nodes[root])
    assert len(set(left)) > 1, "cuts of one shape alone would show nothing"

    def fork() -> tuple[ForkPoint, list]:
        options = _CUT._placement_forks(alone.nodes[root], tile)
        match = Match(graph=alone, root_node_id=root, rule=Rule(name="test", pattern=[]))
        return ForkPoint(match=match, options=options, root_op=tile, ctx=_CTX), [
            option for option in options if option.leaves_kernels is not None
        ]

    def measured(db, pieces, us: float) -> None:
        for piece in pieces:
            db.record_kernel(kernel_row(piece))
            db.record_perf(_CTX, piece.identity_key(with_io=True), bindings={}, knobs={"WORK": "w1x8"}, status="ok", us=us)

    def pieces_of(option) -> list[TileOp]:
        fragment = option.expand()[0]
        return [node.op.with_io(fragment, node) for node in fragment.nodes.values() if isinstance(node.op, TileOp)]

    _, cuts = fork()
    other = next(at for at, each in enumerate(left) if each != left[0])
    db = SearchDB()
    measured(db, pieces_of(cuts[0]), 1.0)
    known = [can_price(each, db.shapes(_CTX)) for each in left]
    assert known[0] and not known[other]
    point, cuts = fork()
    with evidence_reads() as read:
        priced = _route_candidates(point, db)
    assert [option.knobs for option, _ in priced] == [cuts[0].knobs]
    assert [("_built" in cut.__dict__) for cut in cuts] == known
    assert {each for each, priced in zip(left, known, strict=True) if not priced} == {name for name in read if name.startswith("left ")}

    before = db.evidence_digest(_CTX, read)
    measured(db, pieces_of(fork()[1][other]), 0.1)
    assert db.evidence_digest(_CTX, read) != before
    point, cuts = fork()
    assert min(_route_candidates(point, db), key=lambda found: found[1])[0].knobs == cuts[other].knobs


_MIRROR = """
for i in 0..4:
  for k in 0..8:
    u = load a[i, k]
    f = exp(u)
    s <- add(s, f) over k
  for k in 0..8:
    v = load b[i, k]
    g = exp(v)
    t <- add(t, g) over k
  c = load x[i]
  m = s * c
  n = t * c
  p[i] = m
  q[i] = n
"""


@pytest.mark.parametrize("cut", ["1", "2"])
def test_of_two_alike_values_the_cut_that_was_measured_is_taken(cut: str) -> None:
    """Two values of one kind over two buffers, each stored by an output of its own. A cut of either leaves one kernel in two
    orders, and where that kernel was cut again its pieces price both cuts alike. The rows of a piece are read in the order
    it was measured in alone, so the pick takes the cut that was measured."""
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.dataset.kernel import KernelKey
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.policy.greedy import greedy_decide

    graph, root = _lifted(_MIRROR, {"a": (4, 8), "b": (4, 8), "x": (4,)}, {"p": (4,), "q": (4,)})
    cutting = Pipeline.build(["tile/lift", "tile/cut"])
    db = SearchDB()

    def taken(node: Node, part: str) -> tuple[dict, list[Node]]:
        """The one cut of ``node`` whose key has ``part``, stored as a decision, and the kernels it leaves."""
        (arm,) = (dict(option.knobs) for option in _CUT._placement_forks(node, node.op) if any(part in key for key in option.knobs))
        alone = Graph()
        for name, tensor in node.op.inputs.items():
            alone.add_node(InputOp(), [], tensor, node_id=name)
        alone.add_node(node.op, list(node.op.inputs), outputs=tuple(node.op.outputs.values()), node_id=next(iter(node.op.outputs)))
        alone.inputs, alone.outputs = list(node.op.inputs), list(node.op.outputs)
        with pinned_knobs(arm):
            left = Pipeline.build(["tile/cut"]).run(alone, ctx=_CTX)
        nodes = [node for node in left.nodes.values() if isinstance(node.op, TileOp)]
        for piece in nodes:
            piece.op = replace(piece.op, placement_decided=False).with_io(left, piece)
        for op in (node.op, *(piece.op for piece in nodes)):
            db.record_kernel(kernel_row(op).keyed(op.identity_key(with_io=True), KernelKey.of(op)))
        db.record_routing(
            RoutingRow(node.op.identity_key(with_io=True), arm, tuple(piece.op.identity_key(with_io=True) for piece in nodes))
        )
        return arm, nodes

    arm, pieces = taken(root, f".{cut}")
    (value,) = (piece for piece in pieces if len(piece.op.outputs) == 1)
    (rest,) = (piece for piece in pieces if piece is not value)
    for piece in (value, *taken(rest, "store.")[1]):
        # A kernel that sums and multiplies is dear, so keeping the values in the outputs' kernels does not pay.
        us = 10.0 if len(piece.op.inputs) == 2 and "x" in piece.op.inputs and value.id not in piece.op.inputs else 1.0
        db.record_perf(_CTX, piece.op.identity_key(with_io=True), bindings={}, knobs={"WORK": "w1x8"}, status="ok", us=us)
    _, trace = Run(pipeline=cutting, ctx=_CTX).resolve(graph, greedy_decide(prior=None, db=db))
    assert next(dict(decision.knob_delta) for decision in trace if decision.node_id == root.id) == arm
