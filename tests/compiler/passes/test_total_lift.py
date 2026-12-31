"""Canonical Loop IR lifts completely into a Fold tree without recognition.

The prologue-placement tests at the end were deleted with the recognition-era suite and are
RESTORED: one of them guards a miscompile that actually shipped (the decode-attention ``v1``/``v3``
defect, where a pure prologue value sank past the statement that reads it and the lowered kernel
referenced an undefined name). Deleting a regression test for a fixed miscompile removes the only
thing that would notice it coming back — and it comes back silently, as a compile or a wrong
number, never as a slow kernel.
"""

from __future__ import annotations

from dataclasses import replace
from textwrap import indent

import numpy as np
import pytest

from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.stmt import Body, Load, Loop, parse_body
from emmy.compiler.ir.tensor.ir import ReduceOp
from emmy.compiler.ir.tile.ops import loaded_buffers
from emmy.compiler.ir.tile.path import sites
from emmy.compiler.pipeline import TILE_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
from tests.compiler.helpers import same_computation
from tests.compiler.terms import contraction, slab


def deep_defines(node) -> tuple[str, ...]:
    """Every name a term tree or statement defines — lift bodies and exposed names, operands included."""
    if isinstance(node, Fold):
        inner = (name for stmt in node.lift.body for name in deep_defines(stmt))
        return (*inner, *node.exposes, *(name for edge in node.operands for name in deep_defines(edge)))
    return (*node.defines(), *(name for body in node.nested() for stmt in body for name in deep_defines(stmt)))


def _grid(tile) -> frozenset[str]:
    """The kernel-scope binding: the grid binds the free axes, the term opens its output sweeps."""
    return frozenset(axis.name for axis in tile.place.free)


def _tile(body: Body):
    graph = Graph()
    graph.add_node(LoopOp(body=body), [], Tensor("out", (1,)), node_id="out")
    graph.outputs = ["out"]
    return Pipeline.build(["tile/lift"], select=["lift"]).run(graph).nodes["out"].op


def _matmul_body() -> Body:
    return parse_body(
        """
        for m in 0..32:
            for n in 0..64:
                for k in 0..128:
                    xv = load x[m, k]
                    wv = load w[n, k]
                    prod = multiply(xv, wv)
                    acc <- add(acc, prod) over k
                out[m, n] = acc
        """
    )


def test_matmul_cell_lifts_and_canonicalizes_as_contraction() -> None:
    tile = _tile(_matmul_body())
    assert [axis.extent for axis in tile.place.free] == [Dim(32), Dim(64)]
    node = tile.op
    assert isinstance(node, Fold) and node.axis is not None
    assert node.as_contraction() is not None
    assert [edge.as_slab().load.input for edge in node.operands] == ["x", "w"]
    assert len(tile.output_specs) == 1 and tile.output_specs[0].sweep == ()


def test_epilogue_stays_in_the_projection_body() -> None:
    tile = _tile(
        parse_body(
            """
            for m in 0..32:
                for n in 0..64:
                    for k in 0..128:
                        xv = load x[m, k]
                        wv = load w[n, k]
                        prod = multiply(xv, wv)
                        acc <- add(acc, prod) over k
                    bias = load b[n]
                    outv = add(acc, bias)
                    out[m, n] = outv
            """
        )
    )
    node = tile.op
    assert isinstance(node, Fold) and node.axis is None and len(node.operands) == 1
    assert node.operands[0].axis is not None
    assert {stmt.input for stmt in node.lift.body if isinstance(stmt, Load)} == {"b"}


def test_a_product_argument_computed_in_the_step_factors_into_a_cone_operand() -> None:
    """The norm→linear step ``acc += (x[m,k] * r[m]) * w[n,k]`` is a semiring step whose A is
    COMPUTED: formation hoists the ``x * r`` chain into a zero-axis operand so the lift is the
    product alone and the term reads as a contraction, A first, over the cone and the weight slab."""
    tile = _tile(
        parse_body(
            """
            for m in 0..32:
                for n in 0..64:
                    for k in 0..128:
                        xv = load x[m, k]
                        rv = load r[m]
                        xn = multiply(xv, rv)
                        wv = load w[n, k]
                        prod = multiply(xn, wv)
                        acc <- add(acc, prod) over k
                    out[m, n] = acc
            """
        )
    )
    node = tile.op
    view = node.as_contraction()
    assert view is not None and (tile.axis_of(view.left).extent, tile.axis_of(view.right).extent) == (Dim(32), Dim(64))
    cone, weight = node.operands
    assert cone.axis is None and len(cone.exposes) == 1 and weight.as_slab().load.input == "w"
    assert {edge.as_slab().load.input for edge in cone.operands} == {"x", "r"}
    assert [stmt.value.operation.name for stmt in node.lift.body] == ["multiply"]


def test_non_distributing_lift_stays_planar() -> None:
    tile = _tile(
        parse_body(
            """
            for m in 0..32:
                for n in 0..64:
                    for k in 0..128:
                        xv = load x[m, k]
                        wv = load w[n, k]
                        prod = maximum(xv, wv)
                        acc <- add(acc, prod) over k
                    out[m, n] = acc
            """
        )
    )
    node = tile.op
    assert isinstance(node, Fold) and node.axis is not None and node.axis is not None
    assert node.as_contraction() is None


def test_the_contraction_reading_gates_on_the_semiring() -> None:
    """Formation stores any product; the BILINEAR reading is what a ``(⊗, ⊕)`` pair that is not a
    registered semiring never gets."""
    a, b = slab("av", "a", "m", "k"), slab("bv", "b", "n", "k")
    assert contraction("k", a, (b, "acc"), product="maximum").as_contraction() is None
    view = contraction("k", a, (b, "acc")).as_contraction()
    assert (view.product.name, view.plus.name) == ("multiply", "add")


def test_total_lift_fires_through_the_pipeline() -> None:
    graph = Graph()
    graph.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4, 8)), node_id="x")
    graph.add_node(op=ReduceOp(op="sum", axis=-1), inputs=["x"], output=Tensor("o", (4, 1)), node_id="o")
    graph.inputs, graph.outputs = ["x"], ["o"]
    lowered = Pipeline.build(TILE_PASSES).run(graph)

    from emmy.compiler.ir.tile import TileOp

    assert any(isinstance(node.op, TileOp) for node in lowered.nodes.values())


def test_a_store_in_each_branch_of_a_conditional_is_refused_by_name() -> None:
    """An output specification is one store under at most one predicate. A conditional that stores in both of its
    branches is no such list, so the lift refuses it. No lowering writes one: a choice of two values is a select."""
    body = parse_body(
        """
        for m in 0..4:
            c = load flag[m]
            xv = load x[m]
            yv = load y[m]
            if c > 0:
                out[m] = xv
            else:
                out[m] = yv
        """
    )
    with pytest.raises(ValueError, match="cannot be represented as output specifications"):
        _tile(body)


def test_singleton_reduce_over_an_enclosing_value_lifts_to_what_it_computes() -> None:
    """Decode softmax can hoist its sole value ahead of the extent-one max/sum loop.  The lifted term
    computes that maximum, and never asks a fold lambda to return a name defined only by its enclosing
    projection."""
    body = parse_body(
        """
        for m in 0..4:
            xv = load x[m]
            for k in 0..1:
                acc <- maximum(acc, xv) over k
            out[m] = acc
        """
    )

    tile = _tile(body)

    graph = Graph()
    graph.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4,)), node_id="x")
    graph.add_node(op=LoopOp(body=body), inputs=["x"], output=Tensor("out", (4,)), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    values = np.array([3.0, -2.0, 7.5, 0.25], dtype=np.float32)
    result = NumpyBackend().run(NumpyBackend().compile(graph), input_data={"x": values})[0].outputs["out"]

    assert tuple(axis.extent for axis in tile.place.free) == (Dim(4),)
    assert isinstance(tile.op, Fold)
    assert tile.op.lower(_grid(tile), tile.output_specs, tile.axes)[-1].value in deep_defines(tile.op)
    assert same_computation(tile.loop_body, body)
    np.testing.assert_array_equal(result, values)


def test_sibling_q_and_kv_regions_total_lift_with_separate_outputs() -> None:
    """A shared row feeding different Q and K/V extents remains one pure TileOp."""

    def product(axis: str, weight: str, acc: str) -> str:
        return f"""
                    x_{acc} = load x[m, k]
                    w_{acc} = load {weight}[{axis}, k]
                    p_{acc} = multiply(x_{acc}, w_{acc})
                    {acc} <- add({acc}, p_{acc}) over k"""

    body = parse_body(
        f"""
        for m in 0..3:
            for q in 0..4:
                for k in 0..5:{product("q", "wq", "q_acc")}
                q_out[m, q] = q_acc
            for kv in 0..2:
                for k in 0..5:{product("kv", "wk", "k_acc")}{product("kv", "wv", "v_acc")}
                k_out[m, kv] = k_acc
                v_out[m, kv] = v_acc
        """
    )

    tile = _tile(body)

    # The root projection has nothing of its own: its operands are the q contraction and the k/v
    # pair, the two folds of one loop over their shared row; the writes are boundary specs. Each output
    # loop's axis is a contraction output, but neither is the kernel's SHARED output sweep — the q
    # store does not ride kv, nor the k/v stores q — so post-init leaves both as sweeps: promoting
    # one would evaluate the other region once per cell of it. The row alone is on the grid.
    assert tile.op.axis is None and not tile.op.lift.body
    assert sorted((edge.as_contraction() is not None, len(edge.exposes)) for edge in tile.op.operands) == [(True, 1), (True, 2)]
    assert [axis.extent for axis in tile.place.free] == [Dim(3)]
    sweeps = {spec.write.output: [axis.extent for axis in spec.sweep] for spec in tile.output_specs}
    assert sweeps == {"q_out": [Dim(4)], "k_out": [Dim(2)], "v_out": [Dim(2)]}
    # The closed program opens the two sweeps as SIBLING loops under the row: no term is evaluated
    # over both, so neither nests in the other.
    (m_loop,) = tile.loop_body
    assert {loop.axis.extent for loop in m_loop.body} == {Dim(2), Dim(4)} and len(m_loop.body) == 2, "sibling sweeps, not a chain"
    assert {write.output for loop in m_loop.body for write in loop.body.writes} == {"q_out", "k_out", "v_out"}
    seam_scopes = {frozenset(axis.extent for axis in seam.target.axes) for seam in cuttable_seams(tile) if seam.target is not None}
    assert {frozenset((Dim(3), Dim(4))), frozenset((Dim(3), Dim(2)))} <= seam_scopes


def test_which_output_takes_which_value_adds_no_layer_to_the_tree() -> None:
    """Which output takes which value is the stores' to say, not the tree's: two accumulators of one reduce stored
    in either order are the same twin term at the root, so a kernel offers the same sites however a cut numbered
    its outputs. A root that only reordered them gave one body two trees."""

    def twin(first: str, second: str):
        body = parse_body(
            f"""
            for m in 0..3:
                for n in 0..4:
                    for k in 0..5:
                        xv = load x[m, k]
                        av = load a[n, k]
                        bv = load b[n, k]
                        pa = multiply(xv, av)
                        pb = multiply(xv, bv)
                        acc_a <- add(acc_a, pa) over k
                        acc_b <- add(acc_b, pb) over k
                    out_0[m, n] = {first}
                    out_1[m, n] = {second}
            """
        )
        return lift_loop_op(LoopOp(body=body), body=body)

    straight, crossed = twin("acc_a", "acc_b"), twin("acc_b", "acc_a")
    assert [spec.write.values for spec in crossed.output_specs] == [("acc_b",), ("acc_a",)]
    assert crossed.op.axis is not None, "the twin reduce is the root, under no reordering map"
    assert crossed.op == straight.op


def test_an_output_sweeps_epilogue_lifts_to_a_term_declaring_the_sweep_axis() -> None:
    """The per-cell projection under an output loop is a zero-axis term of the level, evaluated
    over the sweep coordinate it declares and reading the reduce as an operand; the root wrapper
    over it dissolves, the sweep axis (a contraction output) promotes onto the grid, and the
    store follows the term's exposed value."""
    tile = _tile(
        parse_body(
            """
            for m in 0..3:
                for n in 0..4:
                    for k in 0..5:
                        xv = load x[m, k]
                        wv = load w[n, k]
                        p = multiply(xv, wv)
                        acc <- add(acc, p) over k
                    b = load bias[n]
                    y = add(acc, b)
                    out[m, n] = y
            """
        )
    )

    epilogue = tile.op
    assert epilogue.axis is None and len(epilogue.exposes) == 1
    assert [edge.as_contraction() is not None for edge in epilogue.operands] == [True]
    assert Dim(4) in {axis.extent for axis in tile.axes if axis.name in epilogue.free_axes}
    assert [axis.extent for axis in tile.place.free] == [Dim(3), Dim(4)]
    (spec,) = tile.output_specs
    assert spec.write.values == epilogue.exposes and spec.sweep == ()
    assert [type(stmt).__name__ for stmt in tile.op.lower(_grid(tile), tile.output_specs, tile.axes)] == ["Loop", "Load", "Assign", "Write"]


def test_nested_output_sweep_preserves_an_intermediate_value() -> None:
    """A cell stores both its transformed result and an intermediate broadcast by a nested sweep."""
    body = parse_body(
        """
        for m in 0..2:
            scale = load s[m]
            for k in 0..3:
                xv = load x[m, k]
                v = multiply(scale, xv)
                q = exp(v)
                coded[m, k] = q
                for n in 0..4:
                    broadcast[m, k, n] = v
        for r in 0..5:
            zv = load z[r]
            tail[r] = zv
        """
    )
    graph = Graph()
    for name, shape in {"s": (2,), "x": (2, 3), "z": (5,)}.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    outputs = [Tensor("coded", (2, 3)), Tensor("broadcast", (2, 3, 4)), Tensor("tail", (5,))]
    loop = LoopOp(body=body, inputs={name: graph.buffer(name) for name in ["s", "x", "z"]}, outputs={t.name: t for t in outputs})
    tile = lift_loop_op(loop)
    graph.add_node(LoopOp(body=tile.loop_body, inputs=loop.inputs, outputs=loop.outputs), ["s", "x", "z"], outputs=outputs, node_id="coded")
    graph.inputs, graph.outputs = ["s", "x", "z"], ["coded", "broadcast", "tail"]
    values = {
        "s": np.array([0.5, -0.25], dtype=np.float32),
        "x": np.arange(6, dtype=np.float32).reshape(2, 3),
        "z": np.arange(5, dtype=np.float32),
    }
    backend = NumpyBackend()
    got = backend.run(backend.compile(graph), input_data=values)[0].outputs
    intermediate = values["s"][:, None] * values["x"]
    np.testing.assert_allclose(got["coded"], np.exp(intermediate), rtol=1e-6)
    np.testing.assert_array_equal(got["broadcast"], np.broadcast_to(intermediate[..., None], (2, 3, 4)))
    np.testing.assert_array_equal(got["tail"], values["z"])


# ===================================================================
# Prologue placement (restored)
# ===================================================================


def test_reduce_feeding_prologue_reaches_the_fold_step() -> None:
    """A pure prologue value the reduce body reads must reach the fold's step; an epilogue-only
    value must not.

    The lift closes the fold over the prologue value it reads: the load arrives as the fold's own
    slab operand, hoisted once ahead of the loop by ``Fold.lower``, rather than sunk into the step.
    What matters, and what the miscompile below is about, is only that the step can see it and
    that the epilogue-only value stays out of the fold."""
    node = _tile(
        parse_body(
            """
            for m in 0..8:
                scale = load s[0]
                bias = load b[0]
                for k in 0..16:
                    xv = load x[m, k]
                    sx = multiply(xv, scale)
                    acc <- add(acc, sx) over k
                outv = add(acc, bias)
                out[m] = outv
            """
        )
    ).op
    assert isinstance(node, Fold) and node.axis is None
    folds = [edge for edge in node.operands if edge.axis is not None]
    assert len(folds) == 1, "the reduce did not lift to exactly one fold"
    step = folds[0]
    buffers = {edge.as_slab().load.input for edge in step.operands if edge.as_slab() is not None}
    assert buffers == {"x", "s"}, "the fold's step cannot see the prologue value it multiplies by"
    assert {stmt.input for stmt in node.lift.body if isinstance(stmt, Load)} == {"b"}, "an epilogue-only value must not reach the fold"


def test_multi_pass_cell_defines_every_name_before_it_is_read() -> None:
    """The decode-attention ``v1``/``v3`` miscompile: a pure prologue value read by an EARLIER
    reduce pass must stay ahead of it. Sinking it into a later pass's lambda leaves the earlier
    pass reading an undefined name — a wrong kernel, not a slow one, and no numerics assert
    downstream attributes the wrong answer to placement.

    The subject is SDPA, the shape the defect came from: three passes over one cell, where the
    score feeds the maximum, the denominator AND the value product. The assertion is the general
    well-formedness invariant, so it survives however those passes are represented — every name a
    statement reads is defined by an earlier statement at the same or an enclosing level."""
    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES  # noqa: PLC0415

    graph, _, _ = graph_from_code(
        "F.scaled_dot_product_attention("
        "torch.randn(1, 1, 8, 4, dtype=torch.float16), "
        "torch.randn(1, 1, 8, 4, dtype=torch.float16), "
        "torch.randn(1, 1, 8, 4, dtype=torch.float16))"
    )
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    graph = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    tiles = [node.op for node in graph.nodes.values() if isinstance(node.op, TileOp)]
    assert tiles, "SDPA produced no Tile IR"

    def check(body, defined):
        for stmt in body:
            if isinstance(stmt, Loop):
                check(list(stmt.body), set(defined) | {stmt.axis.name})
                defined |= set(deep_defines(stmt))
                continue
            reads = set(stmt.deps())
            assert reads <= defined, f"{stmt} reads {sorted(reads - defined)} before definition"
            defined |= set(stmt.defines())

    for tile in tiles:
        check(list(tile.op.lower(_grid(tile), tile.output_specs, tile.axes)), {axis.name for axis in tile.place.free})


def _tile_with_shapes(body: Body, out_shape: tuple, inputs: dict) -> object:
    """Lift ``body`` with REAL operand and output shapes, which the size-one row reading needs."""
    graph = Graph()
    for name, shape in inputs.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    graph.add_node(LoopOp(body=body), list(inputs), Tensor("out", out_shape), node_id="out")
    graph.outputs = ["out"]
    return Pipeline.build(["tile/lift"], select=["lift"]).run(graph).nodes["out"].op


def _decode_body() -> Body:
    """``out[0, h, 0, n] = Σ_k q[0, h, 0, k] · v[0, h, k, n]`` — decode's expectation, whose row
    Loop IR elides at extent one and whose only other free axis, the head, BOTH operands read."""
    return parse_body(
        """
        for h in 0..8:
            for n in 0..16:
                for k in 0..32:
                    qv = load q[0, h, 0, k]
                    vv = load v[0, h, k, n]
                    prod = multiply(qv, vv)
                    acc <- add(acc, prod) over k
                out[0, h, 0, n] = acc
        """
    )


def test_a_contraction_with_no_row_binds_the_size_one_output_coordinate() -> None:
    """A term whose A owns no free axis has no row for any tier to tile: everything it reads it
    shares with the operand it multiplies, and a B that moves with its row is no slab per tile. The
    coordinate that would have been the row is the size-one output dimension normalization inlined,
    and the lift binds it back — into the OPERAND's index too, since a row an operand never reads
    leaves ``left_axes`` empty and is refused just the same.

    ``_implicit_unit_row`` cannot serve this shape: A reads the shared head coordinate, so the
    missing row must be bound into its index rather than merely announced in the placement.
    """
    tile = _tile_with_shapes(_decode_body(), (1, 8, 1, 16), {"q": (1, 8, 1, 32), "v": (1, 8, 32, 16)})
    bound = [axis for axis in tile.place.free if axis.extent == Dim(1)]
    assert len(bound) == 1, f"expected one bound row, got {[axis.name for axis in tile.place.free]}"
    row = bound[0].name
    view = tile.op.as_contraction()
    assert view is not None and view.left_axes == frozenset({row})
    reads = [edge.as_slab().load for edge in tile.op.operands if edge.as_slab() is not None]
    assert any(load.input == "q" and Var(row) in load.index for load in reads), "the row must be READ by A"
    assert all(load.input != "v" or Var(row) not in load.index for load in reads), "the value must not read the row"


def test_a_contraction_that_owns_a_row_gains_no_bound_axis() -> None:
    """The binding fires on a missing row only: a matmul already has one, and adding an extent-one
    axis there would change every such kernel's identity for nothing."""
    tile = _tile_with_shapes(_matmul_body(), (32, 64), {"x": (32, 128), "w": (64, 128)})
    assert [axis.extent for axis in tile.place.free] == [Dim(32), Dim(64)]


def test_a_sum_ahead_of_an_inner_parallel_loop_peels_onto_the_placement() -> None:
    """A row statistic the outer level computes as a sum (one node of the lift, as the normal form's affine form is one
    sum) is straight-line code like any ``Assign``: the inner parallel loop still peels onto the placement, so the
    kernel keeps both free axes and its vector tiles instead of an outer sweep over a hoisted operand."""
    tile = _tile(
        parse_body(
            """
            for r in 0..3:
                s = load stat[r]
                twice = add(s, s)
                scale = rsqrt(twice)
                for c in 0..4:
                    x = load x[r, c]
                    y = multiply(scale, x)
                    out[r, c] = y
            """
        )
    )
    assert [axis.extent for axis in tile.place.free] == [Dim(3), Dim(4)]
    assert tile.op.axis is None and tile.op.operands == ()
    assert sorted(type(stmt).__name__ for stmt in tile.op.lift.body) == ["Assign", "Assign", "Assign", "Load", "Load"]


def test_an_affine_chain_of_statements_lifts_as_one_projection() -> None:
    """A sum spread over statements (``t = a + b; u = t - c``) and the operations around it (``exp``, the product) are
    one pointwise term, which computes the one sum."""
    tile = _tile(
        parse_body(
            """
            for r in 0..8:
                a = load p[r]
                b = load q[r]
                c = load s[r]
                t = add(a, b)
                u = subtract(t, c)
                e = exp(u)
                v = multiply(e, 2.0)
                out[r] = v
            """
        )
    )
    assert tile.op.axis is None and tile.op.operands == ()
    meant = """
for r in 0..8:
    a = load p[r]
    b = load q[r]
    c = load s[r]
    v = 2.0 * exp(a + b - c)
    out[r] = v
"""
    assert same_computation(tile.loop_body, parse_body(meant))


def test_a_tree_spelling_and_its_chain_lift_to_one_computation() -> None:
    """A program spelled as trees, a store ahead of the statement that defines its value, and the same program spelled
    as a chain of named values are one computation, and each lifts to a term that computes it and offers a cut."""
    tree = parse_body(
        """
        for a0 in 0..32:
            in0 = load r[a0]
            for a1 in 0..64:
                for a2 in 0..128:
                    in1 = load w[a1, a2]
                    in2 = load x[a0, a2]
                    acc0 <- add(acc0, exp(in2) * in0 * in1) over a2
                in3 = load s[a1]
                out[a0, a1] = v0
                v0 = acc0 * in3 + in3
        """
    )
    chain = parse_body(
        """
        for a0 in 0..32:
            in0 = load r[a0]
            for a1 in 0..64:
                for a2 in 0..128:
                    in1 = load w[a1, a2]
                    in2 = load x[a0, a2]
                    e = exp(in2)
                    xn = multiply(e, in0)
                    prod = multiply(xn, in1)
                    acc0 <- add(acc0, prod) over a2
                in3 = load s[a1]
                scaled = multiply(acc0, in3)
                v0 = add(scaled, in3)
                out[a0, a1] = v0
        """
    )
    op, spelled = LoopOp(body=tree), LoopOp(body=chain)  # normalized at construction
    assert same_computation(op.body, spelled.body)
    lifted, from_chain = lift_loop_op(op), lift_loop_op(spelled, body=chain)
    assert same_computation(lifted.loop_body, chain) and same_computation(from_chain.loop_body, chain)
    assert cuttable_seams(replace(lifted, loop=op)) and cuttable_seams(replace(from_chain, loop=spelled))


def test_a_size_only_an_output_carries_lifts_as_an_extent() -> None:
    """The pager's base of its page-of-rank list: a scalar in, and the page count only on the output. The launch
    binds that size, so the lift reads it free; a stored copy of the kernel must lift alone to the same kernel."""
    body = parse_body(
        """
        let i64 v0 = n - 1
        a = load x[0]
        v1 = a + v0
        for p in 0..n~65:
            out[p] = v1
        """
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (1,)), node_id="x")
    graph.add_node(LoopOp(body=body), ["x"], Tensor("out", (Dim("n", hint=65),)), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    tile = Pipeline.build(["tile/lift"], select=["lift"]).run(graph).nodes["out"].op
    assert [spec.write.output for spec in tile.output_specs] == ["out"]


def test_a_read_kept_inside_its_buffer_lifts_as_one_loop_with_the_clamp_in_its_index() -> None:
    """A row read one place to the left, kept inside its buffer at both ends: the normal form keeps one loop and the
    clamp in the index, and cuts no loop where the index bends. The lifted kernel stores what the kernel does."""
    body = parse_body(
        """
        for j in 0..8:
            f32 a = load x[min(max(j - 1, 0), 5)]
            f32 b = load y[j]
            v = a * b
            out[j] = v
        """
    )
    assert not any(isinstance(stmt, Loop) and stmt.range is not None for stmt in LoopOp(body=body).body.iter())
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (6,)), node_id="x")
    graph.add_node(InputOp(), [], Tensor("y", (8,)), node_id="y")
    graph.add_node(LoopOp(body=body), ["x", "y"], Tensor("out", (8,)), node_id="out")
    graph.inputs, graph.outputs = ["x", "y"], ["out"]
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    tile = lifted.nodes["out"].op
    assert not any(isinstance(stmt, Loop) and stmt.range is not None for stmt in tile.loop_body.iter())
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(6).astype(np.float32), rng.standard_normal(8).astype(np.float32)
    lifted.nodes["out"].op = LoopOp(body=tile.loop_body)
    got = NumpyBackend().run(NumpyBackend().compile(lifted), input_data={"x": x, "y": y})[0].outputs["out"]
    np.testing.assert_allclose(got, x[np.clip(np.arange(8) - 1, 0, 5)] * y, rtol=1e-6)


@pytest.mark.parametrize(
    "step",
    [
        "acc <- add(acc, p * q) over k",
        "z = load u[k, i]\nacc <- add(acc, p * z) over k\nother <- add(other, q * z) over k",
    ],
    ids=["one-product", "two-products"],
)
def test_factors_that_read_crossed_rows_are_two_operands(step: str) -> None:
    """``exp(x[i, k]) + y[j, k]`` and ``exp(x[j, k]) + y[i, k]`` read the same buffers over the same coordinates, and
    are two values: each coordinate stands in another place."""
    stored = "r = acc - other" if "other" in step else "r = acc"
    text = f"""
for i in 0..5:
  for j in 0..5:
    for k in 0..5:
      a = load x[i, k]
      b = load y[j, k]
      c = load x[j, k]
      d = load y[i, k]
      p = exp(a) + b
      q = exp(c) + d
{indent(step, " " * 6)}
    {stored}
    out[i, j] = r
"""
    kernel = LoopOp(body=parse_body(text))
    rng = np.random.default_rng(0)
    arrays = {buffer: rng.standard_normal((5, 5), np.float32) for buffer in kernel.inputs}
    want, got = (execute_loop_op_cpp(op, arrays, {"out": (5, 5)}) for op in (kernel, LoopOp(body=lift_loop_op(kernel).loop_body)))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_factors_that_sum_over_loops_of_other_lengths_are_two_operands() -> None:
    """``Σ_{a<3} x[i, k, a]`` and ``Σ_{b<5} x[i, k, b]`` differ only in the loop they sum over."""
    text = """
for i in 0..5:
  for k in 0..5:
    for a in 0..3:
      v = load x[i, k, a]
      s <- add(s, v) over a
    for b in 0..5:
      w = load x[i, k, b]
      t <- add(t, w) over b
    acc <- add(acc, s * t) over k
  out[i] = acc
"""
    kernel = LoopOp(body=parse_body(text))
    x = np.random.default_rng(0).standard_normal((5, 5, 5), np.float32)
    got = execute_loop_op_cpp(LoopOp(body=lift_loop_op(kernel).loop_body), {"x": x}, {"out": (5,)})
    np.testing.assert_allclose(got, (x[:, :, :3].sum(-1) * x.sum(-1)).sum(-1), rtol=1e-5, atol=1e-5)


def test_a_cache_store_that_reads_its_row_through_the_slot_lifts() -> None:
    """The M-RoPE kernel of a drafted verify step, small: under each row, the key store's slot is the position plus
    the row, so the store never spells the row, and the rotated query's store after it does. Both stores stay
    under the loop over the rows."""
    text = """
i64 p = load position[0]
for a0 in 0..16:
  i64 b = load b_axes[a0]
  for a1 in 0..4:
    i64 m = load mrope[a1, b]
    f32 c = load cosine[m, a0]
    let i64 r = a1
    s = p + r
    for a2 in 0..2:
      f32 x = load k[a1, a0 + 16 * a2]
      y = x * c
      if ((int)s < 0 ? (int)s + 64 : (int)s) < 64:
        keys[(int)s < 0 ? (int)s + 64 : (int)s, a2, a0] = y
    for a3 in 0..4:
      f32 u = load q[a1, a0 + 16 * a3]
      w = u * c
      rotated[a1, a0 + 16 * a3] = w
  for a4 in 0..4:
    let i64 r2 = a4
    s2 = p + r2
    for a5 in 0..2:
      f32 z = load v[a4, a0 + 16 * a5]
      if s2 < 64:
        values[s2, a5, a0] = z
"""
    kernel = LoopOp(body=parse_body(text))
    tile = lift_loop_op(kernel)
    sweeps = {spec.write.output: [axis.extent for axis in spec.sweep] for spec in tile.output_specs}
    assert sweeps == {"keys": [Dim(4), Dim(2)], "rotated": [Dim(4), Dim(4)], "values": [Dim(4), Dim(2)]}
    # The kernel's own body defines every value where its stores read it: the last two rows' slots fall past the cache.
    rng = np.random.default_rng(0)
    arrays = {
        "position": np.array([62], np.int64),
        "b_axes": rng.integers(0, 3, 16).astype(np.int64),
        "mrope": rng.integers(0, 8, (4, 3)).astype(np.int64),
        **{
            name: rng.standard_normal(shape, np.float32)
            for name, shape in (("cosine", (8, 16)), ("k", (4, 32)), ("q", (4, 64)), ("v", (4, 32)))
        },
    }
    shapes = {"keys": (64, 2, 16), "rotated": (4, 64), "values": (64, 2, 16)}
    want, got = (
        dict(zip(op.outputs, execute_loop_op_cpp(op, arrays, {name: shapes[name] for name in op.outputs}), strict=True))
        for op in (kernel, LoopOp(body=tile.loop_body))
    )
    for name in shapes:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("order", (("s", "m", "n"), ("s", "n", "m"), ("n", "s", "m")))
def test_the_sides_of_a_product_follow_the_output_and_not_the_loops(order: tuple[str, ...]) -> None:
    """The order of parallel loops says nothing of a kernel, so one product has one grid and one row side in every
    order: the rows and the columns of the output. The weight is decoded, so the lift has to pick the side itself."""
    loops = "".join(f"{'    ' * at}for {name} in 0..{ {'s': 8, 'm': 64, 'n': 1024}[name] }:\n" for at, name in enumerate(order))
    cell = """for k in 0..512:
    a = load A[m, k]
    code = load W[n, k]
    scale = load S[n / 128]
    w = code * scale
    p = a * w
    acc <- add(acc, p) over k
O[s, m, n] = acc
"""
    tile = _tile(parse_body(loops + indent(cell, " " * 12)))
    assert [axis.name for axis in tile.place.free] == ["s", "m", "n"]
    (product,) = (site.node for site in sites(tile.op) if site.node.as_contraction() is not None)
    assert [{load.input for load in loaded_buffers(side)} for side in product.operands[:2]] == [{"A"}, {"W", "S"}]


@pytest.mark.parametrize("stored", ("t, 256 * h + d", "t, h, d", "h, t, d"))
def test_a_grid_ends_with_one_axis_of_each_side_of_its_product(stored: str) -> None:
    """The heads and the columns of a projection are both the weight's, and a tile takes one axis of each side. So the
    heads stand outside the tokens and the columns, stored flat beside the columns or as a coordinate of their own."""
    body = f"""
        for t in 0..64:
            for h in 0..24:
                for d in 0..256:
                    for k in 0..512:
                        a = load A[t, k]
                        w = load W[h, d, k]
                        p = a * w
                        acc <- add(acc, p) over k
                    O[{stored}] = acc
        """
    assert [axis.name for axis in _tile(parse_body(body)).place.free] == ["h", "t", "d"]
