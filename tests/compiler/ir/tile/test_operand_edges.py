"""Operand edges — every edge is a TERM, and a term declares what a reader used to walk for.

A ``Fold``'s operands are ``Fold``s, without exception: a gmem read is a :meth:`Fold.slab`, a
wrapped ``Load`` evaluated over the coordinates its index reads (:attr:`Fold.free_axes`). That one invariant is what
lets every per-edge question be an attribute rather than a helper branching on what the edge
happens to be — its coordinates (:attr:`Fold.free_axes`), the names it binds
(:attr:`Fold.exposes`), whether it is a leaf (:meth:`Fold.as_slab`), and whether the term above it
is bilinear (:meth:`Fold.as_contraction`).

These pin the readings and the ONE lowering spelling built on them: operands lower before the body,
an operand that does not index the fold's axis lowers once ahead of the loop, and a combine folds
the step into an ``Accum`` per carried component.
"""

from __future__ import annotations

import pytest

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F16, F32, I32
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.pure import Fold
from emmy.compiler.ir.stmt import Accum, Assign, Load, Loop, parse_body
from emmy.compiler.ir.tile.ops import cone_stat_dtypes, edge_dtypes
from tests.compiler.helpers import same_computation
from tests.compiler.terms import contraction, projection, reduction, slab

M_AXIS, N_AXIS, K_AXIS = Axis("m", Dim(256)), Axis("n", Dim(256)), Axis("k", Dim(256))
SCOPE = (M_AXIS, N_AXIS, K_AXIS)


@pytest.mark.parametrize("dtype", [F16, F32, I32, None])
def test_typed_literal_bindings_keep_their_edge_and_cone_statistic_dtypes(dtype):
    typed = "" if dtype is None else f"{dtype.name} "
    body = parse_body(
        f"""
        let {typed}constant = 2.0
        let {typed}other = 3.0
        product = multiply(constant, other)
        """
    )
    edge = projection((), body, ("product",))
    assert edge_dtypes(edge, {}) == (dtype,)
    assert cone_stat_dtypes(body, ("constant", "product"), {}) == ({} if dtype is None else {"constant": dtype, "product": dtype})


def _matmul() -> Fold:
    return contraction(K_AXIS, slab("l", "x", "m", "k"), (slab("r", "w", "k", "n"), "acc"))


# --- a slab declares what a walk used to discover ------------------------------------------------ #


def test_a_slab_declares_the_coordinates_it_indexes() -> None:
    """The leaf binds its own coordinates, so nothing above it has to scan an index expression."""
    leaf = slab("l", "x", "m", "k")
    assert leaf.free_axes == {"m", "k"}
    assert leaf.exposes == ("l",)
    assert leaf.as_slab() is not None


def test_a_slab_lowers_to_exactly_its_load() -> None:
    """Wrapping is a declaration, not a layer: the emitted statements are unchanged."""
    body = parse_body("l = load x[m, k]")
    assert Fold.slab(body[0]).lower(axes=SCOPE) == body


def test_a_slab_does_not_reduce() -> None:
    """``axes`` is an index space; ``combine`` is what makes an axis a REDUCTION."""
    leaf = slab("l", "x", "m", "k")
    assert leaf.free_axes and leaf.axis is None


def test_a_computed_cone_is_not_a_slab() -> None:
    cone = projection((slab("e", "x", "m", "k"), slab("s", "w", "k")), parse_body("xhat = multiply(e, s)"), ("xhat",))
    assert cone.as_slab() is None
    assert cone.exposes == ("xhat",)
    assert cone.free_axes == {"m", "k"}  # the union of its operands' declarations


# --- the bilinear reading is geometry ------------------------------------------------------------ #


def test_as_contraction_reads_the_shared_and_free_axes() -> None:
    """``a[m,k] × b[k,n]``: the shared axis is the reduction, the difference is the output."""
    view = _matmul().as_contraction()
    assert view is not None
    assert view.axis == "k" and {view.left, view.right} == {"m", "n"}


def test_a_scale_is_not_a_contraction() -> None:
    """An operand that brings no ``k`` makes the fold a scale, not a bilinear cell."""
    a = slab("l", "x", "m", "k")
    scale = slab("s", "s", "m")
    node = reduction(K_AXIS, (a, scale), parse_body("acc__v = multiply(l, s)"), ("acc",))
    assert node.as_contraction() is None
    assert node.axis is not None


def test_a_pointwise_term_has_no_view() -> None:
    """No axis to share, so nothing to read."""
    assert projection((slab("l", "x", "m"),), parse_body("y = relu(l)"), ("y",)).as_contraction() is None


# --- lowering ------------------------------------------------------------------------------------ #


def test_a_matmul_lowers_to_one_loop_with_both_operands_riding_the_step() -> None:
    """Both operands index ``k``, so both are re-read per step and nothing hoists."""
    (loop,) = _matmul().lower(axes=SCOPE)
    assert isinstance(loop, Loop) and loop.axis == K_AXIS
    assert [stmt.input for stmt in loop.body if isinstance(stmt, Load)] == ["x", "w"]
    assert [stmt.name for stmt in loop.body if isinstance(stmt, Accum)] == ["acc"]


def test_an_operand_that_does_not_index_the_axis_lowers_once_ahead_of_the_loop() -> None:
    """The hoist is a DECLARATION compared against an axis — no body walked for free names."""
    a = slab("l", "x", "m", "k")
    scale = slab("s", "s", "m")
    stmts = reduction(K_AXIS, (a, scale), parse_body("acc__v = multiply(l, s)"), ("acc",)).lower(axes=SCOPE)
    hoisted, loop = stmts
    assert isinstance(hoisted, Load) and hoisted.input == "s"
    assert [stmt.input for stmt in loop.body if isinstance(stmt, Load)] == ["x"]


def test_the_combine_folds_one_accum_per_carried_component() -> None:
    """The fused gate⊗up shape: one loop, the shared A read once, an ``Accum`` per channel."""
    shared = projection((slab("e", "x", "m", "k"), slab("sc", "w", "k")), parse_body("xhat = multiply(e, sc)"), ("xhat",))
    node = reduction(
        K_AXIS,
        (shared, slab("bg", "Wg", "k", "n"), slab("bu", "Wu", "k", "n")),
        parse_body(
            """
            acc_g__v = multiply(xhat, bg)
            acc_u__v = multiply(xhat, bu)
            """
        ),
        ("acc_g", "acc_u"),
    )
    (loop,) = node.lower(axes=SCOPE)
    body = list(loop.body)
    assert sum(1 for stmt in body if isinstance(stmt, Assign) and stmt.name == "xhat") == 1
    assert sorted(stmt.name for stmt in body if isinstance(stmt, Accum)) == ["acc_g", "acc_u"]
    assert all(stmt.op.name == "add" for stmt in body if isinstance(stmt, Accum))


def test_a_zero_axis_term_lowers_to_its_operands_then_its_body() -> None:
    """No axis, no monoid: the step IS the answer."""
    stmts = projection((slab("l", "x", "m"),), parse_body("y = relu(l)"), ("y",)).lower(axes=SCOPE)
    assert [type(stmt).__name__ for stmt in stmts] == ["Load", "Assign"]


def test_every_buffer_the_term_touches_reaches_the_lowered_body() -> None:
    """A buffer dropped here is a kernel missing an argument."""

    def buffers(stmts):
        for stmt in stmts:
            if isinstance(stmt, Load):
                yield stmt.input
            for body in stmt.nested():
                yield from buffers(body)

    shared = projection((slab("e", "x", "m", "k"), slab("sc", "w", "k")), parse_body("xhat = multiply(e, sc)"), ("xhat",))
    node = reduction(K_AXIS, (shared, slab("bg", "Wg", "k", "n")), parse_body("acc_g__v = multiply(xhat, bg)"), ("acc_g",))
    assert set(buffers(node.lower(axes=SCOPE))) == {"x", "w", "Wg"}


def test_a_sweep_drops_pure_members_not_read_by_its_stores() -> None:
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.tile.ir import loaded_buffers
    from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op

    body = parse_body(
        """
        for n in 0..256:
            first = load x[n]
            a[n] = first
        for m in 0..128:
            unused = load dead[m]
            for k in 0..256:
                value = load y[m, k]
                sum <- add(sum, value) over k
            b[m] = sum
        """
    )
    tile = lift_loop_op(LoopOp(body=body))
    assert {load.input for load in loaded_buffers(tile.op)} == {"x", "y"}
    assert sorted((spec.write.output, len(spec.sweep)) for spec in tile.output_specs) == [("a", 1), ("b", 1)]
    assert tile.output_specs[0].sweep != tile.output_specs[1].sweep


def test_a_sweep_with_a_projection_beside_a_nested_sweep_lifts() -> None:
    """DeepSeek-V4 post4096's gate stream in miniature: an output sweep with its own per-cell
    projection and store, beside a nested output sweep whose store is per inner cell. The
    projection term is formed from the PURE cell members alone; the nested sweep stays a
    statement of the retained cell, and the boundary records its store under the axis path."""
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import Write
    from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op

    body = parse_body(
        """
        for m in 0..256:
            for k in 0..256:
                y0 = load y[m, k]
                head <- add(head, y0) over k
            h = exp(head)
            o[m] = h
            for s in 0..4:
                for k in 0..256:
                    g0 = load g[m, s, k]
                    tot <- add(tot, g0) over k
                v = exp(tot)
                view[m, s] = v
                for n in 0..256:
                    for k in 0..256:
                        x0 = load x[m, s, n, k]
                        acc <- add(acc, x0) over k
                    mul[m, s, n] = acc
        """
    )

    tile = lift_loop_op(LoopOp(body=body))

    paths = {spec.write.output: tuple(axis.extent.as_static() for axis in spec.sweep) for spec in tile.output_specs}
    assert paths == {"o": (), "view": (4,), "mul": (4, 256)}
    body = tile.op.lower(frozenset(axis.name for axis in tile.place.free), tile.output_specs, tile.axes)
    outer_loops = [stmt for stmt in body if isinstance(stmt, Loop) and stmt.axis.extent.as_static() == 4]
    assert len(outer_loops) == 1, "the shared outer sweep loop is opened exactly once"
    inner_loops = [stmt for stmt in outer_loops[0].body if isinstance(stmt, Loop) and not stmt.is_reduce]
    assert any(isinstance(member, Write) and member.output == "mul" for loop in inner_loops for member in loop.body), (
        "the nested store lands inside its own loop under the shared outer sweep"
    )


def test_a_reduce_under_an_output_sweep_lifts_to_an_operand_and_lowers_back_under_it() -> None:
    """Attention's ``Σ_k P·V`` per output column: the fold joins the projection's operands with its
    slabs declaring the sweep axis, the sweep keeps its store, and reconstitution wraps the fold's
    loop back inside the output loop. A sibling reduce ahead of the sweep keeps the sweep a sweep
    rather than a peeled free axis."""
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op

    body = parse_body(
        """
        for m in 0..256:
            for k in 0..256:
                y0 = load y[m, k]
                tot <- add(tot, y0) over k
            for n in 0..256:
                for k in 0..256:
                    x0 = load x[m, n, k]
                    d = subtract(x0, tot)
                    w = exp(d)
                    acc <- add(acc, w) over k
                out[m, n] = acc
        """
    )
    tile = lift_loop_op(LoopOp(body=body))

    # Canonical renumbering renames the axes; the sweep coordinate is one the fold's slab declares.
    # The sibling total is what the swept fold reads, so it arrives as that fold's operand — the
    # same object — and the root wrapper, exposing exactly the swept fold, dissolves into it; the
    # total lowers once, ahead.
    swept = tile.op
    (spec,) = tile.output_specs
    (sweep_axis,) = spec.sweep
    assert sweep_axis.name in swept.free_axes
    assert any(edge.axis is not None and sweep_axis.name not in edge.free_axes for edge in swept.operands)
    outer, loop = tile.op.lower(frozenset(axis.name for axis in tile.place.free), tile.output_specs, tile.axes)
    assert isinstance(outer, Loop) and isinstance(loop, Loop) and loop.axis.name == sweep_axis.name
    assert [type(stmt).__name__ for stmt in loop.body] == ["Loop", "Write"]


def test_a_store_over_a_coordinate_opened_ahead_of_its_term_is_placed() -> None:
    """The second output's value reads the column alone and is stored at every row, and the first output's term has
    opened the row by then. The store's own loop over the rows stands inside the loop of the term it stores, whichever
    of the two opens first, so the kernel's stored body holds both stores and computes what the kernel does."""
    import numpy as np

    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op

    body = """
        for i in 0..4:
            for k in 0..8:
                x = load a[i, k]
                s <- add(s, x) over k
            o[i] = s
            for j in 0..8:
                y = load b[j]
                w = multiply(y, y)
                q[i, j] = w
        """
    kernel = LoopOp(body=parse_body(body))
    a, b = np.arange(32, dtype=np.float32).reshape(4, 8), np.arange(8, dtype=np.float32)

    stored = LoopOp(body=lift_loop_op(kernel).stored_body)

    assert same_computation(stored.body, parse_body(body))
    given, want = {"a": a, "b": b}, {"o": a.sum(1), "q": np.tile(b * b, (4, 1))}
    computed = stored.forward(*(given[name] for name in stored.inputs))
    for write, got in zip(stored.writes, computed, strict=True):
        np.testing.assert_array_equal(np.asarray(got).reshape(want[write.output].shape), want[write.output])
