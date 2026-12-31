"""The twisted rewrite: every two-pass reduce pair a recipe recognizes fuses into its carrier.

The lift leaves the dependency in the tree — the denominator reads the row maximum as an operand
— so ``Fold.twist`` matches by position and canonical form, never by a term's names; the same
softmax recipe fuses online softmax and flash attention. The negative case matters as much as the
positives: a rewrite that fires on a plain row-max plus an unrelated sum is a miscompile, not a
slow kernel, and no numerics assert downstream would attribute the wrong answer to this pass.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from textwrap import indent

import numpy as np
import pytest
import torch

from emmy import config
from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.dtype import F16
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.kernel.ir import MmaSyncPtx, RegStore
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.pure import Fold, Lambda
from emmy.compiler.ir.pure.twist import SOFTMAX, WELFORD
from emmy.compiler.ir.stmt import Assign, Let, Loop, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._twist import _candidates, _hoist_invariant, _reads_reduce, _replace, _terms, rewrite_twisted
from tests.compiler.helpers import compile_with_kernels, host_kernel, statements
from tests.compiler.ir.stmt import listing
from tests.compiler.terms import contraction, projection, reduction, slab


def _carrier(weight_of: str) -> Fold:
    """FlashAttention's carrier with the weight still IN the lift — the shape the fusion holds
    before ``_factor_weights`` reifies ``e`` into an operand of its own. ``weight_of`` names the
    value the weight is derived from, so the negative case differs by one argument."""
    score = projection((slab("s", "S", "i", "j"),), parse_body("r = negative(s)"))
    value = slab("v", "V", "j", "n")
    return Fold(
        operands=(score, value),
        lift=Lambda(
            params=("j", "r", "v"),
            body=parse_body(
                f"""
                e = exp({weight_of})
                ev = multiply(e, v)
                """
            ),
            results=("r", "e", "ev"),
        ),
        init=(-1e30, 0.0, 0.0),
        base=Lambda.componentwise((ElementwiseImpl("maximum"), ElementwiseImpl("add"), ElementwiseImpl("add")), ("m", "d", "o")),
    )


def _nodes(stmt):
    """The operation nodes of a definition's value, each ahead of its operands."""
    return [node for node in stmt.value.subterms() if node.operation is not None]


def _operations(body, name: str) -> list:
    """Every operation node named ``name`` in the body's definitions."""
    return [node for stmt in body if isinstance(stmt, Assign) for node in _nodes(stmt) if node.operation.name == name]


def test_a_carrier_reads_bilinear_before_its_weight_is_reified() -> None:
    """A is what ``operands[0]`` SUPPLIES, not what it exposes: the weight the lift derives from the
    score is the left factor, so the channel is a contraction with no operand minted for it."""
    carrier = _carrier("r")
    (channel, streamed) = carrier.bilinear_channels()[0]
    assert channel == 2 and streamed is carrier.operands[1]
    view = carrier.as_contraction()
    assert view is not None and view.axis == "j" and view.channel == 2
    assert set(view.left_axes) == {"i"} and set(view.right_axes) == {"n"}


def test_a_weight_derived_from_the_streamed_value_is_no_contraction() -> None:
    """The left factor must come from A alone. Derived from B it is a square in disguise, and
    offering an mma for it would be a wrong answer, not a slow kernel."""
    assert _carrier("v").bilinear_channels() == ()
    assert _carrier("v").as_contraction() is None


@pytest.mark.parametrize(("coordinate", "contracts"), [("i", True), ("j", True), ("n", False)])
def test_a_weight_may_read_only_its_own_operand_coordinates(coordinate, contracts) -> None:
    carrier = _carrier("r")
    body = parse_body(
        f"""
        let offset = {coordinate}
        shifted = add(r, offset)
        e = exp(shifted)
        ev = multiply(e, v)
        """
    )
    carrier = carrier.replace(lift=Lambda.closing(carrier.lift.params, body, carrier.lift.results))
    assert (carrier.as_contraction() is not None) == contracts


def _folds(root: Fold):
    """Every term of the tree, each object once."""
    seen: set[int] = set()
    pending = [root]
    while pending:
        term = pending.pop()
        if id(term) in seen:
            continue
        seen.add(id(term))
        yield term
        pending.extend(term.operands)


def _twisted_folds(root: Fold) -> list[Fold]:
    return [fold for fold in _folds(root) if fold.axis is not None and fold.as_reduction().twisted]


def _tile(code: str) -> TileOp:
    graph, _, _ = graph_from_code(code)
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    graph = Pipeline.build(["tile/lift"], select=["lift", "twisted"]).run(graph)
    # By the TREE, not the node id: the carrier is what these tests are about, and a softmax fused
    # into a matmul names its node after neither.
    return next(node.op for node in graph.nodes.values() if isinstance(node.op, TileOp) and _twisted_folds(node.op.op))


def _twisted(code: str) -> Fold:
    (fold,) = _twisted_folds(_tile(code).op)
    return fold


def test_softmax_rewrites_to_twisted_pair() -> None:
    """The row maximum and the exp-weighted sum fuse into one ``(m, l)`` carrier in STABLE
    coordinates: the lift contributes ``(score, 1)`` off the score slab — the singleton the
    carrier's own ⊕ folds — and ψ⁻¹ brings back ``(score, exp score)`` for a matcher to read."""
    fold = _twisted("torch.softmax(torch.randn(4, 8, dtype=torch.float16), dim=-1)")

    assert fold.twist.recipe == SOFTMAX and fold.combine == SOFTMAX.program(fold.as_reduction().states)
    assert len(fold.init) == 2 and fold.init[1] == 0.0
    assert [edge.as_slab() is not None for edge in fold.operands] == [True], "the score slab is its one operand"
    assert [stmt.value.value for stmt in fold.lift.body if isinstance(stmt, Let)] == [1.0], "the stable singleton is (score, 1)"
    assert not _operations(fold.lift.body, "exp"), "no exp in the term"
    restored = [node.operation.name for stmt in fold.based().body if isinstance(stmt, Assign) for node in _nodes(stmt)]
    assert restored == ["exp", "multiply"], "psi_inv restores it"
    assert any(isinstance(stmt, Let) and stmt.value.value == 1.0 for stmt in fold.injected.body), "psi injects 1"


def test_sdpa_rewrites_to_twisted_expectation() -> None:
    """Attention's value channel joins the same carrier, stored in STABLE coordinates: the score
    contraction leads, the value slab is the streamed operand, and the expectation channel injects
    that value unchanged. The bilinear reading comes back through ψ⁻¹ (:meth:`Fold.based`), so no
    cone is minted to hold ``exp(s)``. The epilogue divides by the denominator once."""
    tile = _tile(
        "F.scaled_dot_product_attention("
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16))"
    )
    (fold,) = _twisted_folds(tile.op)

    assert len(fold.init) == 3
    assert fold.operands[0].as_contraction() is not None, "the one score node leads — A is what it supplies"
    (_, streamed) = fold.bilinear_channels()[0]
    assert streamed.as_slab() is not None and streamed.free_axes, "the value slab is B"
    assert fold.as_contraction() is not None
    assert not _operations(fold.lift.body, "exp"), "the weight is not in the term"
    assert tile.op.axis is None and _operations(tile.op.lift.body, "divide"), "the epilogue divides by l once"


def test_causal_sdpa_uses_the_same_twisted_rewrite() -> None:
    fold = _twisted(
        "F.scaled_dot_product_attention("
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), is_causal=True)"
    )

    assert len(fold.init) == 3
    assert fold.as_contraction() is not None
    assert fold.chunked(), "predicate coordinates must preserve the tensor-core attention channel"


def test_a_cat_in_the_query_cone_still_twists() -> None:
    """``rotate_half`` is a ``torch.cat``, so every rotary attention hands the score a query whose
    cone carries a coord-predicated ``Select`` — a multi-source ``IndexMapOp`` lowers to one, and
    its predicate reads the enclosing contraction's axis as a free coordinate.

    That capture is what the match has to see past: ``canonical`` abstracts a term's bound axis in
    its own lift and leaves it FREE where an operand captures it, so two alpha-equal score cones
    numbered ``a2`` and ``a3`` at lift time used to compare unequal and the recipe declined. The
    two-pass form it left standing is three score contractions and two nested reduces where one
    twisted fold carries all of it, which is what put a V100's full-attention layer past the launch
    watchdog.
    """
    fold = _twisted(
        "F.scaled_dot_product_attention("
        "torch.cat((torch.randn(1, 1, 4, 2, dtype=torch.float16)[..., 1:], "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16)[..., :1]), dim=-1), "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), "
        "torch.randn(1, 1, 4, 2, dtype=torch.float16), is_causal=True)"
    )

    assert len(fold.init) == 3
    assert fold.chunked(), "the rotary predicate must preserve the tensor-core attention channel"


@pytest.mark.parametrize("different", [None, "buffer", "coordinate"])
def test_twist_compares_operand_values_independently_of_coordinate_parameter_order(different) -> None:
    def score(suffix: str) -> Fold:
        weights = slab(f"w{suffix}", "other" if suffix and different == "buffer" else "w", "d", "k")
        # The same load can close its captured coordinates in either order. Neither order is
        # an index permutation; changing the actual coordinates must still reject the recipe.
        if suffix:
            weights = weights.replace(lift=weights.lift.replace(params=tuple(reversed(weights.lift.params))))
        values = slab(f"x{suffix}", "x", "k" if suffix and different == "coordinate" else "row", "d")
        return contraction("d", values, (weights, f"score{suffix}"))

    first, second = score(""), score("2")
    maximum = Fold(
        operands=(first,),
        lift=Lambda(("k", "score"), parse_body(""), ("score",)),
        init=(float("-inf"),),
        base=Lambda.componentwise(("maximum",), ("maximum",)),
    )
    denominator = reduction(
        "k",
        (maximum, second),
        parse_body(
            """
            shift = score2 - maximum
            total__v = exp(shift)
            """
        ),
        ("total",),
    )
    axes = {axis.name: axis for axis in (Axis("row", 4), Axis("d", 3), Axis("k", 5))}

    assert (denominator.fuse(SOFTMAX, axes) is not None) == (different is None)


def test_a_score_on_its_own_slab_still_injects_the_streamed_value() -> None:
    """``psi`` at the singleton takes the expectation channel to the streamed VALUE, whichever edge
    supplies the score.

    Attention hoists the score and the weight onto one cone, so the weight is the score's own edge
    and reading the edge alone was enough to tell it from the value. A softmax whose scores arrive
    as a tensor of their own puts the weight on an edge that is neither — and binding by edge then
    made the carrier fold ``exp(s)`` where it meant to fold ``v``, which is a wrong answer, not a
    slow kernel."""
    fold = _twisted(
        "torch.matmul(torch.softmax(torch.randn(2, 8, 8, dtype=torch.float16), dim=-1), torch.randn(2, 8, 4, dtype=torch.float16))"
    )

    (channel, streamed) = fold.bilinear_channels()[0]
    injected = fold.injected
    assert injected.results[channel] == streamed.exposes[0], (
        f"channel {channel} injects {injected.results[channel]!r}; psi takes it to the streamed value "
        f"{streamed.exposes[0]!r}, and the weight is what it divides out"
    )


def test_sdpa_score_contraction_reaches_the_mma_tier(monkeypatch) -> None:
    """The fused carrier keeps the score contraction as an operand site, which the tensor-core
    tier tiles — and the carrier itself is a site the chunk tier folds, so the value channel
    reaches the tensor cores in the same kernel.

    The fused placement, unsplit reduction and carrier tier are pinned on this kernel alone: whether
    the tensor cores are OFFERED is the compiler's contract; the unmeasured greedy schedule is the
    prior's choice, and it moves with the program and with the live card's SM count."""
    monkeypatch.setenv(config.knob_var("PLACE"), "fuse")
    monkeypatch.setenv(config.knob_var("REDUCE@node_scaled_dot_product_attention"), "")  # no cross-CTA split
    monkeypatch.setenv(config.knob_var("TILE@map.1/twist"), "mma_m16n8k16_f16_f32/f1x2")
    graph, _, _ = graph_from_code(
        "F.scaled_dot_product_attention("
        "torch.randn(1, 1, 32, 16, dtype=torch.float16), "
        "torch.randn(1, 1, 32, 16, dtype=torch.float16), "
        "torch.randn(1, 1, 32, 16, dtype=torch.float16))"
    )
    _, kernels = compile_with_kernels(graph, ctx=Context.from_target((8, 0)))
    assert len(kernels) == 1, "the pinned carrier is one kernel"
    (kernel,) = kernels.values()
    assert {tuple(mma.shape) for mma in statements(kernel, MmaSyncPtx)} == {(16, 8, 16)}, (
        "the score contraction reaches the tensor-core tier"
    )
    # The kernel writes the f16 output and converts at the boundary: the fragment store of the f32 accumulator.
    ((output, tensor),) = kernel.outputs.items()
    assert tensor.dtype == F16 and statements(kernel, RegStore)
    assert all(store.dst_buffer == output for store in statements(kernel, RegStore))


# ===================================================================
# The rewrite must STAY PUT — negatives and the algebra it relies on
# ===================================================================


def _reduce_loop(body: str, axis: str = "a1", extent: int = 128) -> str:
    """The text of a serial reduce loop over ``axis`` around the statements ``body`` spells."""
    return f"for {axis} in 0..{extent}:\n" + indent(listing(body), "    ")


def _row_max() -> str:
    return _reduce_loop(
        """
        in0 = load x[a0, a1]
        acc0 <- maximum(acc0, in0)
        """
    )


def _sum_exp_shifted() -> str:
    return _reduce_loop(
        """
        in1 = load x[a0, a1]
        v0 = subtract(in1, acc0)
        v1 = exp(v0)
        acc1 <- add(acc1, v1)
        """
    )


def _sum_x(extent: int = 128) -> str:
    return _reduce_loop(
        """
        in0 = load x[a0, a1]
        acc0 <- add(acc0, in0)
        """,
        extent=extent,
    )


def _mean_of_sum() -> str:
    return listing("mean = multiply(acc0, 0.0078125)")  # the literal ``1/128``, as a traced f32 mean spells it


def _sum_sq_dev(extent: int = 128) -> str:
    return _reduce_loop(
        """
        in1 = load x[a0, a1]
        v0 = subtract(in1, mean)
        v1 = multiply(v0, v0)
        acc1 <- add(acc1, v1)
        """,
        extent=extent,
    )


def _variance(extent: int, mean: str) -> LoopOp:
    """The two-pass variance of a row of ``extent`` elements, its mean spelled by the statements ``mean``."""
    return _row(_sum_x(extent), listing(mean), _sum_sq_dev(extent))


def test_welford_variance_pair_fuses_into_one_carrier() -> None:
    """The two-pass variance — a sum, its mean, then the sum of squared deviations from it — fuses
    by the Welford recipe into ONE fold carrying ``(sum, count, mean, M2)``: the pivot sits behind
    the mean's projection, the mean is the sum over the literal extent, and the count and running
    mean are states the two-pass form never had."""
    root, axes = _rewrite(_sum_x(), _mean_of_sum(), _sum_sq_dev())
    (fold,) = _twisted_folds(root)
    view = fold.as_reduction()
    assert view.states == ("acc0", "acc1__n", "acc1__mean", "acc1")
    assert fold.combine.alpha_eq(WELFORD.program(view.states))
    assert fold.init == (0.0, 0.0, 0.0, 0.0)
    score, one, mean, square = fold.lift.results
    consts = {stmt.name: stmt.value.value for stmt in fold.lift.body if isinstance(stmt, Let)}
    products = {stmt.name: stmt.args for stmt in fold.lift.body if isinstance(stmt, Assign) and stmt.op.name == "multiply"}
    assert mean == score and consts[one] == 1.0, "the stable singleton is (x, 1, x, 0)"
    assert consts[square] == 0.0, "one element deviates from its own mean by nothing"
    assert products == {}, "no product in the term at all, so no channel reads bilinear"
    injected = {stmt.name: stmt.value.value for stmt in fold.injected.body if isinstance(stmt, Let)}
    assert injected[fold.injected.results[3]] == 0.0, "psi takes it to 0 — a lone element deviates from its own mean by nothing"
    lowered = fold.lower(axes=axes)
    (loop,) = [stmt for stmt in lowered if isinstance(stmt, Loop)]
    defined = {loop.axis.name, "a0", *view.states, *(name for stmt in lowered for name in stmt.defines())}
    for stmt in loop.body:
        assert set(stmt.deps()) <= defined, f"{stmt} reads a name not yet defined"
        defined |= set(stmt.defines())


@pytest.mark.parametrize(
    ("extent", "mean"),
    [(128, "mean = divide(acc0, 128.0)"), (100, "mean = divide(acc0, 100.0)"), (1152, "mean = divide(acc0, 1152.0)")],
    ids=["exact_reciprocal", "100", "1152"],
)
def test_welford_fuses_a_division_by_the_extent(extent: int, mean: str) -> None:
    """A traced mean divides the sum by the literal extent. Normalization spells that as the product by the reciprocal
    only where the reciprocal is exact, a power of two; any other extent stays a division, and both fuse."""
    tile = lift_loop_op(_variance(extent, mean))
    (fold,) = _twisted_folds(rewrite_twisted(tile.op, tile.axes))
    assert fold.twist.recipe == WELFORD


@pytest.mark.parametrize(
    ("extent", "mean"),
    [
        (128, "w = load w[a0]\nmean = multiply(acc0, w)"),
        (128, "w = load w[]\nmean = multiply(acc0, w)"),
        (128, "mean = multiply(acc0, 0.5)"),
        (128, "mean = multiply(acc0, 0.015625)"),
        (100, "w = load w[a0]\nmean = divide(acc0, w)"),
        (100, "w = load w[]\nmean = divide(acc0, w)"),
        (100, "mean = divide(acc0, 50.0)"),
        (100, "mean = divide(acc0, 128.0)"),
        (100, "mean = multiply(acc0, 0.01)"),
    ],
    ids=[
        "row_load_factor",
        "scalar_load_factor",
        "half",
        "half_the_extent_factor",
        "row_load_divisor",
        "scalar_load_divisor",
        "half_the_extent_divisor",
        "another_extent",
        "inexact_reciprocal",
    ],
)
def test_welford_declines_a_mean_not_known_to_be_the_sum_over_the_extent(extent: int, mean: str) -> None:
    """``Σ_k (x_k − g/d)²`` is the variance only where ``d`` is the number of elements: the carrier deviates from the
    mean it counts itself and reads no ``d``, so any other divisor or factor is a wrong value. A load's value is not
    known at the term, whatever the buffer is called. A product by a rounded reciprocal is no division by the extent."""
    tile = lift_loop_op(_variance(extent, mean))
    assert not _twisted_folds(rewrite_twisted(tile.op, tile.axes))


@pytest.mark.parametrize(
    ("stores", "folds"),
    [("both = multiply(acc1, acc2)\nout[a0] = both", 1), ("out[a0] = acc1\nout2[a0] = acc2", 2)],
    ids=["read", "stored"],
)
def test_a_variance_folded_twice_is_one_state_of_its_carrier(stores: str, folds: int) -> None:
    """Two folds of one variance, each over a mean of its own, are one state of the carrier. Two the kernel stores are
    told by name, so the second stays a fold beside the carrier, which takes no state past the recipe's four."""
    own = _sum_sq_dev().replace("mean", "mean1").replace("acc1", "acc2").replace("v0", "w0").replace("v1", "w1").replace("in1", "in2")
    rows = (_sum_x(), _mean_of_sum(), _mean_of_sum().replace("mean", "mean1"), _sum_sq_dev(), own, stores)
    tile = lift_loop_op(LoopOp(body=parse_body("for a0 in 0..4:\n" + indent("\n".join(rows), "    "))))
    root = rewrite_twisted(tile.op, tile.axes, tile.output_specs)
    (carrier,) = _twisted_folds(root)
    assert carrier.twist.recipe == WELFORD and len(carrier.exposes) == 4
    assert len([term for term in _folds(root) if term.axis is not None]) == folds


def test_welford_declines_a_deviation_that_is_not_squared() -> None:
    """A sum followed by ``Σ (x − mean)`` is not the variance's second pass: no channel of the
    recipe matches, and the pair stays two folds."""
    linear = _reduce_loop(
        """
        in1 = load x[a0, a1]
        v0 = subtract(in1, mean)
        acc1 <- add(acc1, v0)
        """
    )
    root, _ = _rewrite(_sum_x(), _mean_of_sum(), linear)
    assert not _twisted_folds(root)


def _plain_sum() -> str:
    return _reduce_loop(
        """
        in1 = load x[a0, a1]
        acc1 <- add(acc1, in1)
        """
    )


def _row(*parts: str) -> LoopOp:
    """The statements ``parts`` spell, then the store of ``acc1``, under one row ``a0``."""
    cell = "\n".join((*parts, "out[a0] = acc1"))
    return LoopOp(body=parse_body("for a0 in 0..4:\n" + indent(cell, "    ")))


def _rewrite(*parts: str) -> tuple[Fold, tuple]:
    """Lift the statements under one row and rewrite: the second loop's read of ``acc0`` arrives as
    an operand edge, which is what the recipe matches on. Returns the tree and the kernel's axis table."""
    tile = lift_loop_op(_row(*parts))
    return rewrite_twisted(tile.op, tile.axes), tile.axes


@pytest.mark.parametrize(("kind", "should_pair"), [("softmax_pair", True), ("unrelated_pair", False)])
def test_rewrite_pairs_only_the_online_softmax_pair(kind: str, should_pair: bool) -> None:
    """The rewrite collapses the decomposed two-pass softmax (row-max + ``sum exp(x - max)``) into
    ONE twisted fold, and is a NO-OP on an unrelated row-max + plain-sum pair."""
    second = _sum_exp_shifted() if should_pair else _plain_sum()
    root, _ = _rewrite(_row_max(), second)
    twisted = _twisted_folds(root)
    assert bool(twisted) == should_pair
    if should_pair:
        (pair,) = twisted
        assert set(pair.as_reduction().states) == {"acc0", "acc1"}, "the carrier keeps the original acc names"


def test_twisted_folds_lowered_loop_is_well_formed() -> None:
    """The rewritten carrier's lowered loop defines every name before it is read — what
    materialization actually consumes."""
    root, axes = _rewrite(_row_max(), _sum_exp_shifted())
    (pair,) = _twisted_folds(root)
    (loop,) = pair.lower(axes=axes)
    defined = {loop.axis.name, "a0", *pair.as_reduction().states}
    for stmt in loop.body:
        assert set(stmt.deps()) <= defined, f"{stmt} reads {sorted(set(stmt.deps()) - defined)} before definition"
        defined |= set(stmt.defines())


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("width", [1152, 1024])
def test_a_traced_layer_norm_fuses(width: int, dtype: str) -> None:
    """``LayerNorm(1152)`` divides its sums by a constant that holds ``1152.0``: the variance pair is one Welford
    carrier, of a width whose reciprocal is exact and of one whose is not."""
    fused = _tile(f"torch.nn.LayerNorm({width}, dtype=torch.{dtype})(torch.randn(3, {width}, dtype=torch.{dtype}))")
    (carrier,) = _twisted_folds(fused.op)
    assert carrier.twist.recipe == WELFORD


@pytest.mark.parametrize("spelling", ["reciprocal", "divide"])
def test_an_invariant_factor_hoists_out_of_the_fold(spelling: str) -> None:
    """``Σ_k x_k / d`` and ``Σ_k x_k · (1/d)`` both hoist ``d`` — constant along ``k`` — into an
    epilogue over the fold's state, under the state's original name; the fold sums ``x`` alone.
    Loop IR may already have split the divide into a reciprocal ahead of the loop, so the epilogue
    applies the factor by whichever ⊗ reached the term."""
    weight = "inv = reciprocal(d)\np = multiply(in1, inv)" if spelling == "reciprocal" else "p = divide(in1, d)"
    tile = lift_loop_op(_row("d = load den[a0]", _reduce_loop(f"in1 = load x[a0, a1]\n{weight}\nacc1 <- add(acc1, p)")))
    fold = next(term for term in _folds(tile.op) if term.axis is not None)
    (state,) = fold.as_reduction().states
    inner, epilogue = _hoist_invariant(fold)
    assert inner.as_reduction().states == (f"{state}__sum",) and len(inner.lift.results) == 1
    assert epilogue.exposes == (state,) and epilogue.lift.body[-1].value.operation.name in {"multiply", "divide"}


def test_a_refusing_sibling_cluster_says_why(caplog) -> None:
    """A ``maximum`` fold whose same-axis sibling no recipe fuses onto it is the shape this pass
    exists for, refusing — and the demotion is otherwise invisible."""
    graph, _, _ = graph_from_code(
        "(torch.randn(64,128,dtype=torch.float16) - torch.randn(64,128,dtype=torch.float16).amax(-1, keepdim=True)).sum(-1, keepdim=True)"
    )
    with caplog.at_level(logging.DEBUG, logger="emmy.compiler.pipeline.passes.tile._twist"):
        Pipeline.build(LOOP_PASSES + ["tile/lift", "tile/cut", "tile/schedule"]).run(graph, ctx=Context.from_target((12, 0)))
    declines = [r.message for r in caplog.records if "declined" in r.message]
    assert declines, "a refusing max/sum sibling pair must name the predicate that refused"


def test_replacing_shared_components_rebinds_every_reader() -> None:
    """Two old edges may land on the same fused component under different reader names."""
    first, second = slab("first", "x", "j"), slab("second", "x", "j")
    reader = projection((first, second), parse_body("sum = add(first, second)"))
    rewritten = _replace(reader, {id(second): {0: (first, 0)}})
    assert rewritten.operands == (first,)
    assert rewritten.lift.params == ("first",)
    assert str(rewritten.lift.body) == "sum = 2 * first"
    assert rewritten.free_axes == reader.free_axes


# ===================================================================
# Two rows of one buffer are two values
# ===================================================================


def _two_passes(first: str, second: str, *, op: str = "maximum", mean: str = "", term: str = "exp(t - m)") -> str:
    """A reduction of ``first`` over ``k``, and the sum of ``term``, which reads its result ``m`` and ``second``, over
    ``c``. The rows around the two are ``i`` and ``j``."""
    return "\n".join(
        (
            "for i in 0..5:",
            "  for j in 0..5:",
            "    for k in 0..5:",
            indent(listing(first), " " * 6),
            f"      m0 <- {op}(m0, s) over k",
            f"    m = m0{mean}",
            "    for c in 0..5:",
            indent(listing(second), " " * 6),
            f"      v = {term}",
            "      d <- add(d, v) over c",
            "    out[i, j] = d",
        )
    )


def _matmul_score(value: str, row: str, along: str, axis: str) -> str:
    return f"for {axis} in 0..5:\n  q = load y[{row}, {axis}]\n  w = load z[{along}, {axis}]\n  {value} <- add({value}, q * w) over {axis}"


_SQUARED = "f = load x[{}]\n{} = f * f"
_VARIANCE = {"op": "add", "mean": " / 5.0", "term": "(t - m) * (t - m)"}

# (the kernel, whether a recipe fuses it)
_ROWS = {
    "softmax-one-row": (_two_passes("s = load x[i, k]", "t = load x[i, c]"), True),
    "softmax-two-rows": (_two_passes("s = load x[i, k]", "t = load x[j, c]"), False),
    "softmax-a-row-and-a-column": (_two_passes("s = load x[i, k]", "t = load x[c, i]"), False),
    "softmax-computed-scores-one-row": (_two_passes(_SQUARED.format("i, k", "s"), _SQUARED.format("i, c", "t")), True),
    "softmax-computed-scores-two-rows": (_two_passes(_SQUARED.format("i, k", "s"), _SQUARED.format("j, c", "t")), False),
    "softmax-matmul-scores-one-row": (_two_passes(_matmul_score("s", "i", "k", "a"), _matmul_score("t", "i", "c", "b")), True),
    "softmax-matmul-scores-two-rows": (_two_passes(_matmul_score("s", "i", "k", "a"), _matmul_score("t", "j", "c", "b")), False),
    "variance-one-row": (_two_passes("s = load x[i, k]", "t = load x[i, c]", **_VARIANCE), True),
    "variance-two-rows": (_two_passes("s = load x[i, k]", "t = load x[j, c]", **_VARIANCE), False),
}


@pytest.mark.parametrize("name", list(_ROWS))
def test_a_recipe_fuses_two_passes_over_one_row_only(name: str) -> None:
    """The second pass reads what the first one reduced only where both read one row. Over two rows the pair stays two
    folds, and either way the kernel computes what it did."""
    text, fuses = _ROWS[name]
    kernel = LoopOp(body=parse_body(text))
    tile = lift_loop_op(kernel)
    rewritten = replace(tile, op=rewrite_twisted(tile.op, tile.axes))
    rng = np.random.default_rng(0)
    arrays = {buffer: rng.standard_normal((5, 5), np.float32) for buffer in kernel.inputs}
    want, got = (execute_loop_op_cpp(op, arrays, {"out": (5, 5)}) for op in (kernel, LoopOp(body=rewritten.loop_body)))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    assert bool(_twisted_folds(rewritten.op)) == fuses


_MAX, _SUM_Y = "a = load x[i, k]\nm <- maximum(m, a) over k", "b = load y[i, k]\np <- add(p, b) over k"
_EXP = "s = load x[i, c]\nd = s - m\ne = exp(d)\nl <- add(l, e) over c"
_ALONE, _WEIGHTED = "z = load y[i, c]\nq <- add(q, z) over c", "z = load y[i, c]\nw = e * z\nq <- add(q, w) over c"
_AGAIN = "t = load x[i, c]\nn <- maximum(n, t) over c"

# (what the loop of the maximum folds, what the loop of the exponentials folds, the values stored, the carrier's
# states, the states left in plain folds)
_SHARED_LOOPS = {
    "a-sum-beside-the-second-pass": ((_MAX,), (_EXP, _ALONE), "lq", {"m", "l"}, {"q"}),
    "a-sum-beside-the-first-pass": ((_MAX, _SUM_Y), (_EXP,), "lp", {"m", "l"}, {"p"}),
    "a-sum-beside-each": ((_MAX, _SUM_Y), (_EXP, _ALONE), "lpq", {"m", "l"}, {"p", "q"}),
    "both-channels-in-one-loop": ((_MAX,), (_EXP, _WEIGHTED), "lq", {"m", "l", "q"}, set()),
    "both-channels-beside-a-sum": ((_MAX, _SUM_Y), (_EXP, _WEIGHTED), "lpq", {"m", "l", "q"}, {"p"}),
    "the-maximum-again-beside-the-second-pass": ((_MAX,), (_EXP, _AGAIN), "ln", {"m", "l"}, set()),
    "the-maximum-again-beside-the-first-pass": ((_MAX, _AGAIN.replace("c", "k")), (_EXP,), "ln", {"m", "l"}, set()),
    # A store tells its value by name, so a maximum the kernel stores beside the first pass's stays a state of its own.
    "two-maxima-that-are-stored": ((_MAX, _AGAIN.replace("c", "k")), (_EXP,), "lMN", {"m", "l"}, {"n"}),
    "two-maxima-that-are-stored-in-two-loops": ((_MAX,), (_EXP, _AGAIN), "lMN", {"m", "l"}, {"n"}),
}


@pytest.mark.parametrize("name", list(_SHARED_LOOPS))
def test_a_recipe_finds_its_pair_among_the_states_of_shared_loops(name: str) -> None:
    """Folds share a loop wherever that is legal, so either pass may carry a state the recipe has no part for. The pair
    fuses all the same, the other state keeps a fold of its own, a second fold of the first pass's value reads the
    carrier, and the kernel computes what it did."""
    first, second, stored, carried, plain = _SHARED_LOOPS[name]
    loops = [f"  for {axis} in 0..5:\n" + indent("\n".join(folds), " " * 4) for axis, folds in (("k", first), ("c", second))]
    kernel = LoopOp(
        body=parse_body(
            "\n".join(
                (
                    "for i in 0..5:",
                    *loops,
                    *(f"  r{value} = 2.0 * {value}\n  out_{value}[i] = r{value}" for value in stored.lower()),
                    *(f"  own_{value.lower()}[i] = {value.lower()}" for value in stored if value.isupper()),
                )
            )
        )
    )
    tile = lift_loop_op(kernel)
    rewritten = replace(tile, op=rewrite_twisted(tile.op, tile.axes, tile.output_specs))
    (carrier,) = _twisted_folds(rewritten.op)
    left = {state for fold in _folds(rewritten.op) if fold.axis is not None and fold is not carrier for state in fold.exposes}
    assert (set(carrier.exposes), left) == (carried, plain)
    rng = np.random.default_rng(0)
    arrays = {buffer: rng.standard_normal((5, 5), np.float32) for buffer in kernel.inputs}
    shapes = {output: (5,) for output in kernel.outputs}
    want, got = (execute_loop_op_cpp(op, arrays, shapes) for op in (kernel, LoopOp(body=rewritten.loop_body)))
    for output, one, other in zip(kernel.outputs, want, got, strict=True):
        np.testing.assert_allclose(other, one, rtol=1e-5, atol=1e-5, err_msg=output)


def _flat_passes(first: str, second: str, *, variance: bool = False, weight: str = "") -> str:
    """:func:`_two_passes` with one operation in each statement, no copy of the first pass's result and the second
    loop named ``l``: the spelling the lift reads whatever the normal form does to a body. ``weight`` names a value of
    the second pass that each summand is multiplied by."""
    summand = ["      u = t - m", "      v = u * u"] if variance else ["      u = t - m0", "      v = exp(u)"]
    summand = [*summand[:-1], summand[-1].replace("v =", "e ="), f"      v = e * {weight}"] if weight else summand
    head = [
        "for i in 0..5:",
        "  for j in 0..5:",
        "    for k in 0..5:",
        first,
        f"      m0 <- {'add' if variance else 'maximum'}(m0, s) over k",
    ]
    mean = ["    m = m0 / 5.0"] if variance else []
    lines = [*head, *mean, "    for l in 0..5:", second, *summand, "      d <- add(d, v) over l", "    out[i, j] = d"]
    return "\n".join(indent(part, " " * 6) if part in (first, second) else part for part in lines)


def _flat_matmul(value: str, row: str, along: str, axis: str) -> str:
    q, w, o = (f"{part}{value}" for part in "qwo")
    loads = f"  {q} = load y[{row}, {axis}]\n  {w} = load z[{along}, {axis}]"
    return f"for {axis} in 0..5:\n{loads}\n  {o} = {q} * {w}\n  {value} <- add({value}, {o}) over {axis}"


_FLAT_SQUARED = "f{1} = load x[{0}]\n{1} = f{1} * f{1}"

# (the kernel, whether a value of the second pass is the score of the first)
_FLAT_ROWS = {
    "softmax-one-row": (_flat_passes("s = load x[i, k]", "t = load x[i, l]"), True),
    "softmax-two-rows": (_flat_passes("s = load x[i, k]", "t = load x[j, l]"), False),
    # Each summand has a factor over another row: that row is no coordinate of the score.
    "softmax-one-row-with-a-factor-of-another": (_flat_passes("s = load x[i, k]", "g = load y[j, l]\nt = load x[i, l]", weight="g"), True),
    "softmax-a-row-and-a-column": (_flat_passes("s = load x[i, k]", "t = load x[l, i]"), False),
    "softmax-computed-scores-one-row": (_flat_passes(_FLAT_SQUARED.format("i, k", "s"), _FLAT_SQUARED.format("i, l", "t")), True),
    "softmax-computed-scores-two-rows": (_flat_passes(_FLAT_SQUARED.format("i, k", "s"), _FLAT_SQUARED.format("j, l", "t")), False),
    "softmax-matmul-scores-one-row": (_flat_passes(_flat_matmul("s", "i", "k", "a"), _flat_matmul("t", "i", "l", "b")), True),
    "softmax-matmul-scores-two-rows": (_flat_passes(_flat_matmul("s", "i", "k", "a"), _flat_matmul("t", "j", "l", "b")), False),
    "variance-one-row": (_flat_passes("s = load x[i, k]", "t = load x[i, l]", variance=True), True),
    "variance-two-rows": (_flat_passes("s = load x[i, k]", "t = load x[j, l]", variance=True), False),
}


@pytest.mark.parametrize("name", list(_FLAT_ROWS))
def test_the_keys_of_terms_tell_a_score_as_the_fusion_does(name: str) -> None:
    """A fusion asks whether a value of one pass is the score of the other by comparing the two as terms, with every
    name fixed: a yes over one row, and none over two rows, over a row and a column, or of another value of the pass.
    The keys of the two give the same answer, and tell every time. No compile reads a key yet."""
    text, one_row = _FLAT_ROWS[name]
    tile = lift_loop_op(LoopOp(body=parse_body(text)))
    table = {axis.name: axis for axis in tile.axes}
    buffers = dict.fromkeys("xyz", "f32")
    asked = []
    for term in _terms(tile.op):
        if term.axis is None or not any(edge.axis is not None or _reads_reduce(edge) for edge in term.operands):
            continue
        for candidate, _ in _candidates(term):
            for pivot in (edge for edge in candidate.operands if edge.axis is not None):
                asked += candidate.score_asked(pivot, table, buffers)
    assert asked, "the kernel has a pass that reads another's result"
    for value, fused, key, why in asked:
        assert key == fused, f"`{value}`: the fusion says {fused}, the keys {key} ({why})"
    assert any(fused for _, fused, *_ in asked) == one_row


@pytest.mark.parametrize(
    "program",
    [
        "lambda x, y: torch.exp(x[None, :, :] - x.amax(-1)[:, None, None]).sum(-1)",
        "lambda x, y: ((x[None, :, :] - x.mean(-1)[:, None, None]) ** 2).sum(-1)",
        "lambda x, y: ((torch.exp(x)[:, None] + y[None]) * (torch.exp(x)[None] + y[:, None])).sum(-1)",
        "lambda x, y: torch.exp((x @ y.T)[None, :, :] - (x @ y.T).amax(-1)[:, None, None]).sum(-1)",
    ],
    ids=[
        "scores-under-another-rows-maximum",
        "distance-to-another-rows-mean",
        "product-of-crossed-rows",
        "matmul-scores-under-another-rows-maximum",
    ],
)
def test_a_traced_program_over_two_rows_computes_what_torch_does(program: str) -> None:
    graph, _, _ = graph_from_code(f"({program})(torch.randn(6, 32), torch.randn(6, 32))")
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    graph = Pipeline.build(["tile/lift"], select=["lift", "twisted"]).run(graph)
    (node,) = (node for node in graph.nodes.values() if isinstance(node.op, TileOp))
    rng = np.random.default_rng(1)
    given = [rng.standard_normal((6, 32), np.float32) for _ in range(2)]
    kernel = host_kernel(node)
    got = execute_loop_op_cpp(kernel, dict(zip(graph.inputs, given, strict=False)), {name: (6, 6) for name in kernel.outputs})
    want = eval(program, {"torch": torch})(*map(torch.from_numpy, given))  # noqa: S307 - the program above
    np.testing.assert_allclose(got, want.numpy(), rtol=1e-4, atol=1e-4)
