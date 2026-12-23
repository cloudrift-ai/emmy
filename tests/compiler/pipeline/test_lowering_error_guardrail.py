"""Loud-error guardrail for a lowering that leaves a node un-lowered.

A deterministic (greedy) compile of a pipeline that runs to the final
lowering pass promises a graph of ``CudaOp``. A node that reaches the
terminal still holding a ``TileOp`` breaks that promise, and used to do
so quietly: the compile reported success and the graph died downstream
in ``CudaBackend`` / ``plan_from_graph`` with a cryptic ``non-CudaOp``
``TypeError``. Two rewrites strand a node that way, and this file covers
both.

**The filtered option.** The produced ``KernelOp`` fails
``validate(ctx)`` — e.g. the chosen tile shape's materialized smem
exceeds ``ctx.max_dynamic_smem`` — and ``Candidate.try_rewrite`` drops
the only option, recording it in ``Run.rejections``. This is the SDPA
"silent TileOp leak": a scoring change nudges the planner into an
over-budget QK^T / P@V tile.

**The silent decline.** The rule declines the offered row with an
ordinary ``RuleSkipped``, or no rule matches the node at all. Nothing is
recorded, so every mechanism keyed on the rejection sink looked straight
past it.

``GreedyStrategy`` reads the settled terminal itself, so both reach the
same fallbacks — blocklist the row and re-resolve, then re-resolve once
with the prior dropped — and, if nothing lowers the node, the same loud
:class:`LoweringError` naming it.
"""

from __future__ import annotations

import inspect

import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.kernel.ir import KernelOp, Smem
from emmy.compiler.ir.tile.ir import TileOp
from emmy.compiler.pipeline import FINAL_LOWERING_PASS, LoweringError
from emmy.compiler.pipeline.pipeline import Pass, Pattern, Pipeline, Rule, RuleSkipped
from emmy.compiler.pipeline.search.strategy.greedy import _raise_on_unlowered


def _small_smem_ctx() -> Context:
    """A ctx whose dynamic-smem cap (2 KiB) is far below the test
    kernel's 16 KiB slab, so ``KernelOp.validate`` rejects it."""
    return Context(compute_capability=(9, 0), max_dynamic_smem=2048)


_STAMP = {"S_test": 1.0}


def _graph_with_tile() -> Graph:
    """``x -> y`` where ``y`` holds a (placeholder) ``TileOp``. The rule's
    rewrite ignores the body, so an empty one is fine; the stamp stands in
    for the body the featurizer would read."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4,), "f32"), node_id="x")
    g.add_node(op=TileOp(knobs=_STAMP), inputs=["x"], output=Tensor("y", (4,), "f32"), node_id="y")
    g.inputs = ["x"]
    g.outputs = ["y"]
    return g


def _over_budget_kernel() -> KernelOp:
    """A ``KernelOp`` whose 16 KiB smem slab exceeds the 2 KiB test cap."""
    return KernelOp(body=[Smem(name="buf", extents=(4096,))])


def _build_pipeline() -> Pipeline:
    """One pass, one rule matching the ``TileOp`` at ``y`` whose rewrite
    always returns the over-budget kernel (so its only option is filtered
    by ``validate(ctx)``)."""

    def rewrite(root):  # noqa: ARG001 — the over-budget kernel is fixed
        return _over_budget_kernel()

    rule = Rule(
        name="__over_budget_lower__",
        pattern=[Pattern(name="root", op_type=TileOp)],
        rewrite=rewrite,
        param_names=tuple(inspect.signature(rewrite).parameters.keys()),
    )
    pass_ = Pass(name="__test_lower__", rules=[rule], index=0)
    rule.pass_ = pass_
    return Pipeline(passes=[pass_])


# ---------------------------------------------------------------------------
# Unit: _raise_on_unlowered
# ---------------------------------------------------------------------------


def test_raise_on_unlowered_fires_for_stuck_tileop():
    g = _graph_with_tile()
    rejections = [("y", "k:100_materialize_tile", "smem 104960 > max_dynamic_smem 101376")]
    with pytest.raises(LoweringError) as exc:
        _raise_on_unlowered(g, rejections, lowers_to_cuda=False)
    msg = str(exc.value)
    assert "'y'" in msg
    assert "k:100_materialize_tile" in msg
    assert "smem 104960 > max_dynamic_smem 101376" in msg


def test_no_raise_when_no_rejections_in_a_truncated_pipeline():
    # Empty rejection list under a pipeline that stops before the final lowering pass:
    # an un-lowered TileOp is the intended terminal there (``--ir tile``), so stay silent.
    _raise_on_unlowered(_graph_with_tile(), [], lowers_to_cuda=False)


def test_raise_when_no_rejections_but_the_pipeline_lowers_to_cuda():
    # The silent strand: no rule recorded a decline (a materializer's ordinary
    # ``RuleSkipped``, or no rule matched at all) yet the pipeline promised a
    # Graph[CudaOp]. The node, not the rejection sink, is what makes it un-lowered.
    with pytest.raises(LoweringError) as exc:
        _raise_on_unlowered(_graph_with_tile(), [], lowers_to_cuda=True)
    msg = str(exc.value)
    assert "'y'" in msg
    assert "no lowering rule produced a kernel" in msg
    assert "TileOp" in msg


def test_no_raise_when_node_lowered_despite_rejection():
    # A rejection was recorded, but a later rule lowered the node anyway
    # (its terminal op is no longer a TileOp/LoopOp) → stay silent.
    g = _graph_with_tile()
    g.nodes["y"].op = _over_budget_kernel()  # now a KernelOp, i.e. lowered
    _raise_on_unlowered(g, [("y", "k:100_materialize_tile", "smem ...")], lowers_to_cuda=True)


def test_no_raise_when_rejection_node_absent():
    _raise_on_unlowered(_graph_with_tile(), [("ghost", "k:x", "smem ...")], lowers_to_cuda=False)


# ---------------------------------------------------------------------------
# Integration: greedy raises, tuning prunes gracefully
# ---------------------------------------------------------------------------


def test_greedy_run_raises_lowering_error():
    pipeline = _build_pipeline()
    with pytest.raises(LoweringError) as exc:
        pipeline.run(_graph_with_tile(), ctx=_small_smem_ctx())
    msg = str(exc.value)
    assert "'y'" in msg
    # The reason is derived from KernelOp.validate via _validate_reason.
    assert "smem 16384 > max_dynamic_smem 2048" in msg


# ---------------------------------------------------------------------------
# Emission-order fallback: a prior that over-extrapolates large (over-budget)
# tiles onto a small shape must not abort the greedy compile. The retry
# blocklist exhausts on the prior-ranked over-budget tiles, then a resolve with
# the prior dropped recovers the in-budget tile (these fixture rules emit it
# first — a property of the fixture, not a promise the enumeration makes; the
# fallback is a VALIDITY mechanism and claims nothing about speed). This is the
# golden-sweep crash: a prior trained on big square matmuls picked a
# >smem-cap tile for the tiny ``qwen3_06b.q_proj`` projection and the assemble
# raised instead of falling back.
# ---------------------------------------------------------------------------


class _BiggestBNFirstPrior:
    """Stub global prior that ranks leaves by ``BN`` descending — i.e. always
    prefers the largest (over-budget) tile, the way a prior trained on big
    square matmuls extrapolates onto a tiny shape. The argmax-BN row scores
    lowest, so greedy keeps choosing over-budget tiles until the blocklist
    retry budget is exhausted."""

    fitted = True

    def mean_scores_features(self, rows: list[dict]) -> list[float]:
        return [-float(row.get("BN", 0)) for row in rows]


def _two_pass_tile_pipeline(
    n_over_budget: int, *, decline: bool = False, overflowing: str | None = None, widest_first: bool = False
) -> Pipeline:
    """Mirror the real lowering shape: pass 0 (partition → tile ``Fork``) emits
    an in-budget option-0 (``BN=8``, emitted first) followed by
    ``n_over_budget`` over-budget tile leaves (``BN=16, 24, …``); pass 1
    (``100_materialize_tile``, carrying the final lowering pass's name so the
    pipeline promises a ``Graph`` of kernels) materializes the chosen tile into a
    ``KernelOp`` and lets ``validate(ctx)`` filter it. Over-budget tiles only fail at the
    materialize pass (like the real planner emitting tile leaves that pass
    through ``Candidate.try_rewrite``'s validate filter unchecked), so the
    prior can rank them top and the blocklist retry engages per tile identity
    (``BN``). Pass 0 ``RuleSkipped``-guards on the BN marker so it never
    re-fires on its own (already-tiled) output.

    With ``decline`` those same leaves are declined by an ordinary ``RuleSkipped``
    instead — the row is refused with nothing recorded, the second way a node ends up
    stranded. With ``overflowing`` only that node's wide tiles overflow; every tile of
    every other node fits. With ``widest_first`` the widest over-budget leaf is emitted
    before the in-budget one, so emission order alone would pick a leaf that overflows."""
    from emmy.compiler.pipeline.fork import DeferredFork

    def _tile_leaf(bn: int) -> TileOp:
        return TileOp(knobs={"BN": bn})

    def emit_tiles(root):
        if "BN" in root.op.knobs:  # already tiled (our own output) → don't re-fork
            raise RuleSkipped("already tiled")
        wide = [16 + 8 * i for i in range(n_over_budget)]
        order = [wide[-1], 8, *wide[:-1]] if widest_first else [8, *wide]
        return [DeferredFork(lambda bn=bn: _tile_leaf(bn), {"BN": bn}) for bn in order]

    def materialize(root):
        bn = root.op.knobs.get("BN", 0)
        if decline and bn > 8:
            # The SILENT decline: an ordinary ``RuleSkipped`` (``reject=False``) records
            # nothing in the rejection sink, so only the surviving TileOp says the row failed.
            raise RuleSkipped(f"nothing lowers BN={bn}")
        fits = bn <= 8 or overflowing not in (None, root.id)
        extents = (64,) if fits else (4096,)  # 256 B fits the 2 KiB cap; 16 KiB overflows
        return KernelOp(body=[Smem(name="buf", extents=extents)], knobs={"BN": bn})

    emit_rule = Rule(
        name="__emit_tiles__",
        pattern=[Pattern(name="root", op_type=TileOp)],
        rewrite=emit_tiles,
        param_names=tuple(inspect.signature(emit_tiles).parameters.keys()),
    )
    mat_rule = Rule(
        name="100_materialize_tile",
        pattern=[Pattern(name="root", op_type=TileOp)],
        rewrite=materialize,
        param_names=tuple(inspect.signature(materialize).parameters.keys()),
    )
    p0 = Pass(name="__partition__", rules=[emit_rule], index=0)
    p1 = Pass(name=FINAL_LOWERING_PASS, rules=[mat_rule], index=1)
    emit_rule.pass_ = p0
    mat_rule.pass_ = p1
    return Pipeline(passes=[p0, p1])


def test_greedy_run_falls_back_to_option0_when_prior_overflows(monkeypatch):
    # The prior ranks 12 over-budget tiles above the lone in-budget tile, so
    # the blocklist retry can never reach it within its budget. Before the
    # prior-less fallback this raised LoweringError; now ``Pipeline.run``
    # re-resolves without the prior and this fixture's first leaf is in budget.
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod

    monkeypatch.setattr(greedy_mod, "_load_prior_safe", lambda: _BiggestBNFirstPrior())
    terminal = _two_pass_tile_pipeline(n_over_budget=12).run(_graph_with_tile(), ctx=_small_smem_ctx())
    op = terminal.nodes["y"].op
    assert isinstance(op, KernelOp), "the in-budget first-emitted tile must lower (no LoweringError)"
    assert op.knobs.get("BN") == 8, "the recovered tile is the budget-safe emission-order leaf"


def test_emission_order_fallback_keeps_the_prior_at_every_other_node(monkeypatch):
    # One node whose prior-ranked tiles all overflow exhausts the retry budget. The fallback
    # drops the prior at that node alone: its neighbour, whose every tile fits, keeps the
    # prior's pick instead of falling to emission order with it.
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod

    monkeypatch.setattr(greedy_mod, "_load_prior_safe", lambda: _BiggestBNFirstPrior())
    graph = _graph_with_tile()
    graph.add_node(op=TileOp(knobs=_STAMP), inputs=["x"], output=Tensor("z", (4,), "f32"), node_id="z")
    graph.outputs = ["y", "z"]
    terminal = _two_pass_tile_pipeline(n_over_budget=12, overflowing="y").run(graph, ctx=_small_smem_ctx())
    assert terminal.nodes["y"].op.knobs.get("BN") == 8, "the stuck node takes the emission-order leaf"
    assert terminal.nodes["z"].op.knobs.get("BN") == 16 + 8 * 11, "its neighbour keeps the prior's widest tile"


def test_a_retry_decides_again_only_at_the_blocked_node(monkeypatch):
    # Two matmuls of two shapes, two kernels. The first attempt's first scored row is refused once, so the compile
    # retries. The attempts of one compile share the schedule decision memo: the retry scores the blocked node alone
    # and takes every other decision from the memo, still recorded in its trace as a compile that never retried
    # records it. A second compile shares nothing and scores every node again.
    import emmy.compiler.pipeline.search.policy.greedy as policy
    import emmy.compiler.pipeline.search.strategy.greedy as strategy
    from emmy.compiler.ir.frontend.ir import MatmulOp
    from emmy.compiler.pipeline import CUDA_PASSES
    from emmy.compiler.pipeline.pipeline import Run

    scored: list[list[str]] = []
    traces: list = []
    stream, resolve, stuck = policy._stream_tiers, Run.resolve, strategy._stuck

    def resolving(self, *args, **kwargs):
        scored.append([])
        terminal, trace = resolve(self, *args, **kwargs)
        traces.append(trace)
        return terminal, trace

    refuse = [True]

    def refused_once(terminal, rejections, **kwargs):
        if refuse[0] and len(traces) == 1:
            return {scored[0][0]: ("test", "the first attempt's row is refused")}
        return stuck(terminal, rejections, **kwargs)

    monkeypatch.setattr(policy, "_stream_tiers", lambda fp, *a: (scored[-1].append(fp.node_id), stream(fp, *a))[1])
    monkeypatch.setattr(Run, "resolve", resolving)
    monkeypatch.setattr(strategy, "_stuck", refused_once)

    def graph() -> Graph:
        g = Graph()
        for i, (m, k, n) in enumerate([(64, 64, 64), (128, 256, 128)]):
            g.add_node(InputOp(), [], Tensor(f"x{i}", (m, k), "f16"), node_id=f"x{i}")
            g.add_node(InputOp(), [], Tensor(f"w{i}", (k, n), "f16"), node_id=f"w{i}")
            g.add_node(MatmulOp(), [f"x{i}", f"w{i}"], Tensor(f"o{i}", (m, n), "f16"), node_id=f"o{i}")
        g.inputs, g.outputs = ["x0", "w0", "x1", "w1"], ["o0", "o1"]
        return g

    def schedules(trace) -> dict:
        return {d.node_id: dict(d.knob_delta) for d in trace}

    ctx = Context.from_target((12, 0))
    Pipeline.build(CUDA_PASSES).run(graph(), ctx=ctx)
    blocked = scored[0][0]
    assert len(traces) == 2 and len(set(scored[0])) == 2, "two kernels scored, then one retry"
    assert scored[1] == [blocked], "the retry scores the blocked node alone"
    retried = schedules(traces[1])
    assert retried[blocked] != schedules(traces[0])[blocked], "the blocked node took another row"

    refuse[0] = False
    scored.clear()
    traces.clear()
    Pipeline.build(CUDA_PASSES).run(graph(), ctx=ctx)
    assert len(traces) == 1 and len(set(scored[0])) == 2, "a fresh compile scores every node again"
    single = schedules(traces[0])
    assert {n: r for n, r in retried.items() if n != blocked} == {n: r for n, r in single.items() if n != blocked}, (
        "every decision the retry took from the memo is a single attempt's"
    )


def test_emission_order_fallback_skips_the_blocked_leaves(monkeypatch):
    # The widest tile is emitted first and overflows, and the first retry blocks it. Emission
    # order alone would pick it again in the fallback; the fallback takes the first leaf the
    # retries did not block, which here is the in-budget one.
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod

    monkeypatch.setattr(greedy_mod, "_load_prior_safe", lambda: _BiggestBNFirstPrior())
    terminal = _two_pass_tile_pipeline(n_over_budget=12, widest_first=True).run(_graph_with_tile(), ctx=_small_smem_ctx())
    op = terminal.nodes["y"].op
    assert isinstance(op, KernelOp), "the fallback must not re-pick the blocked widest tile"
    assert op.knobs.get("BN") == 8


def test_greedy_run_still_raises_when_no_in_budget_option(monkeypatch):
    # The fallback must not paper over a genuinely un-lowerable shape: when
    # EVERY tile is over-budget, option-0 overflows too and the loud
    # LoweringError still fires (no in-budget leaf exists to recover).
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod

    monkeypatch.setattr(greedy_mod, "_load_prior_safe", lambda: _BiggestBNFirstPrior())
    # Drop the in-budget option-0: shift all leaves over budget by tuning the
    # materializer to overflow for every BN (handled by the all-over-budget
    # single-option pipeline already covered by ``_build_pipeline``).
    with pytest.raises(LoweringError):
        _build_pipeline().run(_graph_with_tile(), ctx=_small_smem_ctx())


# ---------------------------------------------------------------------------
# The SILENT strand: a materializer that declines a row with an ordinary
# ``RuleSkipped`` (``reject=False``) records nothing, so for a node in that state the
# rejection sink is empty and every mechanism keyed on it — the blocklist retry, the
# prior-off re-resolve, the loud ``LoweringError`` — used to look straight past it. The
# compile returned a terminal still holding the ``TileOp`` and reported success; the graph
# died later in ``plan_from_graph`` ("non-CudaOp 'TileOp'"), at engine init on the deploy
# and mid-campaign under ``run --bench``. The terminal itself is now the evidence: under a
# pipeline that runs to the final lowering pass, a surviving tile is a stranded node.
# ---------------------------------------------------------------------------


def _silently_declining_pipeline(pass_name: str) -> Pipeline:
    """One pass, named ``pass_name``, whose only rule declines the ``TileOp`` at ``y``
    with an ordinary ``RuleSkipped``. Nothing reaches the rejection sink and the node
    survives the pass unchanged."""

    def rewrite(root):  # noqa: ARG001 — the decline is fixed
        raise RuleSkipped("this row's projection is not one this lowering owns")

    rule = Rule(
        name="010_materialize",
        pattern=[Pattern(name="root", op_type=TileOp)],
        rewrite=rewrite,
        param_names=tuple(inspect.signature(rewrite).parameters.keys()),
    )
    pass_ = Pass(name=pass_name, rules=[rule], index=0)
    rule.pass_ = pass_
    return Pipeline(passes=[pass_])


def test_greedy_run_raises_when_the_only_lowering_declines_silently():
    with pytest.raises(LoweringError) as exc:
        _silently_declining_pipeline(FINAL_LOWERING_PASS).run(_graph_with_tile(), ctx=_small_smem_ctx())
    msg = str(exc.value)
    assert "'y'" in msg
    assert "no lowering rule produced a kernel" in msg


def test_greedy_run_keeps_the_tile_terminal_of_a_truncated_pipeline():
    # ``emmy compile --ir tile`` and the loop backend stop before the final lowering pass,
    # where a surviving TileOp is the requested answer — the check must not fire there.
    terminal = _silently_declining_pipeline("tile/schedule").run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert isinstance(terminal.nodes["y"].op, TileOp)


def test_greedy_run_retries_past_a_silently_declined_row(monkeypatch):
    # The fallback the strand used to escape: the prior ranks two rows this lowering
    # declines above the one it accepts, and the blocklist retry walks past both (keyed on
    # the surviving tile's BN) instead of returning the half-lowered graph as a success.
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod

    monkeypatch.setattr(greedy_mod, "_load_prior_safe", lambda: _BiggestBNFirstPrior())
    terminal = _two_pass_tile_pipeline(n_over_budget=2, decline=True).run(_graph_with_tile(), ctx=_small_smem_ctx())
    op = terminal.nodes["y"].op
    assert isinstance(op, KernelOp), "the accepted row must lower (no half-lowered terminal)"
    assert op.knobs.get("BN") == 8


def test_run_leaves_no_state_on_pipeline():
    # The rejection sink is Run-scoped (``Run.rejections``), never stashed on
    # the shared frozen Pipeline, so concurrent runs can't clobber each other.
    pipeline = _build_pipeline()
    with pytest.raises(LoweringError):
        pipeline.run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert not hasattr(pipeline, "_lowering_rejections")


# ---------------------------------------------------------------------------
# A lowering pass that *raises* (not a validate filter) aborts a greedy compile loudly.
# ---------------------------------------------------------------------------


def _build_raising_pipeline() -> Pipeline:
    """One pass, one rule matching the ``TileOp`` at ``y`` whose rewrite
    *raises* a ``LoweringError`` (an un-lowerable shape a deterministic pass
    chokes on), rather than returning a validate-filtered option."""

    def rewrite(root):  # noqa: ARG001
        raise LoweringError("synthetic un-lowerable shape")

    rule = Rule(
        name="__raising_lower__",
        pattern=[Pattern(name="root", op_type=TileOp)],
        rewrite=rewrite,
        param_names=tuple(inspect.signature(rewrite).parameters.keys()),
    )
    pass_ = Pass(name="__test_raise__", rules=[rule], index=0)
    rule.pass_ = pass_
    return Pipeline(passes=[pass_])


def test_greedy_run_propagates_lowering_exception():
    # Greedy uses ``Run.resolve`` (no containment) — a raising lowering pass
    # propagates loudly, exactly as before.
    pipeline = _build_raising_pipeline()
    with pytest.raises(LoweringError, match="synthetic un-lowerable shape"):
        pipeline.run(_graph_with_tile(), ctx=_small_smem_ctx())


# ---------------------------------------------------------------------------
# The materializer's OTHER decline: a projection tail whose chain reads a name
# the sliced node does not compute (``_atom._warp_epilogue``). It is the same
# kind of answer as the ``UnbindableProjection`` decline — this row's binding is
# refused — so it must reach the rejection sink. While it did not, a compile that
# took a structural cut whose remainder is mis-sliced returned a terminal still
# holding the ``TileOp``, reported success, and died downstream in
# ``plan_from_graph`` ("non-CudaOp 'TileOp'") — an engine-init crash on a serve
# boot whose measured evidence priced that cut cheapest.
# ---------------------------------------------------------------------------


def _mis_sliced_tail():
    """A projection tail whose chain op reads ``acc2`` — a sibling channel's
    accumulator, which a node sliced to one channel never computes."""
    from emmy.compiler.ir.stmt import parse_body

    return list(
        parse_body(
            """
            result = copy(acc2)
            out[m, n] = result
            """
        )
    )


def test_mis_sliced_projection_tail_declines_as_a_rejection():
    from emmy.compiler.ir.sigma import Sigma
    from emmy.compiler.pipeline import RuleSkipped
    from emmy.compiler.pipeline.passes.lowering.kernel._atom import _warp_epilogue

    with pytest.raises(RuleSkipped) as exc:
        _warp_epilogue(_mis_sliced_tail(), "acc", "m", "n", Sigma.IDENTITY)
    assert "acc2" in exc.value.reason
    assert exc.value.reject, "the decline must record as a rejection or the greedy retry never sees it"


def test_greedy_run_raises_when_the_projection_tail_is_mis_sliced():
    # End to end through the engine: the only lowering declines this row, so the
    # node stays a TileOp — the compile must say so, not hand a half-lowered
    # graph to the backend.
    from emmy.compiler.ir.sigma import Sigma
    from emmy.compiler.pipeline.passes.lowering.kernel._atom import _warp_epilogue

    def rewrite(root):  # noqa: ARG001 — the decline is fixed
        return _warp_epilogue(_mis_sliced_tail(), "acc", "m", "n", Sigma.IDENTITY)

    rule = Rule(
        name="010_materialize",
        pattern=[Pattern(name="root", op_type=TileOp)],
        rewrite=rewrite,
        param_names=tuple(inspect.signature(rewrite).parameters.keys()),
    )
    pass_ = Pass(name="lowering/kernel", rules=[rule], index=0)
    rule.pass_ = pass_
    with pytest.raises(LoweringError) as exc:
        Pipeline(passes=[pass_]).run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert "'y'" in str(exc.value)
    assert "acc2" in str(exc.value)


# ---------------------------------------------------------------------------
# A refused row on ONE piece of a composed route re-ranks that piece inside the
# same structural route, across as many retries as the piece has rows; once no
# row of the piece binds, the one structural pick retired is the cut that minted
# the piece, so every other kernel-set decision stays as the evidence took it.
# Observed on the DeepSeek-V4 ``post4096`` twin: the greedy elected the composed
# placement route, a consumer piece's top-ranked row was refused by the kernel
# binder, and the retry could never re-rank it — the blocklist was keyed on the
# terminal node's knob row, which a kernel-stage pass had stamped with a policy
# knob no schedule leaf spells — so the second attempt re-picked
# the same row and the strategy retired the structural picks wholesale, onto the
# fused root the disqualification index already priced ``inf``.
# ---------------------------------------------------------------------------


def _composed_fragment(input_id: str, suffix: str) -> Graph:
    """The composed route ``input -> y_ws (k_ws) -> y__cut (k_residual)`` replacing the kernel it is
    offered on; the splice hands that kernel's id to the residual root, so the terminal tells the
    routes apart by what each kernel reads (:func:`_label`)."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor(input_id, (4,), "f32"), node_id=input_id)
    ws, cut = f"y_ws{suffix}", f"y__cut{suffix}"
    g.add_node(op=TileOp(knobs=_STAMP), inputs=[input_id], output=Tensor(ws, (4,), "f32"), node_id=ws)
    g.add_node(op=TileOp(knobs=_STAMP), inputs=[ws], output=Tensor(cut, (4,), "f32"), node_id=cut)
    g.outputs = [cut]
    return g


def _label(node) -> str:
    """A placeholder kernel of the composed route, by where it sits: a workspace producer by its node, the kernel
    the route is offered on and each residual by the buffer it reads."""
    if node.id.startswith("y_ws"):
        return f"k_ws{node.id.removeprefix('y_ws')}"
    return {"x": "k_test", "y_ws": "k_residual", "y_ws2": "k_residual2"}[node.inputs[0]]


def _composed_route_pipeline(refused: dict[str, set[int]], *, rows: tuple[int, ...] = (8, 16), cut_residual: bool = False) -> Pipeline:
    """Pass 0 is the kernel-set fork at ``k_test`` (and, with ``cut_residual``, again at the residual
    ``k_residual`` — the piece's own cut): keep it fused beside the composed route. Pass 1
    schedules each kernel over ``rows``. Pass 2 materializes every row except the ``refused`` ones
    per kernel name, which it declines with a rejecting skip — the kernel binder's
    projection-ownership refusal. Pass 3 is the kernel-stage policy stamp: a decided knob lands on
    every node still un-lowered, as the kernel-lowering policy knobs once did on the production terminal."""
    from dataclasses import replace

    from emmy.compiler.pipeline.fork import DeferredFork
    from emmy.compiler.pipeline.pipeline import RuleSkipped

    def cut(root):
        if "BN" in root.op.knobs or "PLACE" in root.op.knobs:
            raise RuleSkipped("already decided")
        if _label(root) == "k_test":
            fragment, seam = _composed_fragment("x", ""), "PLACE@seam"
        elif _label(root) == "k_residual" and cut_residual:
            fragment, seam = _composed_fragment("y_ws", "2"), "PLACE@seam.1"
        else:
            raise RuleSkipped("not a kernel-set fork")
        fused = DeferredFork(lambda: TileOp(knobs={"PLACE": "fuse"}), {"PLACE": "fuse"})
        return [fused, DeferredFork(lambda: fragment, {seam: "cut"}, structural=True)]

    def schedule(root):
        if "BN" in root.op.knobs:
            raise RuleSkipped("already scheduled")
        return [DeferredFork(lambda bn=bn: TileOp(knobs={"BN": bn}), {"BN": bn}) for bn in rows]

    def materialize(root):
        bn = root.op.knobs["BN"]
        if bn in refused.get(_label(root), ()):
            raise RuleSkipped("kernel binder refuses this row's projection ownership", reject=True)
        return KernelOp(body=[Smem(name="buf", extents=(64,))], knobs={"BN": bn})

    def stamp(root):
        if "POLICY" in root.op.knobs:
            raise RuleSkipped("already stamped")
        return replace(root.op, knobs={**root.op.knobs, "POLICY": True})

    passes = []
    for i, (name, fn) in enumerate((("__cut__", cut), ("__schedule__", schedule), ("__materialize__", materialize), ("__stamp__", stamp))):
        rule = Rule(name=name, pattern=[Pattern(name="root", op_type=TileOp)], rewrite=fn, param_names=("root",))
        rule.pass_ = Pass(name=name, rules=[rule], index=i)
        passes.append(rule.pass_)
    return Pipeline(passes=passes)


def _elect_composed_route(monkeypatch) -> None:
    """The prior ranks the widest ``BN`` first, and every kernel-set fork takes its composed route while one is
    on the ballot — the placement prior's pick on the DeepSeek-V4 twin."""
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod

    monkeypatch.setattr(greedy_mod, "_load_prior_safe", lambda: _BiggestBNFirstPrior())
    monkeypatch.setattr(greedy_mod, "kernel_set_ranking", lambda fp, *_: sorted(fp.flat(), key=lambda o: not o.structural))


def _kernels(terminal: Graph) -> dict[str, tuple[str, int]]:
    return {nid: (_label(n), n.op.knobs["BN"]) for nid, n in terminal.nodes.items() if isinstance(n.op, KernelOp)}


def test_refused_piece_rows_rerank_within_the_composed_route(monkeypatch):
    # The consumer's first two rows are refused; the third binds. Two retries, both re-ranking the
    # same piece, and the route never surrenders to the fused root.
    _elect_composed_route(monkeypatch)
    pipeline = _composed_route_pipeline({"k_residual": {24, 16}}, rows=(8, 16, 24))
    terminal = pipeline.run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert _kernels(terminal) == {"y_ws": ("k_ws", 24), "y": ("k_residual", 8)}, "the refused piece re-ranks onto its third row"


def test_a_retry_takes_the_cut_from_the_memo(monkeypatch):
    # The consumer piece's first two rows are refused, so the compile takes three attempts. The root's cut fork has
    # the same ballot and blocklist in each, so the placement prior ranks it once in the compile and the later
    # attempts take the cut from the memo, recorded in their receipts as a single attempt records it. A second
    # compile shares nothing.
    import emmy.compiler.pipeline.search.policy.greedy as greedy_mod
    from emmy.compiler.ir.tile.ir import TileOp
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.pins import PLACEMENT_DECISIONS_HINT

    _elect_composed_route(monkeypatch)
    # These tiles have no body, so each is known by its knobs.
    monkeypatch.setattr(TileOp, "identity_key", lambda self, **_: tuple(sorted(self.knobs.items())))
    ranked: list[str] = []
    rank = greedy_mod.kernel_set_ranking
    monkeypatch.setattr(greedy_mod, "kernel_set_ranking", lambda fp, *a: (ranked.append(fp.node_id), rank(fp, *a))[1])
    attempts: list = []
    resolve = Run.resolve
    monkeypatch.setattr(Run, "resolve", lambda self, *a, **k: (attempts.append(1), resolve(self, *a, **k))[1])

    retried = _composed_route_pipeline({"k_residual": {24, 16}}, rows=(8, 16, 24)).run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert len(attempts) == 3 and ranked == ["y"], "three attempts, one ranking of the root's cut"
    ranked.clear()
    attempts.clear()
    single = _composed_route_pipeline({}, rows=(8, 16, 24)).run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert len(attempts) == 1 and ranked == ["y"], "a fresh compile ranks the cut again"
    assert retried.hints.get(PLACEMENT_DECISIONS_HINT) == single.hints.get(PLACEMENT_DECISIONS_HINT)


def test_greedy_compile_retains_final_placement_receipt(monkeypatch):
    """The A/B pin gate can verify a consumed graph splice after CUDA emission."""
    from emmy.compiler.pipeline.search.pins import PLACEMENT_DECISIONS_HINT

    _elect_composed_route(monkeypatch)
    terminal = _composed_route_pipeline({}).run(_graph_with_tile(), ctx=_small_smem_ctx())

    assert {"PLACE@seam": "cut"} in terminal.hints.get(PLACEMENT_DECISIONS_HINT)


def test_exhausted_piece_retires_only_its_own_cut(monkeypatch, caplog):
    # Every row of the residual's own residual piece is refused: the cut that minted it is retired
    # at its fork and decided again, while the root's cut — an evidence decision — stays. Retirement
    # is logged loudly with the rejection reason.
    import logging

    _elect_composed_route(monkeypatch)
    pipeline = _composed_route_pipeline({"k_residual2": {8, 16}}, cut_residual=True)
    with caplog.at_level(logging.WARNING, logger="emmy.compiler.pipeline"):
        terminal = pipeline.run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert _kernels(terminal) == {"y_ws": ("k_ws", 16), "y": ("k_residual", 16)}, "the residual keeps fused; the root's cut survives"
    assert any("retir" in r.message and "projection ownership" in r.message for r in caplog.records if r.levelno == logging.WARNING)


def test_structural_pick_is_revisited_only_when_no_piece_row_binds(monkeypatch):
    # With no row of the residual binding and no cut of its own, the cut that minted it is the
    # root's — the fused root is the one resolution left.
    _elect_composed_route(monkeypatch)
    terminal = _composed_route_pipeline({"k_residual": {8, 16}}).run(_graph_with_tile(), ctx=_small_smem_ctx())
    assert _kernels(terminal) == {"y": ("k_test", 16)}, "every row refused → the fused route is the fallback"
