"""Serving, the serving audit and a golden's record run build a layer's twins narrowest first, each under the weight
layouts the twins before it bound (CPU-only)."""

from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from emmy.commands.compile import GoldenSelection
from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.frontend.ir import TransposeOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.serving.twins import twins_in_build_order
from tests.compiler.terms import contraction, slab


def _traced(width, source: str | None, shape=(8, 8)) -> Graph:
    """A traced program with ``width`` tokens (``"num_tokens"``: symbolic) binding checkpoint tensor ``source``."""
    from emmy.compiler.dim import Dim

    graph = Graph()
    tokens = Dim(width) if isinstance(width, str) else width
    graph.add_node(InputOp(), [], Tensor("x", (tokens, 8), "f32"), node_id="x")
    if source is not None:
        graph.add_node(ConstantOp(name="w", source_path=source, source_shape=shape), [], Tensor("w", shape, "f32"), node_id="w")
    graph.inputs, graph.outputs = ["x"], ["x"]
    return graph


def test_twins_bind_one_layers_tensors_and_build_narrowest_first():
    """Twins are grouped by the checkpoint tensors they bind and ordered by their own sizes, not by their names."""
    graphs = {
        "a": _traced(64, "layers.0.w"),
        "b": _traced("num_tokens", "layers.3.w"),
        "c": _traced(1, "layers.0.w"),
        "d": _traced(16, "layers.3.w"),
        "e": _traced(16, "layers.0.w"),
        "f": _traced(1, None),
        "g": _traced(1, None),
    }
    order = list(twins_in_build_order(graphs, lambda _graph: set()))
    assert [key for key, _ in order] == ["c", "e", "a", "d", "b", "f", "g"]
    scopes = dict(order)
    assert scopes["c"] is scopes["a"] and scopes["d"] is scopes["b"]
    assert scopes["c"] is not scopes["d"] and scopes["f"] is not scopes["g"]
    # Native preparation compiles each of its programs alone: its twins settle no layout for the plugin's or each other.
    native = dict(
        twins_in_build_order(
            {**graphs, "c1-native": _traced(1, "layers.0.w"), "e16-native": _traced(16, "layers.0.w")}, lambda _graph: set()
        )
    )
    assert len({id(native[key]) for key in ("c", "c1-native", "e16-native")}) == 3 and native["c"] is native["a"]
    # But a batched step's Gated DeltaNet layer, which it compiles in the layouts of the plugin's twins.
    batched = dict(twins_in_build_order({**graphs, "gdn8-batch-native": _traced(8, "layers.0.w")}, lambda _graph: set()))
    assert batched["gdn8-batch-native"] is batched["c"]
    # A record of one realization builds its own family alone, the same twins in the same order, and lowers no other.
    lowered = []
    family = list(twins_in_build_order(graphs, lambda graph: lowered.append(graph) or set(), of="e"))
    assert [key for key, _ in family] == ["c", "e", "a"] and lowered == [graphs["a"], graphs["c"], graphs["e"]]


def test_programs_of_two_models_that_name_a_tensor_alike_are_not_twins():
    """A hardware golden holds programs of many models: a tensor path alone (``weight``) names a different tensor in
    each, so programs reading it at another shape take scopes of their own, while one model's twins still share."""
    graphs = {
        "a1": _traced(1, "weight", (8, 8)),
        "a16": _traced(16, "weight", (8, 8)),
        "b1": _traced(1, "weight", (16, 8)),
    }
    scopes = dict(twins_in_build_order(graphs, lambda _graph: set()))
    assert scopes["a1"] is scopes["a16"] and scopes["b1"] is not scopes["a1"]


def _constants(*names):
    def constant(name):
        transposed = not name.endswith("__source")
        return ConstantOp(name="w", load_ops=(TransposeOp((-2, -1)),) if transposed else (), source_path="w", source_shape=(4, 8))

    return SimpleNamespace(loadable_constants=lambda: [(name, constant(name)) for name in names], inputs=[], outputs=[])


def test_the_audit_compiles_a_later_twin_under_the_layout_an_earlier_twin_bound(caplog):
    from emmy.commands.eval import audit_twins
    from emmy.compiler.pipeline.passes.tile import _layout

    seen = []

    def compile_twin(name, _graph):
        seen.append((name, dict(_layout._SETTLED.get() or {})))
        if name == "gdn64":
            raise RuntimeError("no row")
        return _constants("w__source")

    twins = {"gdn64": _traced(64, "w"), "gdn16": _traced(16, "w"), "gdn1": _traced(1, "w")}
    with caplog.at_level(logging.INFO, logger="emmy.commands.eval"):
        broken = audit_twins(twins, compile_twin, "std", lambda _graph: set())
    assert seen == [("gdn1", {}), ("gdn16", {"w": "source"}), ("gdn64", {"w": "source"})]
    assert broken == 1
    assert "std: gdn16 compiles with w=source settled by gdn1" in caplog.text


def test_a_fork_less_reader_in_a_wider_twin_settles_the_family_folded():
    """``gdn16`` holds a reader the cut pass offers no layout fork for (a 1-D read), so ``w`` stays folded there. The
    family settles ``w`` folded before ``gdn1``, which would otherwise pick source, decides: no twin is refused."""
    from dataclasses import replace

    from emmy.commands.eval import audit_twins
    from emmy.compiler.pipeline.passes.tile import _layout

    gdn16 = _twin(16)
    reader = gdn16.nodes["y"].op
    axis_k = Axis("k", 8)
    flat = replace(
        reader,
        op=contraction(axis_k, slab("xv", "x", "k"), (slab("wv", "w", "k"), "acc")),
        output_specs=(OutputSpec(parse_body("z[n] = acc")[0]),),
    )
    gdn16.add_node(flat, ["x", "w"], outputs=(Tensor("z", (16,), "f32"),), node_id="z")
    gdn16.outputs = ["y", "z"]
    assert _layout.fork_less_reads(gdn16) == {"w"}
    assert _layout.fork_less_reads(_twin(4)) == set()
    seen = []

    def compile_twin(name, _graph):
        settled = dict(_layout._SETTLED.get() or {})
        seen.append((name, settled))
        return _constants("w" if settled.get("w") == "folded" else "w__source")

    broken = audit_twins({"gdn16": gdn16, "gdn1": _twin(4)}, compile_twin, "std", _layout.fork_less_reads)
    assert broken == 0
    assert seen == [("gdn1", {"w": "folded"}), ("gdn16", {"w": "folded"})]


def _linear(width: int) -> Graph:
    """A traced width twin: ``x @ weight.T`` over ``width`` tokens, binding checkpoint tensor ``weight``."""
    import torch

    from emmy.compiler.trace.torch import trace_module

    torch.manual_seed(0)
    return trace_module(torch.nn.Linear(8, 4, bias=False), (torch.randn(width, 8),))


def test_the_record_run_compiles_each_target_with_its_familys_settled_layouts(monkeypatch):
    """The golden target walk compiles each target through the golden replay path (``_handle_run_ir``) with the
    layouts its family settled so far, and records what that compile bound."""
    from emmy.commands import run
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.dump import CompilerDump
    from emmy.compiler.pipeline.passes.tile import _layout
    from emmy.compiler.pipeline.search import golden
    from emmy.serving.twins import graph_layouts

    rows = {
        ("t16", (), ()): [SimpleNamespace(name="gdn16.k_linear.m16", kernel="t16")],
        ("t1", (), ()): [SimpleNamespace(name="gdn1.k_linear.m1", kernel="t1")],
    }
    programs = [_linear(16), _linear(1)]
    document = SimpleNamespace(
        rows=[row for group in rows.values() for row in group],
        target_rows=lambda: rows,
        targets=lambda: [SimpleNamespace(ref=ref, traced=index) for index, ref in enumerate(("t16", "t1"))],
        program=lambda index: programs[index],
        shared_regime=lambda rows=None: {},
        compute_cap=(8, 9),
        gpu_name=None,
    )
    monkeypatch.setattr(golden.GoldenFile, "load", staticmethod(lambda _path: document))

    async def no_bench(*_args, **_kwargs):
        return None

    monkeypatch.setattr(run, "bench_lowered_vs_torch", no_bench)
    seen = []

    def run_once(args, *, on_compiled, **_walk):  # the golden branch of ``_handle_run_once``, past its GPU check and row resolution
        selection = GoldenSelection(graph=programs[0 if args.realization.startswith("gdn16") else 1])
        settled = dict(_layout._SETTLED.get() or {})
        compiled = []
        run._handle_run_ir(args, CudaBackend, CompilerDump, selection, lambda graph: (compiled.append(graph), on_compiled(graph)))
        seen.append(
            (
                args.realization,
                settled,
                sorted(name for name, transposed in graph_layouts(compiled[0]) if transposed or name.endswith("__source")),
            )
        )

    monkeypatch.setattr(run, "_handle_run_once", run_once)
    args = SimpleNamespace(
        input=None,
        code=None,
        ir=None,
        json=None,
        golden="g.json",
        bench=False,
        dump_dir=None,
        debug=False,
        dynamic=None,
        seed=0,
        warmup=1,
        iters=1,
        bench_backends="",
        strict_correctness=False,
        ab=None,
    )
    run._run_golden_targets(args)
    (narrow, first, bound), (wide, then, wide_bound) = seen
    assert (narrow, first, wide) == ("gdn1.k_linear.m1", {}, "gdn16.k_linear.m16")
    (weight,) = bound
    layout = "source" if weight.endswith("__source") else "folded"
    assert then == {weight.removesuffix("__source"): layout}
    assert wide_bound == bound


def test_a_named_realization_compiles_with_the_layouts_its_narrower_twins_bound(tmp_path, monkeypatch):
    """``run --golden PATH --realization NAME`` — the one way to record or tune a single twin — compiles that twin with
    the layouts its family's narrower twins bind, as the walk and serving do; a twin alone would measure kernels
    serving never builds. A walk's own scope is left as it is."""
    from emmy.commands import run
    from emmy.commands.compile import resolve_golden_arg
    from emmy.compiler.pipeline.passes.tile import _layout
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from emmy.compiler.pipeline.search.golden.working import write_trace_inventories
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.pipeline.search.policy import greedy as policy
    from emmy.compiler.pipeline.search.space import regime_pins
    from emmy.serving.twins import graph_layouts

    path = tmp_path / "twins.json"
    write_trace_inventories({"gdn1": _linear(1), "gdn16": _linear(16)}, path, ctx=Context.from_target((8, 9)))
    names = {row.name.split(".", 1)[0]: row.name for row in GoldenFile.load(path).rows}

    def named(twin, **extra):
        args = SimpleNamespace(golden=str(path), realization=names[twin], code=None, input=None, ir=None, dynamic=None, **extra)
        return args, resolve_golden_arg(args)

    narrow, selection = named("gdn1")
    with run._family_layouts(narrow, selection):
        assert not _layout._SETTLED.get()
        graph = selection.graph.copy()
        compiled = Pipeline.build(run._replay_stage_and_passes(graph, embedded_golden=True)[1]).run(graph)
    (weight,) = [name for name, transposed in graph_layouts(compiled) if transposed or name.endswith("__source")]
    bound = {weight.removesuffix("__source"): "source" if weight.endswith("__source") else "folded"}
    with monkeypatch.context() as patch:
        # The cut pass decides the layouts: a narrower twin is compiled that far, and nothing of it is scheduled.
        patch.setattr(policy, "_stream_tiers", lambda *_args: pytest.fail("a narrower twin was scheduled"))
        with run._family_layouts(*named("gdn16")):
            assert _layout._SETTLED.get() == bound
    # A hand pin is for the twin under study; the narrower twins compile as serving builds them, with none.
    ((name, layout),) = bound.items()
    with pinned_knobs({f"LAYOUT@{name}": "folded" if layout == "source" else "source"}), run._family_layouts(*named("gdn16")):
        assert _layout._SETTLED.get() == bound
    with _layout.settled_layouts({"w": "source"}), run._family_layouts(*named("gdn16"), explicit=False):
        assert _layout._SETTLED.get() == {"w": "source"}
    # A narrower twin whose rows spell every precision gate, as a record writes them, is still the same family.
    with GoldenFile.edit(path) as document:
        document.rows[:] = [replace(row, pins=regime_pins(row.pins)) if row.name == names["gdn1"] else row for row in document.rows]
    with run._family_layouts(*named("gdn16")):
        assert _layout._SETTLED.get() == bound


def _twin(n: int) -> Graph:
    """A traced width twin: one kernel reading the transposed weight ``w`` at output width ``n``. Every twin binds the
    same checkpoint tensor (its source shape does not depend on ``n``), as one layer's twins do."""
    axis_n, axis_k = Axis("n", n), Axis("k", 8)
    tile = TileOp(
        op=contraction(axis_k, slab("xv", "x", "k"), (slab("wv", "w", "k", "n"), "acc")),
        place=Placement(free=(axis_n,)),
        axes=(axis_n, axis_k),
        output_specs=(OutputSpec(parse_body("y[n] = acc")[0]),),
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (8,), "f32"), node_id="x")
    graph.add_node(
        ConstantOp(name="w", load_ops=(TransposeOp((-2, -1)),), source_path="w", source_shape=(64, 8)),
        [],
        Tensor("w", (8, n), "f32"),
        node_id="w",
    )
    graph.add_node(tile, ["x", "w"], outputs=(Tensor("y", (n,), "f32"),), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    return graph


def _measure(db, graph, layout, ctx, pipeline):
    """Record one perf row for the kernel ``graph`` forms under ``layout``, kept whole and unsplit: pinned, so the
    measured kernel is the one the layout arms leave, whatever a prior would pick at those forks."""
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.golden import evidence_scope
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    with evidence_scope([]), pinned_knobs({"PLACE": "fuse", "REDUCE": "", "LAYOUT@w": layout}):
        formed = pipeline.run(graph.copy(), ctx=ctx)
    node = next(node for node in formed.nodes.values() if isinstance(node.op, TileOp))
    kernel = kernel_row(node.op.with_io(formed, node))
    db.record_kernel(kernel)
    db.record_perf(ctx, kernel.exact_identity, bindings={}, knobs={"WORK": "t32"}, status="ok", us=17.0)


def test_a_twin_whose_rows_cover_only_the_other_layout_fails_the_audit():
    """gdn1's rows measure only its source-layout kernel, gdn16's only its folded one. Alone, gdn16 deploys folded;
    built after gdn1, as serving builds it, it must read ``w`` in source layout too, and strict evidence refuses the
    kernel no row measures — the error serving would hit."""
    from emmy import config
    from emmy.commands.eval import audit_twins
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.golden import evidence_scope
    from emmy.compiler.pipeline.search.policy.greedy import EvidenceError

    ctx, pipeline, db = Context.from_target((7, 0)), Pipeline.build(["tile/cut"]), SearchDB()
    twins = {"gdn1": _twin(4), "gdn16": _twin(16)}
    _measure(db, twins["gdn1"], "source", ctx, pipeline)
    _measure(db, twins["gdn16"], "folded", ctx, pipeline)

    def compile_twin(_name, graph):
        return pipeline.run(graph.copy(), ctx=ctx, db=db)

    with evidence_scope([]), config.strict_evidence_override(True):
        assert {name for name, _ in compile_twin("gdn16", twins["gdn16"]).loadable_constants()} == {"w"}
        with pytest.raises(EvidenceError):
            from emmy.compiler.pipeline.passes.tile._layout import fork_less_reads, settled_layouts

            with settled_layouts({"w": "source"}):
                compile_twin("gdn16", twins["gdn16"])
        assert audit_twins(twins, compile_twin, "std", fork_less_reads) == 1


def test_settled_layouts_leave_the_fork_one_arm():
    from emmy.compiler.pipeline import Match, Rule
    from emmy.compiler.pipeline.passes.tile._layout import layout_forks, settled_layouts

    graph = _twin(4)
    match = Match(graph=graph, root_node_id="y", rule=Rule(name="test", pattern=[]))
    with settled_layouts({"w": "source"}):
        assert [option.knobs for option in layout_forks(match, graph.nodes["y"])] == [{"LAYOUT@w": "source"}]
    assert len(layout_forks(match, graph.nodes["y"])) == 2


def test_the_audit_reads_a_rows_lane_from_the_regime_its_pins_spell():
    """A row that spells every precision gate and one that spells only the umbrella are the same lane; the other
    lane is not — a recorded regime must not fall out of the audit because the recorder spelled it in full."""
    from emmy.commands.eval import _lane

    umbrella = {"FAST_MATH": False}
    spelled = {"FAST_MATH": False, "FAST_EXP": False, "F16_MMA_F32_ACC": False, "FP8_MMA": False}
    assert _lane(spelled) == _lane(umbrella)
    assert _lane({"FAST_MATH": True}) != _lane(umbrella)
    assert _lane({"FAST_MATH": True, "FAST_EXP": True, "F16_MMA_F32_ACC": True, "FP8_MMA": True}) == _lane({"FAST_MATH": True})


def test_appended_serving_twins_join_a_working_golden_and_keep_its_rows(tmp_path):
    """``trace --serving-twins --append`` adds twins to an existing working golden: its rows stay as they were, a
    kernel it already holds is kept once, and only the new twin's kernels are added."""
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from emmy.compiler.pipeline.search.golden.working import write_trace_inventories

    path, ctx = tmp_path / "twins.json", Context.from_target((8, 9))
    write_trace_inventories({"gdn1": _linear(1)}, path, ctx=ctx)
    before = GoldenFile.load(path)
    with pytest.raises(FileExistsError):
        write_trace_inventories({"gdn16": _linear(16)}, path, ctx=ctx)
    added = write_trace_inventories({"gdn1": _linear(1), "gdn16": _linear(16)}, path, ctx=ctx, append=True).target_count
    after = GoldenFile.load(path)
    assert after.rows[: len(before.rows)] == before.rows
    assert added and len(after.kernels) == len(before.kernels) + added
