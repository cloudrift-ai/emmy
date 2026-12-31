"""Production classic scheduling obeys the independent-domain contract."""

from dataclasses import replace as dc_replace
from importlib import import_module
from types import SimpleNamespace

import pytest

from emmy.compiler.context import Context
from emmy.compiler.dtype import F16, F32
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.axis import Axis, Window
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import CastExpression, Var
from emmy.compiler.ir.schedule import Reduce, ScheduleContext, ScheduleRefused, Stage, Tile, Work
from emmy.compiler.ir.schedule import schedule as advance_schedule
from emmy.compiler.ir.schedule.catalog import coop_reduce_moves, fitted_columns, scalar_tile_moves
from emmy.compiler.ir.schedule.classic import (
    ClassicKernelSite,
    ClassicProblem,
    ClassicScheduleCodec,
    ClassicScheduleContext,
    ReductionSchedule,
)
from emmy.compiler.ir.schedule.classic import refusals as classic
from emmy.compiler.ir.schedule.classic.schedule import output_sweep_works, packed_works
from emmy.compiler.ir.stmt import Assign, Body, Loop, parse_body
from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
from emmy.compiler.pipeline.fork import iter_leaves
from emmy.compiler.pipeline.passes.tile._fromloop import fold_from_loop
from tests.compiler.helpers import compile_with_kernels, enumerate_classic_reference, requires_cuda, statements
from tests.compiler.terms import contraction, projection, reduction, slab

classic_forks = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").classic_forks


def _signature(codec, schedule) -> tuple[tuple[str, str], ...]:
    return tuple(codec.encode(schedule).items())


def _enumerate_context(context: ScheduleContext):
    for value in advance_schedule(context):
        if isinstance(value, ScheduleContext):
            yield from _enumerate_context(value)
        else:
            yield value


def _row(tile, pins) -> dict[str, str]:
    """Production's pin row: a kernel that consumed a split reads a REDUCE pin without its g<n> half."""
    consumed = tile.split_taken
    row = {}
    for family, pairs in (pins or {}).items():
        for key, value in pairs:
            row[key] = "/".join(part for part in value.split("/") if not part.startswith("g")) if consumed and family == "REDUCE" else value
    return row


def _offers(tile, target) -> ClassicProblem:
    """The problem whose sites hold the catalog: no row, no precision policy."""
    return ClassicProblem(tile, target)


def _plain(tile, target):
    """A context over the catalog the sites project, no row and no precision policy."""
    return ClassicScheduleContext(tile, target, _offers(tile, target))


def _context(tile, target, *, pins=None):
    """A context sourced the way production sources it: the pins as the row, the precision policy off."""
    problem = ClassicProblem(
        tile, target, row=_row(tile, pins), allow_f16_accumulate=False, allow_fp8=False, validate_pins=target.validate_pins
    )
    return ClassicScheduleContext(tile, target, problem)


def _reference(tile, target, *, pins=None):
    """Run Algorithm 1(c, p, t) under the same row as production."""
    return enumerate_classic_reference(_context(tile, target, pins=pins))


def _schedule_leaves(tile, name, target):
    """Expand the lazy traversal while retaining its typed schedule leaves."""
    return tuple(iter_leaves(classic_forks(tile, {}, target)))


def _pointwise() -> TileOp:
    """``y[n] = x[n] + x[n]`` — one projection site and no reduce axis: the read stays a statement of
    the cell, as the lift leaves it for a root nothing reduces over."""
    n = Axis("n", 8)
    root = projection(
        (),
        parse_body(
            """
            x = load x[n]
            y = add(x, x)
            """
        ),
        ("y",),
    )
    return TileOp(op=root, place=Placement(free=(n,)), axes=(n,))


def _sweep_tile(*sweeps: tuple[Axis, ...], own: tuple[str, ...] = (), serial: tuple = (), atomic: tuple[int, ...] = ()):
    specs = tuple(OutputSpec(parse_body(f"out{i}[] {'+=' if i in atomic else '='} v{i}")[0], sweep=sweep) for i, sweep in enumerate(sweeps))
    place = SimpleNamespace(serial=serial)
    return SimpleNamespace(family_sites={"TILE": (), "REDUCE": (0,)}, output_specs=specs, own_buffers=own, place=place)


def _sweep_work(*sweeps: tuple[Axis, ...]) -> set[str]:
    """Kernel-level WORK offers for serial reductions with the given output sweeps."""
    tile = _sweep_tile(*sweeps)
    return {work.spell() for work in ClassicKernelSite(SimpleNamespace(tile=tile))._sweep_widths()}


def test_disjoint_output_sweeps_offer_worker_widths() -> None:
    """Sibling output loops can share one lane width without sharing an axis."""
    assert "t128" in _sweep_work((Axis("n", 16),), (Axis("p", 32),))


def test_a_scalar_store_beside_a_sweep_keeps_the_widths() -> None:
    """Every lane runs the rest of the body, so a scalar sibling store writes one value from each: the widths stay."""
    assert "t128" in _sweep_work((Axis("n", 16),), ())


def test_an_atomic_store_with_no_sweep_takes_no_width() -> None:
    """An atomic store would add once a lane, so a kernel with one beside a sweep stays serial."""
    assert not output_sweep_works(_sweep_tile((Axis("n", 16),), (), atomic=(1,)))
    assert "t128" in {work.spell() for work in output_sweep_works(_sweep_tile((Axis("n", 16),), atomic=(0,)))}


def test_a_kernel_that_runs_its_states_keeps_the_widths_with_no_sweep() -> None:
    """In a kernel that runs its states itself inside one launch, every lane runs each round that stores and loads a
    buffer of its own, so a kernel whose stores have no sweep is offered the widths for the loops of a state's cells.
    A kernel that runs one launch a step has no such rounds."""
    widths = {work.spell() for work in output_sweep_works(_sweep_tile((), own=("out0",)))}
    assert "t128" in widths
    assert not output_sweep_works(_sweep_tile((), own=("out0",), serial=(Axis("t", 4),)))


@pytest.mark.parametrize("reduce", ["coop", "r2"])
def test_a_partitioned_reduce_suppresses_sweep_worker_widths(reduce) -> None:
    """A cooperating node's inventory must compose through the ordinary equality relation, and a register fold
    takes the binder's partitioned arm, which never reads a sweep width: ``t32`` and ``t8`` beside ``r2`` built
    one kernel on the H100."""
    tile = _sweep_tile((Axis("n", 16),), (Axis("p", 32),))
    choice = ReductionSchedule(Tile(), Reduce.parse(reduce, Work.parse("t128")))
    assert output_sweep_works(tile, (ReductionSchedule(Tile(), Reduce()),))
    assert not output_sweep_works(tile, (choice,))


def test_a_register_fold_spells_no_sweep_width() -> None:
    """RMSNorm stores its output over a sweep, which the binder spreads across ``WORK`` threads only on its
    unpartitioned arm. A register fold takes the partitioned arm, which reads no sweep width: ``t32`` and ``t8``
    beside ``r2`` built one kernel on the H100. The serial fold keeps its widths, and a cooperative fold its own."""
    from tests.compiler.passes.test_nested_tile_refusal import _lifted, _rms_norm  # noqa: PLC0415

    tile = _lifted(_rms_norm())
    leaves = [leaf.knobs for leaf in iter_leaves(classic_forks(tile, tile.knobs, Context.from_target((9, 0))))]
    works = {reduce: {leaf["WORK"] for leaf in leaves if leaf["REDUCE"] == reduce} for reduce in ("", "r2", "coop")}
    assert works["r2"] == {""}
    assert {"t32", "t128"} <= works[""]
    assert "t32" in works["coop"]


def _row_sum(k: Axis, n: Axis) -> TileOp:
    """``acc[n] = Σ_k x[k]`` — one reduction site over the kernel's ``k``."""
    (loop,) = parse_body(
        f"""
        for {k.name} in 0..{k.extent.expression}:
            xv = load x[k]
            acc <- add(acc, xv) over k
        """
    )
    root = fold_from_loop(loop)
    return TileOp(op=root, place=Placement(free=(n,)), axes=(n, k))


def _matmul(m: Axis, n: Axis, k: Axis, a=None, **fields) -> TileOp:
    """``acc[m, n] = Σ_k a[m, k] · b[k, n]`` — one contraction site; ``a`` may be a computed edge."""
    a = a if a is not None else slab("a_e", "a", "m", "k")
    root = contraction(k, a, (slab("b_e", "b", "k", "n"), "acc"))
    return TileOp(op=root, place=Placement(free=(m, n)), axes=(m, n, k), **fields)


def test_eight_output_lanes_are_offered_on_volta_and_lower_with_their_own_grid() -> None:
    from emmy.compiler.ir.kernel.ir import TreeHalve  # noqa: PLC0415
    from emmy.compiler.ir.schedule.classic import materialize_classic  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.lowering.kernel._factor import factorize  # noqa: PLC0415

    target = Context.from_target((7, 0))
    for spec, work, extent, expected in (
        ("coop-t/n8", "t512", 1024, (128, 64, 8)),
        ("coop-t/n8/v2", "t256", 512, (32, 32, 8)),
        ("coop-t", "t512", 1024, (32, 16, 32)),
    ):
        tile = _matmul(Axis("m", 1), Axis("n", extent), Axis("k", 2048))
        row = {"WORK": work, "REDUCE": spec}
        problem = ClassicProblem(tile, target, row=row, validate_pins=True)
        choices = list(advance_schedule(ClassicScheduleContext(tile, target, problem)))
        assert len(choices) == 1, (spec, choices)
        realized = materialize_classic(tile, knobs=row, target=target, schedule=choices[0])
        bound = factorize(realized, root=None)
        assert tuple(axis.extent.as_static() for axis in bound.axes[1:]) == expected
        (tree,) = [stmt for stmt in bound.body.iter() if isinstance(stmt, TreeHalve)]
        assert tree.inner == (Var("n_ln"), expected[-1])

    tile = _matmul(Axis("m", 1), Axis("n", 1024), Axis("k", 2048))
    for cap in ((8, 0), (12, 0)):
        assert not any(choice.coop_output_lanes == 8 for choice in classic._reduction_domain(tile, tile.op, Context.from_target(cap)))
    assert any(choice.coop_output_lanes == 8 for choice in classic._reduction_domain(tile, tile.op, target))


def _deferred_softmax_merge(count: int) -> TileOp:
    """Finished workspace states, including a ragged partition count, with one rounded output."""
    from emmy.compiler.ir.expression import Literal
    from emmy.compiler.ir.pure import Fold, Lambda
    from emmy.compiler.ir.pure.twist import SOFTMAX, Twist

    n = Axis("n", 8)
    k = Axis("k", count, window=Window(parent=Axis("split", count), partition=True))
    values = ("pm", "pd", "po")
    fold = Fold(
        operands=tuple(slab(value, "x", Literal(i, "int"), "k", "n") for i, value in enumerate(values)),
        lift=Lambda(("k", *values), parse_body(""), values),
        init=(ElementwiseImpl("maximum").identity, 0.0, 0.0),
        base=Lambda.componentwise(SOFTMAX.base, ("m", "d", "o")),
        twist=Twist(SOFTMAX, ()),
    )
    root = projection((fold,), parse_body("out = divide(o, d)"), ("out",))
    return TileOp(
        op=root,
        place=Placement(free=(n,)),
        axes=(n, k),
        inputs={"x": Tensor("x", (3, count, 8), F32)},
        outputs={"y": Tensor("y", (8,), F16)},
        output_specs=(OutputSpec(parse_body("y[n] = out")[0]),),
    )


def _deferred_merge_graph(tile):
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import InputOp

    graph = Graph()
    graph.add_node(InputOp(), [], tile.inputs["x"], node_id="x")
    graph.add_node(tile, ["x"], tile.outputs["y"], node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    return graph


def _partial_states():
    import numpy as np

    states = np.random.default_rng(4).normal(size=(3, 5, 8)).astype(np.float32)
    states[1] = np.abs(states[1]) + 1
    states[0, :, :2] = -np.inf
    states[1:, :, :2] = 0
    states[:, 0, 1] = (0, 1, 1.25)  # only one nonempty partition; several register chains stay empty
    with np.errstate(invalid="ignore", divide="ignore"):
        pivot = np.maximum(states[0].max(axis=0), ElementwiseImpl("maximum").identity)
        weights = np.exp(states[0] - pivot)
        expected = (states[2] * weights).sum(axis=0) / (states[1] * weights).sum(axis=0)
    return states, expected


@pytest.mark.parametrize("count", [5, 16])
@pytest.mark.parametrize(("reduce", "work"), [("", ""), ("r2", ""), ("r4", ""), ("coop-t", "t128")])
def test_deferred_states_offer_and_lower_the_requested_reduction(count, reduce, work):
    from emmy.compiler.ir.cuda import CudaOp
    from emmy.compiler.ir.tile.ops import merges_partition
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    tile = _deferred_softmax_merge(count)
    assert merges_partition(tile)
    graph = _deferred_merge_graph(tile)
    row = {"WORK": work, "REDUCE": reduce, "RASTER": "", "PLACE": "fuse"}
    with pinned_knobs(row):
        compiled, kernels = compile_with_kernels(graph, ctx=Context.from_target((8, 0)), db=None)
    (kernel,) = [node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    (body,) = kernels.values()
    assert kernel.knobs["REDUCE"] == reduce and kernel.knobs["WORK"] == work
    # The states are read and merged in f32; the one conversion is the result's, to the f16 output.
    conversions = [stmt for stmt in statements(body, Assign) if isinstance(stmt.value, CastExpression) and stmt.dtype == F16]
    assert len(conversions) == 1
    assert [tensor.dtype for tensor in body.inputs.values()] == [F32]


@pytest.mark.parametrize("reduce", ["r2", "r4"])
def test_deferred_register_partials_preserve_empty_states_and_the_uneven_tail(reduce):
    import numpy as np

    from emmy.compiler.ir.kernel import KernelOp
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
    from emmy.compiler.ir.schedule.classic import materialize_classic
    from emmy.compiler.pipeline.passes.lowering.kernel._factor import factorize

    tile = _deferred_softmax_merge(5)
    target = Context.from_target((8, 0))
    row = {"WORK": "", "REDUCE": reduce}
    problem = ClassicProblem(tile, target, row=row, validate_pins=True)
    (choice,) = advance_schedule(ClassicScheduleContext(tile, target, problem))
    realized = materialize_classic(tile, knobs=row, target=target, schedule=choice)
    bound = factorize(realized, root=None)
    assert bound.axes == tile.place.free
    # This serial Kernel IR uses only the shared scalar statements. Execute its actual strided
    # body through the host renderer; the Kernel IR assertion above checks the storage conversion.
    kernel = KernelOp(body=Body((Loop(bound.axes[0], bound.body),)), inputs=tile.inputs, outputs=tile.outputs)
    states, expected = _partial_states()
    actual = execute_loop_op_cpp(kernel, {"x": states}, {"y": (8,)})
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)


@requires_cuda
@pytest.mark.parametrize(("reduce", "work"), [("r2", ""), ("r4", ""), ("coop-t", "t128")])
def test_deferred_reduction_cuda_preserves_empty_states_and_the_uneven_tail(reduce, work):
    import numpy as np

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.cuda import CudaOp
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    backend = CudaBackend()
    row = {
        "PLACE": "fuse",
        "WORK": work,
        "REDUCE": reduce,
        "FAST_MATH": False,
        "FAST_EXP": False,
        "F16_MMA_F32_ACC": False,
        "FP8_MMA": False,
    }
    with pinned_knobs(row):
        compiled = backend.compile(_deferred_merge_graph(_deferred_softmax_merge(5)))
    (kernel,) = [node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    assert kernel.knobs["REDUCE"] == reduce and kernel.knobs["WORK"] == work
    states, expected = _partial_states()
    actual = backend.run(compiled, input_data={"x": states})[0].outputs["y"]
    assert actual.dtype == np.float16
    np.testing.assert_allclose(actual, expected.astype(np.float16), rtol=1e-3, atol=1e-3, equal_nan=True)


def test_production_enumeration_is_the_compatible_independent_product() -> None:
    tile = _pointwise()
    target = Context.from_target((12, 0))
    offers = _offers(tile, target)
    codec = ClassicScheduleCodec(_context(tile, target))

    reference = {_signature(codec, schedule) for schedule in _reference(tile, target)}
    leaves = _schedule_leaves(tile, "pointwise", target)

    assert {_signature(codec, leaf.schedule) for leaf in leaves} == reference
    # The per-cell form and every register strip dividing the 8-wide axis, ``f8`` included: a map's
    # strip ladder runs past the scalar-contraction one.
    assert {dict(row)["TILE"] for row in reference} == {"", "f2", "f4", "f8"}
    assert len(reference) == offers.bound == 4
    (materialized,) = leaves[0].expand()
    assert materialized.schedule == leaves[0].schedule
    assert materialized.place == tile.place.on_grid()


def test_a_complete_row_proves_its_singleton_by_selection_alone() -> None:
    tile = _row_sum(Axis("k", 64), Axis("n", 64))
    target = Context.from_target((12, 0))
    offers = _offers(tile, target)
    context = _plain(tile, target)
    codec = ClassicScheduleCodec(context)
    candidates = tuple(enumerate_classic_reference(context))
    wanted = candidates[-1]
    pins = {family: [] for family in ("WORK", "TILE", "REDUCE", "STAGE", "RASTER")}
    for key, value in codec.encode(wanted).items():
        pins[key.partition("@")[0]].append((key, value))
    c = _context(tile, target, pins={family: tuple(values) for family, values in pins.items()})

    site = tile.node_sites[0]
    assert len(candidates) > 1
    assert set(c.problem.node_site(site).nodes) <= set(offers.node_site(site).nodes)  # selects, never adds
    assert tuple(_enumerate_context(c)) == (wanted,)
    assert tuple(enumerate_classic_reference(c)) == (wanted,)


def test_a_swept_map_row_decodes_exactly_with_its_strip_bare() -> None:
    """A map whose store sweeps an axis offers the kernel-level worker widths beside its register
    strips, and its rows spell both (``WORK=t256,TILE=f2``). The strip never carries that inventory
    — it is the sweep's — so the exact decode of a complete row must parse the strip bare, as the
    catalog spells it; folding the WORK into it made every such row equal no enumerated leaf,
    which failed the release audit of the Gemma 4 golden on four QK-norm pieces."""
    m, n = Axis("m", 8), Axis("n", 256)
    root = projection(
        (),
        parse_body(
            """
            x = load x[m, n]
            y = add(x, x)
            """
        ),
        ("y",),
    )
    spec = OutputSpec(parse_body("out[m, n] = y")[0], sweep=(n,))
    tile = TileOp(op=root, place=Placement(free=(m,)), axes=(m, n), output_specs=(spec,))
    target = Context.from_target((12, 0))
    context = _plain(tile, target)
    codec = ClassicScheduleCodec(context)
    rows = {}
    for wanted in enumerate_classic_reference(context):
        row = codec.encode(wanted)
        rows[(row["WORK"], row["TILE"])] = wanted
        complete = {key: row.get(key, "") for key in codec.keys()}
        assert ClassicScheduleCodec(context.narrowed(complete, strict=True)).decode(complete) == wanted, row
    assert ("t256", "f2") in rows and len(rows) == 36


def test_reduction_enumeration_filters_the_independent_product_by_compatibility() -> None:
    tile = _row_sum(Axis("k", 2048), Axis("n", 512))
    target = Context.from_target((12, 0))
    offers = _offers(tile, target)
    context = _plain(tile, target)
    site = context.tile_op.node_sites[0]

    expected_reductions = {Reduce(), *coop_reduce_moves()}
    assert {choice.reduce for choice in offers.node_site(site).nodes if isinstance(choice, ReductionSchedule)} == expected_reductions
    reference = tuple(_reference(tile, target))
    leaves = _schedule_leaves(tile, "reduce", target)
    codec = ClassicScheduleCodec(_context(tile, target))

    assert {_signature(codec, leaf.schedule) for leaf in leaves} == {_signature(codec, schedule) for schedule in reference}
    # A warp-wide cooperative fold is offered once more on its packed inventory (several cells per CTA).
    packed = sum(len(packed_works(Work(kind="thread", units=(plan.coop, 1)))) for plan in coop_reduce_moves() if not plan.coop_transposed)
    assert len(reference) == len(expected_reductions) + packed
    assert offers.bound > len(reference)


def test_scalar_contraction_enumeration_is_the_compatible_independent_product(monkeypatch) -> None:
    m, n, k = Axis("m", 64), Axis("n", 64), Axis("k", 64)
    tile = _matmul(m, n, k)
    target = Context.from_target((12, 0))
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [])
    offers = _offers(tile, target)
    context = _plain(tile, target)
    site = context.tile_op.node_sites[0]

    choices = offers.node_site(site).nodes
    assert {choice.tile for choice in choices if isinstance(choice, ReductionSchedule) and choice.reduce == Reduce()} == set(
        scalar_tile_moves()
    )
    expected_reductions = {Reduce(), *coop_reduce_moves()}
    actual_reductions = {choice.reduce for choice in choices if isinstance(choice, ReductionSchedule) and not choice.tile.is_tiled}
    assert actual_reductions == expected_reductions

    reference = tuple(_reference(tile, target))
    leaves = _schedule_leaves(tile, "matmul", target)
    codec = ClassicScheduleCodec(_context(tile, target))
    assert {_signature(codec, leaf.schedule) for leaf in leaves} == {_signature(codec, schedule) for schedule in reference}
    assert offers.bound > len(reference)
    assert {choice.raster.spell() for choice in offers.kernel_site.kernels} == {"", "gm8"}
    assert all(schedule.kernel.raster.is_direct for schedule in reference if not schedule.nodes[site].tile.is_tiled)

    tiled = next(leaf for leaf in leaves if leaf.schedule.nodes[site].tile.is_tiled)
    materialized = tiled.expand()[0]
    assert materialized.materialization.tiles[site].choice == tiled.schedule.nodes[site].tile


def test_overwide_reduction_is_in_the_domain_before_c_restricts_it(monkeypatch) -> None:
    tile = _row_sum(Axis("k", 8), Axis("n", 8))
    target = Context.from_target((12, 0))
    overwide = Reduce.of(coop=128)
    monkeypatch.setattr(classic, "coop_reduce_moves", lambda **_: [overwide])
    offers = _offers(tile, target)
    c = _context(
        tile,
        target,
        pins={
            "WORK": (("WORK", "t128"),),
            "TILE": (("TILE", ""),),
            "REDUCE": (("REDUCE", "coop"),),
            "STAGE": (("STAGE", ""),),
            "RASTER": (("RASTER", ""),),
        },
    )
    assert any(choice.reduce == overwide for choice in offers.node_site(0).nodes)
    assert len(tuple(_enumerate_context(c))) == 1


def test_multi_channel_contraction_domain_is_per_cell_direct_and_warp_staged() -> None:
    m, n, k = Axis("m", 16), Axis("n", 16), Axis("k", 16)
    root = contraction(k, slab("a_e", "a", "m", "k"), (slab("b0_e", "b0", "k", "n"), "acc0"), (slab("b1_e", "b1", "k", "n"), "acc1"))
    tile = TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={name: Tensor(name, (16, 16), "f16") for name in ("a", "b0", "b1")},
        outputs={"out": Tensor("out", (16, 16), "f16")},
    )
    target = Context.from_target((12, 0))
    offers = _offers(tile, target)
    c = _plain(tile, target)
    compatible = []
    for pick in c.extensions():
        try:
            compatible.append(c.extend(pick))
        except ScheduleRefused:
            pass

    assert any(not choice.tile.is_tiled for choice in offers.node_site(0).nodes)
    assert any(choice.tile.is_warp for choice in offers.node_site(0).nodes)
    per_cell = [child for child in compatible if not child.schedule.nodes[0].tile.is_tiled]
    warp = [child for child in compatible if child.schedule.nodes[0].tile.is_warp]
    assert per_cell and all(choice.stage.is_direct for child in per_cell for choice in child.schedule.edges.values())
    # The gmem-direct mma leaf folds ONE B out of registers, so no warp choice of a multi-channel
    # node is direct. Staged it is ordinary, and the compute fill stays among its transports beside
    # whatever copy transports the card offers.
    warp_transports = {choice.stage.transport for child in warp for choice in child.schedule.edges.values()}
    assert warp and not any(choice.stage.is_direct for child in warp for choice in child.schedule.edges.values())
    assert "smem" in warp_transports


@pytest.mark.parametrize("n,work,fragment,legal", [(48, "w1x4", "f3x4", False), (48, "w1x2", "f3x1", True), (128, "w1x4", "f3x4", True)])
def test_materialized_multi_channel_fill_requires_complete_copied_n_chunks(n, work, fragment, legal) -> None:
    """A shared A and two copied B slabs obey the compute fill's vector-copy cover rule too."""
    m_axis, n_axis, k_axis = Axis("m", 64), Axis("n", n), Axis("k", 64)
    root = contraction(
        k_axis,
        slab("a_e", "a", "m", "k"),
        (slab("b0_e", "b0", "k", "n"), "acc0"),
        (slab("b1_e", "b1", "k", "n"), "acc1"),
    )
    tile = TileOp(
        op=root,
        place=Placement(free=(m_axis, n_axis)),
        axes=(m_axis, n_axis, k_axis),
        inputs={name: Tensor(name, shape, "bf16") for name, shape in (("a", (64, 64)), ("b0", (64, n)), ("b1", (64, n)))},
        outputs={"out": Tensor("out", (64, n), "f32")},
    )
    row = {"WORK": work, "TILE": f"mma_m16n8k16_bf16_f32/{fragment}/k4", "STAGE": "d1/smem", "REDUCE": "", "RASTER": ""}
    pins = {key: ((key, value),) for key, value in row.items()}
    context = _context(tile, Context.from_target((12, 0)), pins=pins)
    if legal:
        assert tuple(_enumerate_context(context))
    else:
        with pytest.raises(ValueError, match="STAGE pin .* does not resolve"):
            tuple(_enumerate_context(context))


def test_materialized_multi_channel_fill_clamps_transposed_b_rows() -> None:
    """K-contiguous B copies clamp whole N rows, even when N is narrower than a Volta tile."""
    m, n, k = Axis("m", 16), Axis("n", 8), Axis("k", 64)
    root = contraction(
        k,
        slab("a_e", "a", "m", "k"),
        *((slab(f"b{i}_e", f"b{i}", "n", "k"), f"acc{i}") for i in range(3)),
    )
    tile = TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={"a": Tensor("a", (16, 64), "f16"), **{f"b{i}": Tensor(f"b{i}", (8, 64), "f16") for i in range(3)}},
        outputs={f"out{i}": Tensor(f"out{i}", (16, 8), "f32") for i in range(3)},
    )
    row = {"WORK": "w1x1", "TILE": "mma_m8n8k4_f16_f32/f1x1/k8", "STAGE": "d2/smem", "REDUCE": "", "RASTER": ""}
    context = _context(tile, Context.from_target((7, 0)), pins={key: ((key, value),) for key, value in row.items()})
    assert tuple(_enumerate_context(context))


def test_a_packed_gate_up_edge_offers_a_scalar_register_tile() -> None:
    """Two channels streamed from ONE operand edge — a packed gate/up weight decoded by one lift —
    fold like two B edges. The scalar register tier reads both channels per register column,
    sharing A while retaining each product's independent accumulator."""
    m, n, k = Axis("m", 16), Axis("n", 16), Axis("k", 16)
    packed = projection(
        (),
        parse_body(
            """
            gate = load b0[k, n]
            up = load b1[k, n]
            """
        ),
        ("gate", "up"),
    )
    a = slab("a_e", "a", "m", "k")
    products = parse_body(
        """
        acc0__v = multiply(a_e, gate)
        acc1__v = multiply(a_e, up)
        """
    )
    root = reduction(k, (a, packed), products, ("acc0", "acc1"))
    assert len(root.operands) == 2 and len(root.bilinear_channels()) == 2
    tile = TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={name: Tensor(name, (16, 16), "f16") for name in ("a", "b0", "b1")},
        outputs={"out": Tensor("out", (16, 16), "f16")},
    )
    nodes = _offers(tile, Context.from_target((7, 0))).node_site(0).nodes
    assert any(choice.tile.is_tiled and not choice.tile.is_warp for choice in nodes)
    assert any(not choice.tile.is_tiled for choice in nodes)


def test_tensor_core_enumeration_is_the_compatible_independent_product(monkeypatch) -> None:
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    m, n, k = Axis("m", 128), Axis("n", 128), Axis("k", 132)
    tile = _matmul(
        m,
        n,
        k,
        inputs={"a": Tensor("a", (128, 132), "f16"), "b": Tensor("b", (132, 128), "f16")},
        outputs={"out": Tensor("out", (128, 128), "f16")},
    )
    target = Context.from_target((12, 0))
    warp = Tile.parse("mma_m16n8k16_f16_f32/f2x2/k2", Work.parse("w2x2"))
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [warp] if warp.atom.name in atoms else [])
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [])
    offers = _offers(tile, target)
    context = _plain(tile, target)
    site = context.tile_op.node_sites[0]

    warp_choices = tuple(choice for choice in offers.node_site(site).nodes if isinstance(choice, ReductionSchedule) and choice.tile.is_warp)
    assert warp_choices
    assert any(choice.work.kind == "warp" for choice in offers.kernel_site.kernels)

    reference = tuple(_reference(tile, target))
    leaves = _schedule_leaves(tile, "matmul", target)
    codec = ClassicScheduleCodec(_context(tile, target))
    assert {_signature(codec, leaf.schedule) for leaf in leaves} == {_signature(codec, schedule) for schedule in reference}
    assert offers.bound > len(reference)
    assert {choice.raster.spell() for choice in offers.kernel_site.kernels} == {"", "gm8"}
    assert all(schedule.kernel.raster.is_direct for schedule in reference if not schedule.nodes[site].tile.is_tiled)

    warp = next(leaf for leaf in leaves if leaf.schedule.nodes[site].tile.is_warp)
    assert warp.expand()[0].materialization.tiles[site].choice == warp.schedule.nodes[site].tile


def test_producer_band_is_a_restricted_kernel_domain_choice(monkeypatch) -> None:
    """Producer bands belong to the fixed kernel factor; edge compatibility admits only TMA."""
    m, n, k = Axis("m", 128), Axis("n", 128), Axis("k", 128)
    tile = _matmul(
        m,
        n,
        k,
        inputs={"a": Tensor("a", (128, 128), "f16"), "b": Tensor("b", (128, 128), "f16")},
        outputs={"out": Tensor("out", (128, 128), "f16")},
    )
    target = Context.from_target((12, 0))
    plan = Tile.parse("mma_m16n8k16_f16_f32/f2x2/k2", Work.parse("w2x2"))
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [plan] if plan.atom.name in atoms else [])
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [Stage.parse("d2/smem-tma")])
    offers = _offers(tile, target)

    works = {choice.work.spell() for choice in offers.kernel_site.kernels}
    assert {"w2x2", "w2x2+p1", "w2x2+p2"} <= works
    reference = tuple(_reference(tile, target))
    assert any(schedule.kernel.work.producer for schedule in reference)
    assert all(
        all(choice.stage.transport == "smem-tma" for choice in schedule.edges.values())
        for schedule in reference
        if schedule.kernel.work.producer
    )

    monkeypatch.setenv("EMMY_WORK", "w2x2+p1")
    monkeypatch.setenv("EMMY_TILE", plan.spell())
    monkeypatch.setenv("EMMY_REDUCE", "")
    monkeypatch.setenv("EMMY_STAGE", "d2/smem-tma")
    # A site reads the row it is given, never the environment: setting the pins leaves the catalog alone, and
    # only the row the schedule pass builds from them narrows what the sites offer.
    assert _offers(tile, target).kernel_site.kernels == offers.kernel_site.kernels
    leaves = _schedule_leaves(tile, "matmul", target)
    c = _context(
        tile,
        target,
        pins={
            "WORK": (("WORK", "w2x2+p1"),),
            "TILE": (("TILE", plan.spell()),),
            "REDUCE": (("REDUCE", ""),),
            "STAGE": (("STAGE", "d2/smem-tma"),),
        },
    )
    codec = ClassicScheduleCodec(c)
    restricted = tuple(enumerate_classic_reference(c))
    assert {_signature(codec, leaf.schedule) for leaf in leaves} == {_signature(codec, schedule) for schedule in restricted}
    assert restricted and all(schedule.kernel.work.spell() == "w2x2+p1" for schedule in restricted)
    assert leaves[0].expand()[0].workers.producer_warps == 1


def _warp_matmul(m: int, k: int):
    """A ``64``-column f16 matmul of ``m`` rows over ``k``, its warp tile pinned (one warp, one 16x16 cell, a 32-wide
    K chunk): the transport and the raster are left to the offer."""
    tile = _matmul(
        Axis("m", m),
        Axis("n", 64),
        Axis("k", k),
        inputs={"a": Tensor("a", (m, k), "f16"), "b": Tensor("b", (k, 64), "f16")},
        outputs={"out": Tensor("out", (m, 64), "f16")},
    )
    pins = {"WORK": (("WORK", "w1x1"),), "TILE": (("TILE", "mma_m16n8k16_f16_f32/f1x2/k2"),)}
    return tuple(_enumerate_context(_context(tile, Context.from_target((8, 9)), pins=pins)))


@pytest.mark.parametrize(("m", "grouped"), [(16, False), (64, True)])
def test_a_grouped_raster_needs_more_than_one_block_on_the_side_it_groups(m, grouped) -> None:
    """``gm8`` groups the M blocks of a two-sided block grid; a tile that spans M in one block has nothing to group,
    and its block decode renders the flat order."""
    rasters = {schedule.kernel.raster.spell() for schedule in _warp_matmul(m, 64)}
    assert rasters == ({"", "gm8"} if grouped else {""})


@pytest.mark.parametrize(("k", "depths"), [(32, {1}), (64, {1, 2}), (128, {1, 2, 3, 4})])
def test_a_ring_deeper_than_its_stream_is_offered_once(k, depths) -> None:
    """The staged K loop keeps ``min(depth, chunks)`` slots, one for a stream of fewer than two chunks, so a ring
    deeper than the stream is the ring as deep as the stream: on the A100 ``d3`` and ``d2`` built one kernel."""
    stages = {edge.stage for schedule in _warp_matmul(64, k) for edge in schedule.edges.values()}
    assert {stage.depth for stage in stages if stage.transport == "smem-async"} == depths


@pytest.mark.parametrize(
    ("blocks", "columns", "cores", "widths"),
    [
        (4, 1024, 188, (22,)),  # 512 x 8192 in blocks of 128 rows: 47 blocks a row, 188 in all, one pass
        (4, 1536, 188, (17, 11)),  # 12,288 columns: two passes, then three
        (8, 192, 188, (9,)),  # 512 x 3072 in blocks of 64 rows and 16 columns a register column
        (4, 1536, 132, (24,)),
        (4, 1024, 132, ()),  # 32 columns take one pass of 128 blocks, and nothing narrower leaves an SM less
        (4, 1024, 128, ()),
        (1, 8, 188, ()),
    ],
)
def test_a_fitted_width_leaves_the_busiest_core_less_than_every_wider_one(blocks, columns, cores, widths) -> None:
    assert fitted_columns(blocks, columns, cores) == widths

    def busiest(fn):
        return -(-blocks * -(-columns // fn) // cores) * fn

    assert all(busiest(fn) < busiest(wider) for fn in widths for wider in range(fn + 1, 33))


def test_a_warp_group_tile_grows_by_whole_instructions() -> None:
    assert fitted_columns(4, 1536, 132, step=8) == (24,)
    assert fitted_columns(4, 1024, 188, step=8) == (24,)


def test_the_catalog_offers_the_width_that_fills_the_card() -> None:
    """The width follows the output and the card: 176 columns on 188 SMs, none on 128, where 256 fill it. A row may name
    any width the budgets hold."""
    tile = _matmul(
        Axis("m", 512),
        Axis("n", 8192),
        Axis("k", 3072),
        inputs={"a": Tensor("a", (512, 3072), "f16"), "b": Tensor("b", (3072, 8192), "f16")},
        outputs={"out": Tensor("out", (512, 8192), "f16")},
    )

    def offered(cores: int) -> set[int]:
        plans = _offers(tile, dc_replace(Context.from_target((12, 0)), sm_count=cores)).node_site(tile.node_sites[0]).nodes
        return {plan.tile.reg_n for plan in plans if plan.tile.is_warp and (plan.tile.units, plan.tile.reg_m) == ((8, 1), 1)}

    assert offered(188) - offered(128) == {22}
    problem = ClassicProblem(tile, Context.from_target((12, 0)), row={"WORK": "w8x1", "TILE": "mma_m16n8k16_f16_f32/f1x21/k4"})
    assert {choice.tile.reg_n for choice in problem.node_site(tile.node_sites[0]).nodes} == {21}


def test_schedule_parameters_select_from_the_catalog_without_adding_a_member(monkeypatch) -> None:
    """An exact parameter selects one member of each factor it names and adds none; composition prunes the rest."""
    m, n, k = Axis("m", 128), Axis("n", 128), Axis("k", 128)
    tile = _matmul(
        m,
        n,
        k,
        inputs={"a": Tensor("a", (128, 128), "f16"), "b": Tensor("b", (128, 128), "f16")},
        outputs={"out": Tensor("out", (128, 128), "f16")},
    )
    pinned_plan = Tile.parse("mma_m16n8k16_f16_f32/f2x2/k2", Work.parse("w2x1"))
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(
        classic,
        "warp_tile_moves",
        lambda atoms: [pinned_plan] if pinned_plan.atom.name in atoms else [],
    )
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [])
    target = Context.from_target((12, 0))
    catalog = _offers(tile, target)
    site = tile.node_sites[0]
    monkeypatch.setenv("EMMY_WORK", "w2x1")
    monkeypatch.setenv("EMMY_TILE", "mma_m16n8k16_f16_f32/f2x2/k2")
    # A site reads the row it is given, never the environment: the catalog is the same once the pins are set, and
    # only the row the schedule pass builds from them narrows what the sites offer.
    assert _offers(tile, target).node_site(site).nodes == catalog.node_site(site).nodes

    c = _context(
        tile,
        target,
        pins={
            "WORK": (("WORK", "w2x1"),),
            "TILE": (("TILE", "mma_m16n8k16_f16_f32/f2x2/k2"),),
        },
    )
    codec = ClassicScheduleCodec(c)
    assert set(c.problem.node_site(site).nodes) <= set(catalog.node_site(site).nodes)  # selects, never adds
    assert set(c.problem.kernel_site.kernels) <= set(catalog.kernel_site.kernels)
    assert {pick.nodes[0].tile.spell() for pick in c.extensions()} == {"mma_m16n8k16_f16_f32/f2x2/k2"}
    schedules = tuple(_enumerate_context(c))
    assert {schedule.nodes[0].tile.spell() for schedule in schedules} == {"mma_m16n8k16_f16_f32/f2x2/k2"}
    assert {schedule.kernel.work.spell() for schedule in schedules} == {"w2x1"}
    reference = {_signature(codec, schedule) for schedule in enumerate_classic_reference(c)}
    leaves = _schedule_leaves(tile, "matmul", target)
    assert {_signature(codec, leaf.schedule) for leaf in leaves} == reference
    assert reference
    assert all(dict(row)["WORK"] == "w2x1" and dict(row)["TILE"] == "mma_m16n8k16_f16_f32/f2x2/k2" for row in reference)


def test_bare_kernel_parameter_applies_when_scoped_pin_targets_another_kernel() -> None:
    tile = _pointwise()
    target = Context.from_target((12, 0))
    pins = {family: () for family in ("WORK", "TILE", "REDUCE", "STAGE", "RASTER")}
    pins["WORK"] = (("WORK", "w1x1"),)
    pins["TILE"] = (("TILE@map.10/inner", "mma_m16n8k16_f16_f32/f2x2/k2"),)

    c = _context(tile, target, pins=pins)

    assert tuple(enumerate_classic_reference(c)) == ()


@pytest.mark.parametrize(
    "family,value,target",
    [
        ("REDUCE", "coop-t/n8/v2", (7, 0)),
        ("TILE", "wgmma_m64n64k16_f16_f32/f1x8/k4", (9, 0)),
    ],
)
def test_kernel_pin_without_work_keeps_the_matching_catalog_rows(monkeypatch, family, value, target) -> None:
    tile = _matmul(
        Axis("m", 64),
        Axis("n", 64),
        Axis("k", 64),
        inputs={name: Tensor(name, (64, 64), "f16") for name in ("a", "b")},
        outputs={"out": Tensor("out", (64, 64), "f16")},
    )
    monkeypatch.setenv(f"EMMY_{family}@{tile.name}", value)
    forks = classic_forks(tile, {}, Context.from_target(target), kernel_set=True)
    leaf = next(iter_leaves(forks), None)
    assert leaf is not None, "a partial kernel pin must find WORK in the catalog"
    assert leaf.row[family] == value
    assert leaf.row["WORK"]


def test_union_parameter_ignores_a_global_value_unsupported_by_this_kernel() -> None:
    """A graph-wide pin may target a sibling kernel in a union compile."""
    tile = _pointwise()
    target = dc_replace(Context.from_target((12, 0)), validate_pins=False)
    pins = {family: () for family in ("WORK", "TILE", "REDUCE", "STAGE", "RASTER")}
    pins["WORK"] = (("WORK", "w1x1"),)

    c = _context(tile, target, pins=pins)

    assert tuple(enumerate_classic_reference(c))


def test_a_cut_piece_keeps_its_catalog_when_published_pins_leave_it_no_row(monkeypatch) -> None:
    """A pin published to every piece of a cut takes where it fits. ``STAGE=d1/smem`` fits this piece's edge
    alone yet composes with none of its rows; the piece keeps its catalog instead of running unscheduled,
    while a kernel pin naming it still holds. A GEMM sweep's pins left two GDN pieces of a Qwen3.8 layer
    unscheduled this way on every row, and the recorded golden carried them as loops."""
    k = Axis("k", 64)
    root = contraction(k, slab("a_e", "a", "m", "k"), (slab("b_e", "b", "k", "n"), "acc"))
    tile = TileOp(op=root, place=Placement(free=(Axis("m", 64), Axis("n", 64))), axes=(Axis("m", 64), Axis("n", 64), k))
    target = Context.from_target((7, 0))
    monkeypatch.setenv("EMMY_STAGE", "d1/smem")
    assert tuple(iter_leaves(classic_forks(tile, {}, target, kernel_set=True, published=True)))
    with pytest.raises(ValueError, match="does not resolve"):  # a kernel of its own is held to the pin, loudly
        tuple(iter_leaves(classic_forks(tile, {}, target)))

    monkeypatch.setenv(f"EMMY_WORK@{tile.name}", "t16x16")
    leaves = tuple(iter_leaves(classic_forks(tile, {}, target, kernel_set=True)))
    assert leaves and {leaf.schedule.kernel.work.spell() for leaf in leaves} == {"t16x16"}


def test_schedule_restriction_snapshots_parameter_values() -> None:
    tile = _pointwise()
    target = Context.from_target((12, 0))
    pins = {family: () for family in ("WORK", "TILE", "REDUCE", "STAGE", "RASTER")}
    pins["WORK"] = (("WORK", ""),)
    c = _context(tile, target, pins=pins)
    expected = tuple(enumerate_classic_reference(c))

    pins["WORK"] = (("WORK", "t2"),)

    assert expected
    assert tuple(enumerate_classic_reference(c)) == expected


def test_schedule_restriction_drops_the_structural_split_stage_from_c() -> None:
    # A realized cross-CTA split: the term names ``k``; the kernel's axis table holds the slice
    # (half the parent's extent) and the partition receipt on its ``Window``.
    parent = Axis("k", 2048)
    tile = _row_sum(Axis("k", 1024, window=Window(parent=parent, partition=True)), Axis("n", 512))
    target = Context.from_target((12, 0))
    pins = {family: () for family in ("WORK", "TILE", "REDUCE", "STAGE", "RASTER")}
    pins["REDUCE"] = (("REDUCE", "g2k"),)
    c = _context(tile, target, pins=pins)
    schedules = tuple(enumerate_classic_reference(c))
    site = tile.node_sites[0]

    assert schedules
    assert all(schedule.nodes[site].reduce == Reduce() for schedule in schedules)


def test_staged_edges_are_independent_product_factors(monkeypatch) -> None:
    m, n, k = Axis("m", 64), Axis("n", 64), Axis("k", 64)
    tile = _matmul(
        m,
        n,
        k,
        inputs={"a": Tensor("a", (64, 64), "f32"), "b": Tensor("b", (64, 64), "f32")},
        outputs={"out": Tensor("out", (64, 64), "f32")},
    )
    target = Context.from_target((12, 0))
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [Stage.parse("d1/smem-async")])
    # The copy stage alone: the bf16 cell of a product of f32 operands stages through the compute fill instead.
    monkeypatch.setenv("EMMY_F32_AS_BF16_MMA", "0")
    offers = _offers(tile, target)
    context = _plain(tile, target)

    assert len(tile.edge_sites) == 2
    assert all({choice.stage.spell() for choice in site.edges} == {"", "d1/smem-async"} for site in offers.node_sites if site.edges)
    reference = tuple(_reference(tile, target))
    leaves = _schedule_leaves(tile, "matmul", target)
    codec = ClassicScheduleCodec(_context(tile, target))
    assert {_signature(codec, leaf.schedule) for leaf in leaves} == {_signature(codec, schedule) for schedule in reference}
    assert offers.bound > len(reference)
    assert all(len({choice.stage for choice in schedule.edges.values()}) == 1 for schedule in reference)

    staged = next(leaf for leaf in leaves if all(not choice.stage.is_direct for choice in leaf.schedule.edges.values()))
    materialized = staged.expand()[0]
    assert set(materialized.materialization.stages) == set(context.tile_op.edge_sites)
    assert all(stage.choice == staged.schedule.edges[edge].stage for edge, stage in materialized.materialization.stages.items())


def test_compute_fill_edges_remain_independent_product_factors(monkeypatch) -> None:
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    m, n, k = Axis("m", 64), Axis("n", 64), Axis("k", 64)
    computed_a = projection(
        (),
        parse_body(
            """
            score = load scores[m, k]
            prob = exp(score)
            """
        ),
    )
    tile = _matmul(
        m,
        n,
        k,
        a=computed_a,
        inputs={"scores": Tensor("scores", (64, 64), "f16"), "b": Tensor("b", (64, 64), "f16")},
        outputs={"out": Tensor("out", (64, 64), "f16")},
    )
    target = Context.from_target((12, 0))
    warp = Tile.parse("mma_m16n8k16_f16_f32/f1x1", Work.parse("w1x1"))
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [warp] if warp.atom.name in atoms else [])
    offers = _offers(tile, target)
    context = _plain(tile, target)
    site = context.tile_op.node_sites[0]

    # The computed A keeps the compute fill; on a TMA target its stored B may also ride box copies.
    fill = {"", "d1/smem", "d2/smem", "d1/smem-tma", "d1/smem-tma/p2", "d2/smem-tma", "d2/smem-tma/p2"}
    assert all({choice.stage.spell() for choice in site.edges} == fill for site in offers.node_sites if site.edges)
    # A card without TMA keeps the fill's cp.async ring only.
    no_tma = _offers(tile, Context.from_target((8, 0)))
    assert all({choice.stage.spell() for choice in site.edges} == {"", "d1/smem", "d2/smem"} for site in no_tma.node_sites if site.edges)
    reference = tuple(_reference(tile, target))
    leaves = _schedule_leaves(tile, "computed_a", target)
    codec = ClassicScheduleCodec(_context(tile, target))
    assert {_signature(codec, leaf.schedule) for leaf in leaves} == {_signature(codec, schedule) for schedule in reference}
    assert offers.bound > len(reference)
    warp_schedules = tuple(schedule for schedule in reference if schedule.nodes[site].tile.is_warp)
    assert warp_schedules
    assert {edge.stage.transport for schedule in warp_schedules for edge in schedule.edges.values()} == {"smem", "smem-tma"}
    # Beside a compute fill the box copies run as one group of the uniform K loop, so no producer
    # band is ever composed with them, although the kernel catalog offers bands.
    assert any(choice.work.producer for choice in offers.kernel_site.kernels)
    assert not any(schedule.kernel.work.producer for schedule in reference)


def test_computed_f16_tma_needs_a_stored_slab_to_copy(monkeypatch) -> None:
    """With both operands computed, every slab is the compute fill's and a TMA stage has nothing to
    copy: the catalog names it and the resolver declines it. So does the fill's ring, which has no
    copied slab to prefetch either, leaving the single-buffer fill."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    m, n, k = Axis("m", 64), Axis("n", 64), Axis("k", 64)

    def exp_of(name: str, *index: str):
        return projection(
            (),
            parse_body(
                f"""
                {name}_v = load {name}[{", ".join(index)}]
                {name}_e = exp({name}_v)
                """
            ),
        )

    tile = TileOp(
        op=contraction(k, exp_of("scores", "m", "k"), (exp_of("weights", "k", "n"), "acc")),
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={"scores": Tensor("scores", (64, 64), "f16"), "weights": Tensor("weights", (64, 64), "f16")},
        outputs={"out": Tensor("out", (64, 64), "f16")},
    )
    target = Context.from_target((12, 0))
    warp = Tile.parse("mma_m16n8k16_f16_f32/f1x1", Work.parse("w1x1"))
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [warp] if warp.atom.name in atoms else [])
    reference = tuple(_reference(tile, target))
    warp_schedules = [schedule for schedule in reference if any(node.tile.is_warp for node in schedule.nodes.values())]
    assert warp_schedules
    assert {edge.stage.spell() for schedule in warp_schedules for edge in schedule.edges.values()} == {"d1/smem"}


def _two_root_projection(m: Axis, n: Axis, body, results: tuple[str, ...], outputs: dict, specs: tuple) -> TileOp:
    """Two contraction roots with DISTINCT A operands under one projection — the NVFP4 gate/up shape
    where each channel reads its own quantized activation, spelled over ``body`` / ``results``."""
    k0, k1 = Axis("k0", 132), Axis("k1", 132)

    def channel(k: Axis, a: str, b: str, acc: str):
        return contraction(k, slab(f"{a}_e", a, "m", k.name), (slab(f"{b}_e", b, k.name, "n"), acc))

    root = projection((channel(k0, "a0", "b0", "acc0"), channel(k1, "a1", "b1", "acc1")), body, results)
    shapes = {"a0": (128, 132), "b0": (132, 128), "a1": (128, 132), "b1": (132, 128)}
    return TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, k0, k1),
        inputs={name: Tensor(name, shape, "f16") for name, shape in shapes.items()},
        outputs=outputs,
        output_specs=specs,
    )


def _tiled_root_sets(tile: TileOp, target, monkeypatch) -> set[tuple[int, ...]]:
    """Which root sites each enumerated row output-tiles, over a one-atom catalog."""
    plan = Tile.parse("mma_m16n8k16_f16_f32/f2x2/k2", Work.parse("w2x2"))
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [plan] if plan.atom.name in atoms else [])
    monkeypatch.setattr(classic, "stage_moves", lambda *, warp, ctx=None: [])
    roots = tuple(tile.node_id(edge) for edge in tile.op.operands)
    leaves = _schedule_leaves(tile, "gate_up", target)
    assert leaves
    return {tuple(site for site in roots if leaf.schedule.nodes[site].tile.is_tiled) for leaf in leaves}


def _cooperative_root_sets(tile: TileOp, target, monkeypatch) -> set[tuple[int, ...]]:
    """Which root sites each enumerated row partitions, over one cooperative reduction."""
    cooperative = Reduce.of(coop=4)
    monkeypatch.setattr(classic, "scalar_tile_moves", lambda: [Tile()])
    monkeypatch.setattr(classic, "warp_tile_moves", lambda atoms: [])
    monkeypatch.setattr(classic, "coop_reduce_moves", lambda **_: [cooperative])
    roots = tuple(tile.node_id(edge) for edge in tile.op.operands)
    leaves = _schedule_leaves(tile, "gate_up", target)
    assert leaves
    return {tuple(site for site in roots if leaf.schedule.nodes[site].reduce == cooperative) for leaf in leaves}


def test_shared_output_projection_refuses_fragment_atoms(monkeypatch) -> None:
    """One output reads both roots, so either fragment would have a serial reduction in its epilogue."""
    from emmy.compiler.ir.tile import OutputSpec

    m, n = Axis("m", 128), Axis("n", 128)
    tile = _two_root_projection(
        m,
        n,
        parse_body("v = multiply(acc0, acc1)"),
        ("v",),
        {"out": Tensor("out", (128, 128), "f16")},
        (OutputSpec(parse_body("out[m, n] = v")[0]),),
    )
    assert _tiled_root_sets(tile, Context.from_target((12, 0)), monkeypatch) == {()}


def test_shared_output_projection_offers_at_most_one_cooperative_root(monkeypatch) -> None:
    """A cooperative reduction selects the same kernel root as an output tile, so a projection
    that does not partition by root may not offer cooperative plans for two roots at once."""
    from emmy.compiler.ir.tile import OutputSpec

    m, n = Axis("m", 128), Axis("n", 128)
    tile = _two_root_projection(
        m,
        n,
        parse_body("v = multiply(acc0, acc1)"),
        ("v",),
        {"out": Tensor("out", (128, 128), "f16")},
        (OutputSpec(parse_body("out[m, n] = v")[0]),),
    )
    roots = tuple(tile.node_id(edge) for edge in tile.op.operands)
    assert _cooperative_root_sets(tile, Context.from_target((12, 0)), monkeypatch) == {(), (roots[0],), (roots[1],)}


def test_partitioned_projection_still_offers_both_roots_output_tiled(monkeypatch) -> None:
    """Each output reads its own accumulator: the projection partitions by root, the binder binds
    both output-tiled roots into one kernel, and the offer keeps that row."""
    from emmy.compiler.ir.tile import OutputSpec

    m, n = Axis("m", 128), Axis("n", 128)
    tile = _two_root_projection(
        m,
        n,
        parse_body(
            """
            v0 = copy(acc0)
            v1 = copy(acc1)
            """
        ),
        ("v0", "v1"),
        {"out0": Tensor("out0", (128, 128), "f16"), "out1": Tensor("out1", (128, 128), "f16")},
        tuple(OutputSpec(write) for write in parse_body("out0[m, n] = v0\nout1[m, n] = v1")),
    )
    roots = tuple(tile.node_id(edge) for edge in tile.op.operands)
    assert roots in _tiled_root_sets(tile, Context.from_target((12, 0)), monkeypatch)
    assert roots in _cooperative_root_sets(tile, Context.from_target((12, 0)), monkeypatch)


def test_fragment_domain_includes_the_reduction_in_a_sibling_projection():
    """A matmul result normalized by another reduction is not a straight-line fragment epilogue."""
    from tests.compiler.terms import reduction

    m, n, k, r = Axis("m", 32), Axis("n", 32), Axis("k", 64), Axis("r", 32)
    matmul = contraction(k, slab("av", "a", "m", "k"), (slab("bv", "b", "k", "n"), "acc"))
    statistic = reduction(r, (slab("xv", "x", "m", "r"),), parse_body("sum__v = multiply(xv, xv)"), ("sum",))
    scale = projection((statistic,), parse_body("scale = rsqrt(sum)"), ("scale",))
    root = projection((matmul, scale), parse_body("y = multiply(acc, scale)"), ("y",))
    tile = TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, k, r),
        inputs={name: Tensor(name, shape, "f16") for name, shape in {"a": (32, 64), "b": (64, 32), "x": (32, 32)}.items()},
        outputs={"out": Tensor("out", (32, 32), "f16")},
        output_specs=(OutputSpec(parse_body("out[m, n] = y")[0]),),
    )
    assert not classic._warp_atoms(tile, Context.from_target((8, 9)), matmul)


@pytest.mark.parametrize("heads", [1, 16])
def test_grouped_matvec_does_not_tile_two_axes_of_one_operand(heads):
    """A vector times per-head weights tiles a unit row and channels, never heads and channels."""
    head, channel, k = Axis("head", heads), Axis("channel", 128), Axis("k", 64)
    root = contraction(k, slab("xv", "x", "k"), (slab("wv", "w", "head", "channel", "k"), "acc"))
    tile = TileOp(
        op=root,
        place=Placement(free=(head, channel)),
        axes=(head, channel, k),
        inputs={"x": Tensor("x", (64,), "f16"), "w": Tensor("w", (heads, 128, 64), "f16")},
        outputs={"out": Tensor("out", (heads, 128), "f32")},
        output_specs=(OutputSpec(parse_body("out[head, channel] = acc")[0]),),
    )
    assert tile.contractions and tile.family_sites["TILE"]
    row, column = tile.grid_sched.mn_of(tile.op)
    assert row.extent.as_static() == 1 and column.name == "channel"
    assert heads == 1 or row.name != "head"


def test_two_output_tiled_roots_merge_into_one_grid_binding() -> None:
    """The binder merges two roots bound on one grid into a single kernel Tile holding both bodies."""
    from importlib import import_module

    from emmy.compiler.ir.kernel import Tile as KernelTile

    factor = import_module("emmy.compiler.pipeline.passes.lowering.kernel._factor")
    m = Axis("m", 8)
    merged = factor._merge_root_tiles(
        (KernelTile(axes=(m,), body=parse_body("v0 = copy(x)")), KernelTile(axes=(m,), body=parse_body("v1 = copy(y)")))
    )
    assert merged.axes == (m,)
    assert [stmt.defines() for stmt in merged.body] == [("v0",), ("v1",)]


def test_two_cards_in_one_process_read_their_own_offers() -> None:
    """The walk's memo keys a kernel's offers by the card: what one card offers is never what another reads, in either
    order and on a second ask."""
    from emmy.compiler.pipeline.passes.tile._row import kernel_offers
    from tests.compiler.helpers import case_target_tile

    tile = case_target_tile("matmul/f16-mma-f16acc-tma.json")
    blackwell, volta = Context.from_target((12, 0)), Context.from_target((7, 0))

    def stages(ctx):
        return {
            value
            for *_, offers in kernel_offers(tile, ctx)
            for key, values in offers.items()
            if key.startswith("STAGE")
            for value in values
        }

    first = stages(blackwell)
    assert any("tma" in value for value in first)
    assert not any("tma" in value for value in stages(volta))
    assert stages(blackwell) == first
