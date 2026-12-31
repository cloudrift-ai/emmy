"""The classic scheduling problem, sites, classification, and complete schedule contract."""

import json
import pickle
import random
from dataclasses import FrozenInstanceError, replace
from itertools import islice, permutations

import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.atom import ATOM_REGISTRY
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.pure import Fold
from emmy.compiler.ir.schedule import (
    PlacedTile,
    Placement,
    Raster,
    Reduce,
    ResolvedStage,
    Schedule,
    ScheduleContext,
    ScheduleRefused,
    Stage,
    Tile,
    Work,
)
from emmy.compiler.ir.schedule import (
    schedule as advance_schedule,
)
from emmy.compiler.ir.schedule.classic import (
    ClassicMaterialization,
    ClassicProblem,
    ClassicSchedule,
    ClassicScheduleCodec,
    ClassicScheduleContext,
    EdgeSchedule,
    KernelSchedule,
    ProjectionSchedule,
    ReductionSchedule,
    edge_site_spelling,
    node_id_spelling,
    parse_edge_site,
    parse_node_id,
)
from emmy.compiler.ir.schedule.classic.sites import _select
from emmy.compiler.ir.stmt import Body, parse_body
from emmy.compiler.ir.tile import OutputSpec, TileOp
from emmy.compiler.pipeline.fork import DeferredFork, iter_leaves, schedule_forks
from emmy.compiler.pipeline.passes.tile._fromloop import fold_from_loop
from tests.compiler.helpers import case_target_tile, classic_cartesian_schedules, enumerate_classic_reference, literal_classic_context
from tests.compiler.terms import contraction, projection, slab

_K = Axis("k", 8)


def _sum(name: str = "sum") -> Fold:
    """``name = Σ_k x[k]`` — lifted from its Loop IR, so the term is the compiler's own spelling."""
    (loop,) = parse_body(
        f"""
        for k in 0..8:
            x = load x[k]
            {name} <- add({name}, x) over k
        """
    )
    return fold_from_loop(loop)


def _store(write: str) -> OutputSpec:
    """An output spec over the write statement ``write`` spells."""
    return OutputSpec(parse_body(write)[0])


def _contraction() -> Fold:
    return contraction(_K, slab("a", "a", "m", "k"), (slab("b", "b", "k", "n"), "acc"))


def _problem(root: Fold, target=None) -> tuple[TileOp, object]:
    """The ``(tile, target)`` problem the schedule model tests compose over."""
    m, n = Axis("m", 8), Axis("n", 8)
    tile = TileOp(op=root, place=Placement(free=(m, n)), axes=(m, n, _K))
    return tile, Context.from_target((12, 0)) if target is None else target


def _leaf_nodes(tile: TileOp) -> dict:
    """The one schedule every zero-axis site takes — a slab is a site of its own, so a hand-built
    schedule covers it beside the reduce site it feeds."""
    return {site: ProjectionSchedule(Tile()) for site, view in enumerate(tile.views) if view.axis is None}


def _literal(problem: tuple[TileOp, object], factors: dict, **kwargs) -> ClassicScheduleContext:
    """A context over hand-written factors — see :func:`~tests.compiler.helpers.literal_classic_context`."""
    return literal_classic_context(*problem, **factors, **kwargs)


def _direct(context: ClassicScheduleContext) -> ClassicSchedule:
    nodes = {**_leaf_nodes(context.tile_op), **{site: ReductionSchedule(Tile(), Reduce()) for site in _reduce_sites(context.tile_op)}}
    return Schedule(
        kernel=KernelSchedule(work=Work(), raster=Raster()),
        nodes=nodes,
        edges={edge: EdgeSchedule(stage=Stage.direct()) for edge in context.tile_op.edge_sites},
    )


def _reduce_sites(tile: TileOp) -> tuple[int, ...]:
    return tuple(site for site, view in enumerate(tile.views) if view.axis is not None)


@pytest.mark.parametrize("free_order", list(permutations(("head", "row", "channel"))))
def test_contraction_tiles_the_contiguous_output_axis_across_grid_orders(free_order):
    from emmy.compiler.ir.schedule.classic.materialize import materialize_classic
    from emmy.compiler.ir.tile.ops import sched_of

    axes = {name: Axis(name, extent) for name, extent in (("head", 4), ("row", 64), ("channel", 256))}
    root = contraction(_K, slab("a", "a", "row", "k"), (slab("b", "b", "head", "channel", "k"), "acc"))
    tile = TileOp(
        op=root,
        place=Placement(free=tuple(axes[name] for name in free_order), grid=tuple(axes[name] for name in free_order), mapped=True),
        axes=(*axes.values(), _K),
        output_specs=(_store("out[head, row, channel] = acc"),),
        outputs={"out": Tensor("out", (4, 64, 256))},
    )
    assert {axis.name for axis in sched_of(tile).mn_of(tile.op)} == {"row", "channel"}
    target = Context.from_target((7, 0))
    context = ClassicScheduleContext(tile, target)
    direct = _direct(context)
    site = context.tile_op.node_sites[0]
    schedule = Schedule(
        KernelSchedule(Work.parse("t8x8"), Raster()),
        {**direct.nodes, site: ReductionSchedule(Tile(units=(8, 8)), Reduce())},
        direct.edges,
    )
    result = materialize_classic(tile, knobs=ClassicScheduleCodec(context).encode(schedule), target=target, schedule=schedule)
    assert result.outputs == tile.outputs
    assert {axis.name for axis in result.materialization.tiles[site].axes} == {"row", "channel"}
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (64, 8)), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (4, 256, 8)), node_id="b")
    graph.add_node(result, ["a", "b"], tile.outputs["out"], node_id="out")
    restored = Graph.from_dict(json.loads(json.dumps(graph.to_dict(), default=str))).nodes["out"].op
    assert restored.outputs == result.outputs
    assert restored.materialization == result.materialization


@pytest.mark.parametrize("free_order", list(permutations(("lane", "row", "channel"))))
def test_contraction_tiles_the_weight_column_a_direct_read_reaches_across_grid_orders(free_order):
    # The output runs ``lane`` fastest, the weight runs ``channel``: a weight read straight from gmem reaches its
    # fragment through ONE leading dimension, and with its reduction axis strided that is its own column, so the
    # tile's column is ``channel`` whatever order the grid and the output put the two in.
    from emmy.compiler.ir.tile.ops import sched_of

    axes = {name: Axis(name, extent) for name, extent in (("lane", 4), ("row", 64), ("channel", 256))}
    root = contraction(_K, slab("a", "a", "row", "k"), (slab("b", "b", "k", "channel + 256 * lane"), "acc"))
    tile = TileOp(
        op=root,
        place=Placement(free=tuple(axes[name] for name in free_order), grid=tuple(axes[name] for name in free_order), mapped=True),
        axes=(*axes.values(), _K),
        output_specs=(_store("out[row, channel, lane] = acc"),),
        inputs={"a": Tensor("a", (64, 8)), "b": Tensor("b", (8, 1024))},
        outputs={"out": Tensor("out", (64, 256, 4))},
    )
    assert [axis.name for axis in sched_of(tile).mn_of(tile.op)] == ["row", "channel"]


@pytest.mark.parametrize("free_order", list(permutations(range(3))))
@pytest.mark.parametrize("projected", [False, True])
def test_attention_score_tiles_its_consumers_row_across_grid_orders(free_order, projected):
    from emmy.compiler.ir.kernel.ir import MmaSyncPtx
    from emmy.compiler.ir.schedule.classic.materialize import materialize_classic
    from emmy.compiler.ir.tile.ops import sched_of
    from emmy.compiler.pipeline.passes.lowering.kernel._factor import factorize

    tile = case_target_tile("attention/sdpa-hd128-softmax-v-mma.json")
    if projected:
        tile = replace(
            tile,
            op=projection((tile.op,), f"f16 projected = copy({', '.join(tile.op.exposes)})"),
            output_specs=tuple(replace(spec, write=spec.write.replace(values=("projected",))) for spec in tile.output_specs),
        )
    _, row, channel = tile.place.free
    free = tuple(tile.place.free[index] for index in free_order)
    tile = replace(tile, place=Placement(free=free, grid=free, mapped=True))
    carrier = next(site.node for site in tile.sites if site.node.chunked())
    score = carrier.operands[0]
    geometry = sched_of(tile)
    assert geometry.mn_of(carrier) == (row, channel)
    assert geometry.mn_of(score) == (row, tile.axis_of(carrier.axis))

    target = Context.from_target((12, 0))
    context = ClassicScheduleContext(tile, target)
    assert "mma_m16n8k16_f16_f32" in ClassicProblem(tile, target).atoms_of(tile.node_id(carrier))
    codec = ClassicScheduleCodec(context)
    knobs = codec.encode(_direct(context))
    knobs["WORK"] = "w4x1"
    # The chunk tier stages the score's operands through the carrier's transport: the score takes none, and its chunk
    # covers the score's whole contraction, which therefore spells no K chunk of its own.
    for node, tile_value, stage in ((carrier, "f1x16/k4", "d2/smem-async"), (score, "f1x8", "")):
        path = geometry.site_of(node).path
        knobs[f"TILE@{path}"] = f"mma_m16n8k16_f16_f32/{tile_value}"
        knobs[f"STAGE@{path}"] = stage
    schedule = codec.decode(knobs)
    scheduled = materialize_classic(tile, knobs=knobs, target=target, schedule=schedule)
    body = Body((factorize(scheduled, None),))
    assert list(body.iter_of_type(MmaSyncPtx))


def test_attention_statistic_projection_has_no_expectation_fragment() -> None:
    tile = case_target_tile("attention/sdpa-hd128-softmax-v-mma.json")
    carrier = next(site.node for site in tile.sites if site.node.chunked())
    tile = replace(
        tile,
        op=projection((carrier,), f"f16 statistic = copy({carrier.exposes[1]})"),
        output_specs=tuple(replace(spec, write=spec.write.replace(values=("statistic",))) for spec in tile.output_specs),
    )
    assert not ClassicProblem(tile, Context.from_target((12, 0))).atoms_of(tile.node_id(carrier))


def test_shared_node_has_one_site_and_each_use_has_an_edge() -> None:
    shared = _sum()
    left = projection((shared,), "left = add(sum, sum)", ("left",))
    right = projection((shared,), "right = add(sum, sum)", ("right",))
    root = projection((left, right), (), ("left", "right"))
    inventory = TileOp(op=root, axes=(_K,))

    assert len(inventory.sites) == 4  # root, left, right, the shared sum — the slab it reads is no site
    assert inventory.node_id(shared) == inventory.node_id(shared)  # one site, however many uses
    uses = tuple(edge for edge in inventory.edge_sites if inventory.sites[edge[0]].node.operands[edge[1]] is shared)
    assert uses == ((inventory.node_id(left), 0), (inventory.node_id(right), 0))


def test_classification_binds_contraction_roles_to_consumer_operands() -> None:
    """A site's classification is the term itself: its bilinear reading names the pair, and the
    roles are the consumer's operand positions — A at ``operands[0]``, the channel's B after it."""
    inventory = TileOp(op=_contraction(), axes=(_K,))

    view = inventory.views[0]
    assert view.as_contraction() is not None and view.axis == "k"
    a, b = (edge.as_slab().load.input for edge in view.operands)
    assert (a, b) == ("a", "b") and inventory.edge_sites == ((0, 0), (0, 1))
    assert inventory.node_sites == (0,)  # the two slabs carry no schedule of their own: no sites


def test_classification_does_not_read_the_target() -> None:
    root = projection(
        (),
        """
        x = load x[n]
        y = add(x, x)
        """,
    )
    assert root.axis is None and root.as_contraction() is None
    assert TileOp(op=root, axes=(Axis("n", 8),)).views == (root,)


def test_context_requires_complete_node_and_edge_coverage() -> None:
    context = ClassicScheduleContext(*_problem(_contraction()))
    complete = _direct(context)
    assert context.extend(complete).schedule == complete

    missing_node = Schedule(complete.kernel, {}, complete.edges)
    with pytest.raises(ScheduleRefused, match="missing node choice"):
        context.extend(missing_node)

    missing_edge = Schedule(complete.kernel, complete.nodes, {})
    with pytest.raises(ScheduleRefused, match="missing edge choice"):
        context.extend(missing_edge)


def test_context_rejects_a_node_schedule_from_the_wrong_sum_arm() -> None:
    context = ClassicScheduleContext(*_problem(_sum()))
    schedule = _direct(context)
    site = context.tile_op.node_sites[0]
    wrong = Schedule(schedule.kernel, {**schedule.nodes, site: ProjectionSchedule(Tile())}, schedule.edges)

    with pytest.raises(ScheduleRefused, match="reduction site requires a reduction schedule"):
        context.extend(wrong)


def test_context_owns_worker_and_transport_compatibility() -> None:
    context = ClassicScheduleContext(*_problem(_contraction()))
    direct = _direct(context)
    site = context.tile_op.node_sites[0]

    wrong_work = Schedule(KernelSchedule(Work.parse("t2"), Raster()), direct.nodes, direct.edges)
    with pytest.raises(ScheduleRefused, match="kernel WORK does not realize the node choices"):
        context.extend(wrong_work)

    tiled = Tile(units=(1, 2))
    edges = dict(direct.edges)
    edges[context.tile_op.edge_sites[0]] = EdgeSchedule(Stage())
    mixed_transport = Schedule(
        KernelSchedule(Work.parse("t2"), Raster()),
        {**direct.nodes, site: ReductionSchedule(tiled, Reduce())},
        edges,
    )
    with pytest.raises(ScheduleRefused, match="one contraction currently requires one transport choice across its operands"):
        context.extend(mixed_transport)


def test_independent_nodes_compose_only_at_matching_physical_axis_geometry() -> None:
    """Algebraically reversed axes compose only when their physical widths still agree."""
    m, n = Axis("m", 8), Axis("n", 8)
    k1, k2 = Axis("k1", 8), Axis("k2", 8)
    first = contraction(k1, slab("a1", "a1", "m", "k1"), (slab("b1", "b1", "k1", "n"), "left"))
    second = contraction(k2, slab("a2", "a2", "n", "k2"), (slab("b2", "b2", "k2", "m"), "right"))
    root = projection((first, second), (), ("left", "right"))
    # Each store reads its own root, so the projection partitions by root and both may be tiled.
    stores = tuple(_store(f"{name}[m, n] = {name}") for name in ("left", "right"))
    problem = (TileOp(op=root, place=Placement(free=(m, n)), axes=(m, n, k1, k2), output_specs=stores), Context.from_target((12, 0)))

    def pick(context, node, choice):
        site = context.site(node)
        return Schedule(
            None,
            {site: choice},
            {edge: EdgeSchedule(Stage.direct()) for edge in context.incident_edges(site)},
        )

    def contract(context, node, choice):
        """Pick ``node``'s reduction — its slabs are no sites, so nothing else is left to pick under it."""
        return context.extend(pick(context, node, choice))

    context = ClassicScheduleContext(*problem)
    context = context.extend(pick(context, root, ProjectionSchedule(Tile())))
    context = contract(context, first, ReductionSchedule(Tile(regs=(1, 2)), Reduce()))
    assert contract(context, second, ReductionSchedule(Tile(regs=(2, 1)), Reduce()))
    with pytest.raises(ScheduleRefused, match="pick disagrees on physical-axis geometry"):
        context.extend(pick(context, second, ReductionSchedule(Tile(regs=(1, 2)), Reduce())))


def _finite_factors(problem: tuple[TileOp, object]) -> dict:
    """Three hand-written factors spanning 24 schedules — a space small enough to check by hand."""
    tile = ClassicScheduleContext(*problem).tile_op
    site = tile.node_sites[0]
    direct_node = ReductionSchedule(Tile(), Reduce())
    tiled_node = ReductionSchedule(Tile(units=(1, 2)), Reduce())
    return {
        "kernel": (
            KernelSchedule(Work(), Raster()),
            KernelSchedule(Work.parse("t2"), Raster()),
            KernelSchedule(Work.parse("t2"), Raster("m", 8)),
        ),
        "nodes": {site: (direct_node, tiled_node), **{leaf: (choice,) for leaf, choice in _leaf_nodes(tile).items()}},
        "edges": {edge: (EdgeSchedule(Stage.direct()), EdgeSchedule(Stage())) for edge in tile.edge_sites},
    }


def _schedule_signature(schedule: ClassicSchedule) -> tuple:
    return schedule.kernel, tuple(sorted(schedule.nodes.items())), tuple(sorted(schedule.edges.items()))


def _enumerate_context(context: ScheduleContext):
    for value in advance_schedule(context):
        if isinstance(value, ScheduleContext):
            yield from _enumerate_context(value)
        else:
            yield value


def test_site_factors_do_not_depend_on_the_prefix() -> None:
    """A site's options are a function of the problem and its row alone, never of what another site has been
    given: that independence is what makes the enumeration the compatible subset of ONE product, rather than a
    walk whose space depends on where it has been."""
    problem = _problem(_contraction())
    offers = ClassicProblem(*problem)
    context = ClassicScheduleContext(*problem, offers)
    last = context.tile_op.node_sites[-1]
    before = offers.node_site(last).nodes

    advanced = context.extend(next(iter(context.extensions())))

    assert advanced.problem is offers
    assert advanced.problem.node_site(last).nodes == before


def test_a_draw_derives_the_supports_it_touches_and_never_a_site() -> None:
    """A random descent costs the picks it tries: the step draws a node choice among those the site admits
    under the prefix's relation, then a transport among that choice's supports, so supports are derived for the
    choices the draw touched and for no other. The walk reads the same per-choice supports, so the two agree."""
    problem = _problem(_contraction())
    offers = ClassicProblem(*problem)
    site = max(offers.node_sites, key=lambda candidate: len(candidate.nodes))
    order = (site.id, *(other for other in offers.tile.node_sites if other != site.id))
    context = ClassicScheduleContext(*problem, offers, order=order)
    assert len(site.choices) > 4

    stepped = context.random_step(random.Random(0))

    assert stepped is not None and stepped.schedule.nodes[site.id] in site.node_set
    pick = Schedule(None, {site.id: stepped.schedule.nodes[site.id]}, dict(stepped.schedule.edges))
    derived = [choice for choice in site.choices if "supports" in choice.__dict__]
    assert 0 < len(derived) < len(site.choices)
    walked = {_schedule_signature(extension) for extension in context.extensions()}
    assert _schedule_signature(pick) in walked
    assert all("supports" in choice.__dict__ for choice in site.compatible(context._site_relation(site.id)))


def test_a_narrowed_problem_resolves_no_support_its_root_resolved(monkeypatch) -> None:
    """A support reads the tile and the card, never the row, so a problem narrowed to a row reads the supports its
    root resolved: a draw narrows one root to every golden row of the card and resolves each support once."""
    from emmy.compiler.ir.schedule.classic import sites  # noqa: PLC0415

    calls = []
    resolve = sites.local_support
    monkeypatch.setattr(sites, "local_support", lambda *args, **kwargs: calls.append(args) or resolve(*args, **kwargs))
    root = ClassicProblem(*_problem(_contraction()))
    supports = [choice.supports for site in root.node_sites for choice in site.choices]
    resolved = len(calls)

    narrowed = root.with_row({"RASTER": ""})

    assert resolved and [choice.supports for site in narrowed.node_sites for choice in site.choices] == supports
    assert len(calls) == resolved


def test_a_composed_draw_is_the_extended_pick() -> None:
    """``random_step`` composes a drawn node support without ``extend``'s re-check, so every step it takes must be
    one ``extend`` accepts and composes to the same context, down to a complete schedule."""
    problem = _problem(_contraction())
    offers = ClassicProblem(*problem)
    for seed in range(8):
        rng = random.Random(seed)
        context = ClassicScheduleContext(*problem, offers)
        while context is not None and context.schedule.kernel is None:
            stepped = context.random_step(rng)
            if stepped is not None and stepped.schedule.kernel is None:
                site = context.next_site
                edges = {edge: stepped.schedule.edges[edge] for edge in context.incident_edges(site)}
                extended = context.extend(Schedule(None, {site: stepped.schedule.nodes[site]}, edges))
                assert stepped.schedule == extended.schedule
                assert (stepped.position, stepped._relation) == (extended.position, extended._relation)
            context = stepped


def test_a_choice_claims_only_what_every_support_of_it_claims() -> None:
    """The tile-level filter is sound. A choice's inventory and axis claims are each of its supports' own, and its
    seam claims are a subset of each support's — a support adds its transport's K slab at an ordinary seam and
    nothing else — so a choice the relation refuses has no support the relation admits, and the lazy frontier at a
    site under a prefix is the brute-force filter of every support through the full rule. Checked on attention,
    whose carrier's chunk need and score's offer are the seam claims that matter."""
    tile = case_target_tile("attention/sdpa-hd128-causal-mask-mma.json")
    target = Context.from_target((12, 0))
    offers = ClassicProblem(tile, target)
    seams = 0
    for site in offers.node_sites:
        for choice in site.choices[::7]:
            seams += bool(choice.fragments)
            for support in choice.supports:
                assert (support.work, support.axes) == (choice.work, choice.axes)
                assert set(choice.fragments) <= set(support.fragments)
    assert seams

    for seed in range(16):  # a prefix that claimed an inventory, with a site still to decide
        advanced = ClassicScheduleContext(tile, target, offers)
        while advanced.work is None and not advanced.nodes_complete:
            advanced = advanced.random_step(random.Random(seed))
        if advanced.work is not None and not advanced.nodes_complete:
            break
    site = offers.node_site(advanced.next_site)
    relation = advanced._site_relation(site.id)
    sampled = site.choices[::4]
    brute = {id(support) for choice in sampled for support in choice.supports if site.refusal(support, relation) is None}
    nodes = {choice.node for choice in sampled}
    assert {id(support) for support in site.frontier(relation) if support.node in nodes} == brute


def test_context_indexes_finite_domain_membership(monkeypatch) -> None:
    problem = _problem(_contraction())
    factors = _finite_factors(problem)
    many_kernel_choices = tuple(KernelSchedule(Work(kind="thread", units=(width, 1)), Raster()) for width in range(1, 65)) + (
        KernelSchedule(Work(), Raster()),
    )
    context = _literal(problem, {**factors, "kernel": many_kernel_choices})
    equals = KernelSchedule.__eq__
    calls = 0

    def counted(left, right):
        nonlocal calls
        calls += 1
        return equals(left, right)

    monkeypatch.setattr(KernelSchedule, "__eq__", counted)

    direct = _direct(context)
    assert context.extend(direct).schedule == direct
    assert calls <= 2


def test_reference_is_the_compatible_cartesian_subset() -> None:
    problem = _problem(_contraction())
    factors = _finite_factors(problem)

    context = _literal(problem, factors)
    schedules = list(classic_cartesian_schedules(context))

    assert {_schedule_signature(schedule) for schedule, verdict in schedules if verdict} == {
        _schedule_signature(schedule) for schedule in enumerate_classic_reference(context)
    }
    assert len(schedules) == context.problem.bound == 24


def test_every_lazy_traversal_equals_the_cartesian_reference() -> None:
    problem = _problem(_contraction())
    factors = _finite_factors(problem)
    context = _literal(problem, factors)
    reference = {_schedule_signature(schedule) for schedule in enumerate_classic_reference(context)}

    for traversal in permutations(context.tile_op.node_sites):
        reordered = _literal(problem, factors, order=traversal)
        assert {_schedule_signature(schedule) for schedule in _enumerate_context(reordered)} == reference


def test_every_lazy_traversal_equals_algorithm_one_under_pinned_c() -> None:
    problem = _problem(_contraction())
    factors = _finite_factors(problem)
    context = _literal(problem, factors, row={"RASTER": ""})
    reference = {_schedule_signature(schedule) for schedule in enumerate_classic_reference(context)}

    for traversal in permutations(context.tile_op.node_sites):
        actual = _enumerate_context(_literal(problem, factors, order=traversal, row={"RASTER": ""}))
        assert {_schedule_signature(schedule) for schedule in actual} == reference


def test_extend_accepts_a_complete_schedule_at_the_root_or_matching_prefix() -> None:
    problem = _problem(_contraction())
    factors = _finite_factors(problem)
    context = _literal(problem, factors)
    wanted = next(enumerate_classic_reference(context))

    assert context.extend(wanted).schedule == wanted

    prefix = context.extend(
        next(pick for pick in context.extensions() if pick.nodes == {0: wanted.nodes[0]} and pick.edges == wanted.edges)
    )
    assert prefix.extend(wanted).schedule == wanted


def test_context_rejects_incomplete_or_duplicate_composition_orders() -> None:
    problem = _problem(_sum())
    site = ClassicScheduleContext(*problem).tile_op.node_sites[0]

    with pytest.raises(ValueError, match="exactly once"):
        ClassicScheduleContext(*problem, order=(site, site))


def test_a_hand_pinned_tile_bypasses_the_precision_policy_and_a_followed_row_does_not() -> None:
    """The precision policy filters the CATALOG: with f16 accumulation disallowed the site offers no
    f16-accumulate atom. A hand pin naming such a tile is an authored choice and the site offers exactly
    it. A row the compile FOLLOWS — measured evidence, a golden row's replay — is not: the standard lane
    of the Gemma 4 serving golden carried FP16-accumulate rows, and a strict boot deployed them as if
    the user had pinned the fast-math tile."""
    root = _contraction()
    m, n = Axis("m", 8), Axis("n", 8)
    source = TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, Axis("k", 16)),
        inputs={"a": Tensor("a", (8, 16), "f16"), "b": Tensor("b", (16, 8), "f16")},
        outputs={"out": Tensor("out", (8, 8), "f16")},
    )
    target = Context.from_target((12, 0))
    site = source.node_sites[0]
    tile = Tile(atom=ATOM_REGISTRY["mma_m16n8k16_f16_f16"], units=(1, 4), regs=(2, 2))
    row = {"WORK": "w1x4", "TILE": tile.spell()}

    policy_only = ClassicProblem(source, target, allow_f16_accumulate=False)
    offered = policy_only.node_site(site).nodes
    assert offered and all(not (choice.tile.is_warp and choice.tile.atom.operand_dtype("c").nbytes == 2) for choice in offered)

    pinned = ClassicProblem(source, target, row=row, allow_f16_accumulate=False)
    assert [choice.tile for choice in pinned.node_site(site).nodes] == [tile]
    schedule = next(iter(_enumerate_context(ClassicScheduleContext(source, target, pinned))))
    assert schedule.nodes[site].tile == tile

    assert policy_only.with_row(row, strict=True).node_site(site).nodes == ()
    assert all(choice.tile != tile for choice in policy_only.with_row(row).node_site(site).nodes)


def test_a_tile_pin_naming_a_site_the_site_does_not_offer_is_an_error() -> None:
    """A pin naming a site (``TILE@<route>``) and a tile the site does not offer raises at once with the site's reason,
    instead of emptying the site and leaving the walk to find no schedule after every prefix of the others. A bare
    ``TILE`` names no site: it reaches every kernel, and one that cannot take it empties its site. A row the compile
    follows keeps the quiet reading too."""
    from emmy.compiler.ir.tile.ops import sched_of

    target = Context.from_target((12, 0))
    tf32 = Tile(atom=ATOM_REGISTRY["mma_m16n8k8_tf32_f32"], units=(1, 4), regs=(2, 2)).spell()

    attention = case_target_tile("attention/sdpa-hd128-softmax-v-mma.json")
    carrier = next(site.node for site in attention.sites if site.node.chunked())
    row = {"WORK": "w1x4", f"TILE@{sched_of(attention).site_of(carrier).path}": tf32}
    with pytest.raises(ValueError, match="TILE pin TILE@.* is not offered at this site: atom mma_m16n8k8_tf32_f32 is not offered"):
        next(iter(_enumerate_context(ClassicScheduleContext(attention, target, ClassicProblem(attention, target, row=row)))))
    assert ClassicProblem(attention, target).with_row(row, strict=True).node_site(attention.node_id(carrier)).nodes == ()

    m, n = Axis("m", 8), Axis("n", 8)
    source = TileOp(
        op=_contraction(),
        place=Placement(free=(m, n)),
        axes=(m, n, Axis("k", 16)),
        inputs={"a": Tensor("a", (8, 16), "f16"), "b": Tensor("b", (16, 8), "f16")},
        outputs={"out": Tensor("out", (8, 8), "f16")},
    )
    bare = {"WORK": "w1x4", "TILE": tf32}
    assert not list(_enumerate_context(ClassicScheduleContext(source, target, ClassicProblem(source, target, row=bare))))


def test_a_row_narrows_within_a_pin_and_never_lifts_it() -> None:
    """An evidence descent installs a recorded row over the problem the environment pinned. The pin is a
    restriction the row narrows within: where the two disagree the site keeps the pin's value, so no leaf
    equals the record and the caller re-decides. It used to take the record's — measured while
    hand-recording a fast-math row beside a standard receipt of the same kernel, where ``EMMY_KNOBS`` named
    the f16-accumulate tile and the compile deployed the receipt's f32-accumulate one."""
    root = _contraction()
    m, n = Axis("m", 8), Axis("n", 8)
    source = TileOp(
        op=root,
        place=Placement(free=(m, n)),
        axes=(m, n, Axis("k", 16)),
        inputs={"a": Tensor("a", (8, 16), "f16"), "b": Tensor("b", (16, 8), "f16")},
        outputs={"out": Tensor("out", (8, 8), "f16")},
    )
    target = Context.from_target((12, 0))
    site = source.node_sites[0]
    pinned = Tile(atom=ATOM_REGISTRY["mma_m16n8k16_f16_f16"], units=(1, 4), regs=(2, 2))
    recorded = Tile(atom=ATOM_REGISTRY["mma_m16n8k16_f16_f32"], units=(1, 4), regs=(2, 2))

    problem = ClassicProblem(source, target, row={"WORK": "w1x4", "TILE": pinned.spell()}, allow_f16_accumulate=True)
    narrowed = problem.with_row({"WORK": "w1x4", "TILE": recorded.spell()})
    assert [choice.tile for choice in narrowed.node_site(site).nodes] == [pinned]


def test_strict_row_does_not_make_inherited_peer_pins_strict() -> None:
    problem = ClassicProblem(*_problem(_contraction()), validate_pins=False)
    tolerated = problem.with_row({"WORK": "not-a-work"})

    assert tolerated.kernel_site.kernels
    assert not problem.with_row({"WORK": "not-a-work"}, strict=True).kernel_site.kernels
    assert tolerated.with_row({"RASTER": ""}, strict=True).kernel_site.kernels


def test_narrowing_row_cannot_override_existing_hand_pins() -> None:
    problem = ClassicProblem(*_problem(_contraction()), row={"WORK": "t16x8", "RASTER": ""})

    narrowed = problem.with_row({"WORK": "t32x8", "RASTER": "gn2", "TILE": "f4x6"})

    assert narrowed.row == {"WORK": "t16x8", "RASTER": "", "TILE": "f4x6"}


def test_exact_row_rejects_before_walking_a_catalog() -> None:
    def unavailable():
        raise AssertionError("an exact complete row must not fall back to its catalog")
        yield "unused"

    def parse(_value):
        return None

    def allowed(_value):
        return False

    assert _select("wanted", unavailable(), parse=parse, allowed=allowed, spell=str, bare=None, validate_pins=True, exact=True) == ()
    assert _select("wanted", iter(("wanted",)), parse=parse, allowed=allowed, spell=str, bare=None, validate_pins=True) == ("wanted",)


def test_node_ids_are_integers_with_one_wire_spelling() -> None:
    assert parse_node_id(node_id_spelling(3)) == 3
    with pytest.raises(ValueError, match="non-negative"):
        node_id_spelling(-1)
    with pytest.raises(ValueError, match="non-negative"):
        node_id_spelling(True)
    with pytest.raises(ValueError, match="n<ordinal>"):
        parse_node_id("n00")


def test_edge_sites_have_one_spelling() -> None:
    edge = (3, 2)
    assert parse_edge_site(edge_site_spelling(edge)) == edge
    with pytest.raises(ValueError, match="n<ordinal>.e<operand>"):
        parse_edge_site("n3.e02")


def test_codec_round_trips_one_canonical_complete_row() -> None:
    problem = _problem(_contraction())
    context = ClassicScheduleContext(*problem)
    codec = ClassicScheduleCodec(context)
    schedule = _direct(context)

    row = codec.encode(schedule)

    assert row == {
        "WORK": "",
        "RASTER": "",
        "TILE": "",
        "REDUCE": "",
        "STAGE": "",
    }
    assert tuple(row) == codec.keys()
    assert codec.decode(row) == schedule


def test_codec_decode_checks_compatibility_once(monkeypatch) -> None:
    codec = ClassicScheduleCodec(ClassicScheduleContext(*_problem(_contraction())))
    schedule = _direct(codec.context)
    row = codec.encode(schedule)
    extend = ClassicScheduleContext.extend
    calls = 0

    def counted(context, candidate):
        nonlocal calls
        calls += 1
        return extend(context, candidate)

    monkeypatch.setattr(ClassicScheduleContext, "extend", counted)

    assert codec.decode(row) == schedule
    assert calls == 1


def test_codec_resolves_explicit_unit_register_tile_against_kernel_work() -> None:
    codec = ClassicScheduleCodec(ClassicScheduleContext(*_problem(_contraction())))
    row = codec.encode(_direct(codec.context))
    row["WORK"] = "t4x2"
    row["TILE"] = "f1"

    schedule = codec.decode(row)

    assert schedule.nodes[codec.context.tile_op.node_sites[0]].tile == Tile(units=(2, 4))


def test_codec_has_no_missing_unknown_or_alias_key_path() -> None:
    problem = _problem(_contraction())
    codec = ClassicScheduleCodec(ClassicScheduleContext(*problem))
    row = codec.encode(_direct(codec.context))

    with pytest.raises(ValueError, match="missing STAGE"):
        codec.decode({key: value for key, value in row.items() if key != "STAGE"})
    with pytest.raises(ValueError, match="unknown keys STAGE@map.1/inner"):
        codec.decode({**row, "STAGE@map.1/inner": ""})


def test_codec_rejects_a_noncanonical_value_spelling() -> None:
    codec = ClassicScheduleCodec(ClassicScheduleContext(*_problem(_contraction())))
    row = codec.encode(_direct(codec.context))

    with pytest.raises(ValueError, match="not canonical"):
        codec.decode({**row, "WORK": "t04"})


def test_context_enforces_kernel_resource_and_producer_band_invariants() -> None:
    tile, target = _problem(_contraction())
    tile = replace(tile, inputs={name: Tensor(name, (8, 8), "f16") for name in ("a", "b")})
    context = ClassicScheduleContext(tile, target)
    direct = _direct(context)
    site = context.tile_op.node_sites[0]
    atom = ATOM_REGISTRY["mma_m16n8k16_f16_f32"]

    oversized = Schedule(
        KernelSchedule(Work.parse("w33x1"), Raster()),
        {**direct.nodes, site: ReductionSchedule(Tile(atom=atom, units=(33, 1)), Reduce())},
        direct.edges,
    )
    with pytest.raises(ScheduleRefused, match="worker inventory exceeds the target thread limit"):
        context.extend(oversized)

    too_many_producers = Schedule(
        KernelSchedule(Work.parse("w1x1+p2"), Raster()),
        {**direct.nodes, site: ReductionSchedule(Tile(atom=atom), Reduce())},
        direct.edges,
    )
    with pytest.raises(ScheduleRefused, match="producer band cannot outnumber the compute band"):
        context.extend(too_many_producers)

    no_tma = Schedule(
        KernelSchedule(Work.parse("w1x1+p1"), Raster()),
        {**direct.nodes, site: ReductionSchedule(Tile(atom=atom), Reduce())},
        direct.edges,
    )
    with pytest.raises(ScheduleRefused, match="a producer band requires TMA transport at every tiled consumer"):
        context.extend(no_tma)


def test_context_requires_a_tiled_contraction_for_grouped_raster() -> None:
    context = ClassicScheduleContext(*_problem(_contraction()))
    direct = _direct(context)
    grouped = Schedule(KernelSchedule(Work(), Raster("m", 8)), direct.nodes, direct.edges)

    with pytest.raises(ScheduleRefused, match="RASTER requires a tiled contraction site"):
        context.extend(grouped)


def test_problem_context_schedule_and_materialization_are_pickle_safe() -> None:
    context = ClassicScheduleContext(*_problem(_sum()))
    restored_context = pickle.loads(pickle.dumps(context))
    restored_node = restored_context.tile_op.sites[0].node
    assert restored_context.site(restored_node) == 0
    assert restored_context.extend(_direct(restored_context)).schedule.kernel == KernelSchedule(Work(), Raster())

    schedule = _direct(context)
    restored = pickle.loads(pickle.dumps(schedule))
    assert restored.kernel == schedule.kernel
    assert dict(restored.nodes) == dict(schedule.nodes)
    assert dict(restored.edges) == dict(schedule.edges)

    site = context.tile_op.node_sites[0]
    edge = context.tile_op.edge_sites[0]
    placed = Tile(regs=(2, 1)).at(Axis("m", 8), Axis("n", 8))
    resolved = ResolvedStage(Stage(depth=1, transport="smem"), ("a_smem",), 8)
    materialization = pickle.loads(pickle.dumps(ClassicMaterialization({site: placed}, {edge: resolved})))
    assert materialization.tiles[site] == placed
    assert materialization.stages[edge] == resolved
    assert isinstance(materialization.tiles[site], PlacedTile)


def test_classic_types_implement_the_schedule_interfaces() -> None:
    assert issubclass(ClassicScheduleContext, ScheduleContext)


def test_generic_fork_adapter_drives_a_schedule_context_lazily() -> None:
    problem = _problem(_sum())
    inventory = ClassicScheduleContext(*problem)
    direct = _direct(inventory)
    context = _literal(
        problem,
        {
            "kernel": (direct.kernel,),
            "nodes": {site: (choice,) for site, choice in direct.nodes.items()},
            "edges": {edge: (choice,) for edge, choice in direct.edges.items()},
        },
    )
    accepted = []

    def leaf(schedule: Schedule) -> DeferredFork:
        accepted.append(schedule)
        return DeferredFork(lambda: context.tile_op)

    forks = schedule_forks(
        context,
        branch_knobs={},
        row_delta=lambda before, after: {"position": str(after.position - before.position)},
        leaf=leaf,
        pool_id="test",
    )

    assert forks and not accepted
    assert forks[0].pool_bound == 1  # the bound read off the problem, lazily
    assert tuple(iter_leaves(forks))
    assert accepted


def test_schedule_is_immutable_without_schedule_family_mutators() -> None:
    context = ClassicScheduleContext(*_problem(_sum()))
    original = _direct(context)
    site = context.tile_op.node_sites[0]
    edge = context.tile_op.edge_sites[0]
    kernel = KernelSchedule(Work.parse("t2"), Raster())
    node = ReductionSchedule(Tile(units=(1, 2)), Reduce())
    edge_choice = EdgeSchedule(Stage())

    with pytest.raises(FrozenInstanceError):
        original.kernel = kernel  # type: ignore[misc]
    with pytest.raises(TypeError):
        original.nodes[site] = node  # type: ignore[index]
    with pytest.raises(TypeError):
        original.edges[edge] = edge_choice  # type: ignore[index]

    assert original == _direct(context)


def test_schedule_and_materialization_reject_untyped_entries() -> None:
    context = ClassicScheduleContext(*_problem(_sum()))
    schedule = _direct(context)

    with pytest.raises(ScheduleRefused, match="classic kernel choice"):
        context.extend(Schedule(object(), schedule.nodes, schedule.edges))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-negative integer sites"):
        Schedule(schedule.kernel, {object(): next(iter(schedule.nodes.values()))}, schedule.edges)  # type: ignore[dict-item]
    with pytest.raises(ScheduleRefused, match="node choices must be"):
        context.extend(Schedule(schedule.kernel, {context.tile_op.node_sites[0]: object()}, schedule.edges))  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="tiles must map node ids to PlacedTile"):
        ClassicMaterialization({context.tile_op.node_sites[0]: Tile()}, {})  # type: ignore[dict-item]


def test_tile_op_caches_the_stable_schedule_inventory() -> None:
    shared = _sum()
    left = projection((shared,), (), ("sum",))
    right = projection((shared,), (), ("sum",))
    root = projection((left, right), (), ("sum", "sum"))
    tile = TileOp(op=root, axes=(_K,))

    # one walk per kernel, and every structural reading is a field of its site records
    assert tile.sites is tile.sites
    assert tile.edge_sites is tile.edge_sites
    assert tile.edge_sites == tuple((c, e) for c, s in enumerate(tile.sites) for e in range(len(s.node.operands)))
    assert tuple(tile.node_id(s.node) for s in tile.sites) == tuple(range(len(tile.sites)))

    # the walk's labels are POSITIONS in this kernel's tree, so they belong to the TileOp and not
    # to the shared subterms it is built from: every node but the root sits under a reaching
    # segment path, and a node reached down two paths keeps the first.
    assert all(site.depth > 0 for site in tile.sites[1:])
    assert tile.sites[0].depth == 0
    assert sum(site.node is shared for site in tile.sites) == 1 and tile.sites[tile.node_id(shared)].node is shared


def test_one_grid_view_serves_every_candidate_and_every_target() -> None:
    """The grid-placed view is a SITE fact — a candidate plan changes tile sizes, never which output
    axes a slice tiles — so the kernel owns it. Building it per frontier extension re-walked the whole
    term, and keying it by target built one view per target for a reading that takes no target: the
    property has no target parameter, which is what makes one view serve every compile of this kernel.
    """
    tile, _ = _problem(_contraction())

    assert tile.grid_sched is tile.grid_sched  # once per kernel, not once per candidate
    assert tile.grid_sched._all_sites() is tile.sites  # the kernel's one walk, not a second under a new owner
    assert tile.grid_sched.place == tile.place.on_grid()
    assert tile.grid_sched.schedule is None and tile.grid_sched.materialization is None  # no schedule-specific state


def test_tile_requires_complete_materialization() -> None:
    root = _contraction()
    context = ClassicScheduleContext(*_problem(root))
    site = context.tile_op.node_sites[0]
    m, n = Axis("m", 8), Axis("n", 8)
    plan = Tile(units=(1, 2))
    schedule = Schedule(
        KernelSchedule(Work.parse("t2"), Raster()),
        {**_leaf_nodes(context.tile_op), site: ReductionSchedule(plan, Reduce())},
        {edge: EdgeSchedule(Stage.direct()) for edge in context.tile_op.edge_sites},
    )

    with pytest.raises(ValueError, match="refused classic schedule"):
        TileOp(
            op=root,
            place=Placement(free=(m, n)),
            axes=(m, n, _K),
            schedule=schedule,
            materialization=ClassicMaterialization({}, {}),
        )
    placed = plan.at(m, n)
    with pytest.raises(ValueError, match="exactly the tiled node sites"):
        TileOp(
            op=root,
            place=Placement(free=(m, n)),
            axes=(m, n, _K),
            schedule=schedule,
            materialization=ClassicMaterialization({site: placed, site + 1: placed}, {}),
        )


def test_tile_graph_round_trip_uses_the_strict_schedule_codec() -> None:
    import copy

    root = _contraction()
    m, n = Axis("m", 8), Axis("n", 8)
    context = ClassicScheduleContext(*_problem(root))
    site = context.tile_op.node_sites[0]
    plan = Tile(units=(1, 2))
    schedule = Schedule(
        KernelSchedule(Work.parse("t2"), Raster()),
        {**_leaf_nodes(context.tile_op), site: ReductionSchedule(plan, Reduce())},
        {edge: EdgeSchedule(Stage.direct()) for edge in context.tile_op.edge_sites},
    )
    tile = TileOp(
        op=root,
        place=Placement(free=(m, n), grid=(m, n), mapped=True),
        axes=(m, n, _K),
        schedule=schedule,
        materialization=ClassicMaterialization({site: plan.at(m, n)}, {}),
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (8, 8)), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (8, 8)), node_id="b")
    graph.add_node(tile, ["a", "b"], Tensor("out", (8, 8)), node_id="out")

    payload = json.loads(json.dumps(graph.to_dict(), default=str))
    restored = Graph.from_dict(payload).nodes["out"].op

    assert restored.schedule == schedule
    assert restored.materialization == tile.materialization
    assert "schedule" in payload["nodes"]["out"]["op_fields"]

    unknown = copy.deepcopy(payload)
    unknown["nodes"]["out"]["op_fields"]["materialization"]["alias"] = {}
    with pytest.raises(ValueError, match="unknown fields alias"):
        Graph.from_dict(unknown)

    missing = copy.deepcopy(payload)
    del missing["nodes"]["out"]["op_fields"]["materialization"]["stages"]
    with pytest.raises(ValueError, match="missing stages"):
        Graph.from_dict(missing)


def test_sites_with_no_choice_are_decided_in_one_step_and_a_seed_draws_the_rows_it_drew(monkeypatch) -> None:
    """A draw and a walk pay for the sites that have a choice. The sites between two of those are one step, and what a
    seed draws and what the walk yields are what they were with a step for each site."""
    tile = case_target_tile("attention/sdpa-hd128-causal-mask-mma.json")
    target = Context.from_target((12, 0))

    def read() -> tuple[list, list, int]:
        offers = ClassicProblem(tile, target)
        root = ClassicScheduleContext(tile, target, offers)
        drawn, steps = [], 0
        for seed in range(40):
            context, rng = root, random.Random(seed)
            while context is not None and context.schedule.kernel is None:
                context, steps = context.random_step(rng), steps + 1
            drawn.append(None if context is None else _schedule_signature(context.schedule))
        return drawn, [_schedule_signature(each) for each in islice(advance_schedule(root), 200)], steps

    drawn, walked, steps = read()
    monkeypatch.setattr(ClassicProblem, "settled_run", lambda self, order, position: None)
    alone, each, every = read()
    assert (drawn, walked) == (alone, each)
    assert steps < every
