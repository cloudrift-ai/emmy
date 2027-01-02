"""The source of every classic candidate: ``ClassicProblem`` — the tile, the target and the knob row — factored
into ``ClassicNodeSite``s and one ``ClassicKernelSite``. A site the row names offers the row's value alone,
parsed and checked with the catalog's own rules; a site the row leaves free offers its catalog. A node site
holds one record per node choice (``_Choice``) with the ``p + t`` facts that are the tile's alone and, derived
only when asked, its supports over the site's transports — so a prefix filters choices and a draw derives the
supports it touches, never a site's product."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from itertools import combinations, islice
from typing import TYPE_CHECKING

from frozendict import frozendict

from emmy.compiler.ir.atom import ATOM_REGISTRY
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.schedule.base import Schedule, ScheduleProblem, ScheduleRefused, Site, note_pin_refusal, pin_refusal
from emmy.compiler.ir.schedule.catalog import map_tile_moves, producer_band_moves, raster_moves
from emmy.compiler.ir.schedule.choices import (
    PlacedTile,
    Raster,
    Reduce,
    ResolvedStage,
    Stage,
    Tile,
    Work,
    derive_inventory,
    resolve_site_tile,
)
from emmy.compiler.ir.schedule.staging import stage_target
from emmy.compiler.ir.schedule.views import EdgeSite, NodeId
from emmy.utils import cached_method

from .refusals import (
    _atom_policy_ok,
    _AxisAgreement,
    _contraction_plan_refusal,
    _contraction_plans,
    _contraction_reductions,
    _f32_as_bf16_atoms,
    _f32_product,
    _fill_budget_refusal,
    _fragment_agreements,
    _FragmentAgreement,
    _multi_fold_direct_refusal,
    _needs_fill,
    _nested_refusal,
    _observed_refusal,
    _paged_transports,
    _paired_budget_refusal,
    _plan_node_refusal,
    _reduction_domain,
    _Relation,
    _relation_refusal,
    _resolve_stage,
    _rounding_state_atoms,
    _stage_candidates,
    _swept_root_refusal,
    _warp_atoms,
    _warp_plans,
    _wgmma_refusal,
    _wgmma_slab_refusal,
    fill_stage_moves,
    fill_tma_moves,
    shallowest_stage,
)
from .schedule import (
    ClassicSchedule,
    EdgeSchedule,
    KernelSchedule,
    NodeSchedule,
    ProjectionSchedule,
    ReductionSchedule,
    classic_node_key,
    classic_stage_key,
    classic_state_keys,
    classic_state_tile_keys,
    holds_state,
    is_off,
    node_id_spelling,
    output_sweep_works,
    packed_works,
)

if TYPE_CHECKING:
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp


def _select[T](
    named: str | None,
    catalog: Iterator[T] | tuple[T, ...],
    *,
    parse: Callable[[str], T | None],
    allowed: Callable[[T], bool],
    spell: Callable[[T], str],
    bare: str | None,
    validate_pins: bool,
    exact: bool = False,
    key: str | None = None,
    why: Callable[[T], str | None] | None = None,
) -> tuple[T, ...]:
    """One factor's values under the row.

    A NAMED value (the row spells this site's exact key) is parsed and checked; that one value is
    the factor. A spelling the parser cannot read alone — a warp tile with no ``WORK`` beside it —
    is matched against the catalog by spelling instead, still one value. A named value the site
    cannot take empties the factor, or, when pins are not validated (a row published across the
    peer kernels of a multi-kernel target), leaves the catalog whole. A BARE pin of an ambiguous
    family names one site among several: this factor keeps the pin's value and OFF, and the
    completed schedule is asked which site carried it. An ``exact`` replay supplies the complete
    row, so a value that does not parse and pass its intrinsic checks can return empty without the
    catalog-spelling fallback needed by partial hand pins.

    A named value the factor does not keep is recorded against ``key`` (:func:`note_pin_refusal`) with
    ``why``'s reason, so the pin check can say which rule refused it."""
    out = _select_values(named, catalog, parse=parse, allowed=allowed, spell=spell, bare=bare, validate_pins=validate_pins, exact=exact)
    if named is not None and key is not None and not any(spell(choice) == named for choice in out):
        value = parse(named)
        reason = "it does not parse at this site" if value is None else (why(value) if why is not None else None)
        note_pin_refusal(key, named, reason or "this site does not offer it")
    return out


def _select_values[T](
    named: str | None,
    catalog: Iterator[T] | tuple[T, ...],
    *,
    parse: Callable[[str], T | None],
    allowed: Callable[[T], bool],
    spell: Callable[[T], str],
    bare: str | None,
    validate_pins: bool,
    exact: bool = False,
) -> tuple[T, ...]:
    if named is not None:
        value = parse(named)
        if value is not None and allowed(value):
            return (value,)
        if exact:
            return ()
    values = tuple(catalog)  # the catalog is walked only past the named fast path
    if named is not None:
        matched = tuple(choice for choice in values if spell(choice) == named)
        if matched or validate_pins:
            return matched
    return values if bare is None else tuple(choice for choice in values if spell(choice) in ("", bare))


@dataclass(frozen=True, slots=True)
class _LocalSupport:
    """One node choice with its incident edge choices, resolved: the compatibility evidence a prefix reads
    (the inventory it claims, its axis and seam claims) beside the choices themselves. Not a schedule — placed
    geometry and fragment facts never enter a :class:`Schedule` value."""

    node: NodeSchedule
    edges: Mapping[EdgeSite, EdgeSchedule]
    work: Work | None = None
    axes: tuple[_AxisAgreement, ...] = ()
    fragments: tuple[_FragmentAgreement, ...] = ()
    #: The orientations of a grouped ``RASTER`` that reorder this choice's CTAs (``m``, ``n``).
    rasters: frozenset[str] = frozenset()
    producer_eligible: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", frozendict(self.edges))


#: Every non-direct storage a carried state has a spelling for.
_RESIDENT = Stage(transport="reg")
_SHARED = Stage(transport="smem")
_STATE_STAGES = (Stage(transport="serial"), _SHARED, _RESIDENT)


def _producers(tile_op) -> frozenset[NodeId]:
    return frozenset(facts.need for facts in tile_op.contractions.values() if facts.need is not None)


def local_support(
    tile_op, target, site: NodeId, node: NodeSchedule, edges: Mapping[EdgeSite, EdgeSchedule], *, geometry=None, plan_checked=False
) -> _LocalSupport | None:
    """The ``p + t`` support of one node choice with its incident edge choices on ``target``, or ``None`` where
    the pair resolves to nothing — the one statement of that derivation, through which a site's choice derives
    its supports."""
    if tile_op.contractions.get(site) is None:
        support = _intrinsic_support(tile_op, site, node, edges)
        if support is None or (node.tile.is_warp and not node.tile.atom.available_on(target)):
            return None
        return None if any(not choice.stage.is_direct and not choice.stage.available_on(target) for choice in edges.values()) else support
    fold = tile_op.sites[site].node
    if geometry is None:
        geometry = tile_op.grid_sched.placed(fold, node.tile)
    if not plan_checked and _plan_refused(tile_op, target, site, node, geometry):
        return None

    stage = next(iter(edges.values())).stage if edges else Stage.direct()
    if (
        len(set(edges.values())) <= 1
        and node.tile.is_tiled
        and tile_op.views[site].as_contraction() is not None
        and _needs_fill(tile_op, fold, node.tile)
        and not (tile_op.packed_reading(fold)[0] is not None and stage.transport in ("smem-async", "smem-tma"))
        and stage not in (*fill_stage_moves(), *fill_tma_moves(target))
    ):
        return None  # the fill tier's own transports, direct included, are the only ones a fill choice takes

    return _contraction_support(tile_op, site, node, edges, geometry, stage_resolver(tile_op, target, site, node, geometry))


def stage_resolver(tile_op, target, site: NodeId, node: NodeSchedule, geometry=None) -> Callable[[Stage], ResolvedStage | None]:
    """How a transport resolves at one contraction site under one node choice on ``target``: the resolver a support's
    staging and its depth rule (:func:`~.refusals.shallowest_stage`) read."""
    fold = tile_op.sites[site].node
    placed = tile_op.grid_sched.placed(fold, node.tile) if geometry is None else geometry

    def resolve(stage: Stage) -> ResolvedStage | None:
        return _resolve_stage(tile_op, target, fold, node.tile, placed, stage, tile_op.contractions[site])

    return resolve


def stored_support(tile_op, site: NodeId, node: NodeSchedule, edges: Mapping[EdgeSite, EdgeSchedule]) -> _LocalSupport | None:
    """The support a complete schedule's own kernel records, or ``None`` where it records none — the codec
    validating a row reads the stage the kernel's materialization stored instead of resolving one on a card."""
    if tile_op.contractions.get(site) is None:
        return _intrinsic_support(tile_op, site, node, edges)
    materialization = getattr(tile_op, "materialization", None)
    if (
        materialization is None
        or (node.tile.is_tiled and site not in materialization.tiles)
        or any(not choice.stage.is_direct and edge not in materialization.stages for edge, choice in edges.items())
    ):
        return None
    geometry = tile_op.grid_sched.placed(tile_op.sites[site].node, node.tile)
    if _plan_rules_refused(tile_op, site, node, geometry):  # the stored kernel was sized on its card already
        return None

    def resolve(stage: Stage) -> ResolvedStage | None:
        resolved = {materialization.stages.get(edge) for edge in edges} - {None}
        return next(iter(resolved)) if len(resolved) == 1 else None

    return _contraction_support(tile_op, site, node, edges, geometry, resolve)


def _contraction_support(tile_op, site: NodeId, node: NodeSchedule, edges, geometry, resolve) -> _LocalSupport | None:
    """A contraction choice with its incident edge choices, whose staged transport ``resolve`` answers."""
    facts = tile_op.contractions[site]
    fold = tile_op.sites[site].node
    view = tile_op.views[site]
    if set(edges) != set(tile_op.incident_edges[site]):
        return None
    if len(set(edges.values())) > 1:
        raise ScheduleRefused(f"{node_id_spelling(site)}: one contraction currently requires one transport choice across its operands")
    stage = next(iter(edges.values())).stage if edges else Stage.direct()
    resolved_stage = None
    # A site below a kernel root reads through its root's transport, so its own direct stage is no
    # gmem read: a warp-group score's operands are the chunk tier's shared-memory slabs.
    nested = site in tile_op.nested_sites
    if (
        _wgmma_refusal(node.tile, None if nested else stage) is not None
        or (nested and _wgmma_slab_refusal(fold, node.tile, tile_op.loaded) is not None)
        or _multi_fold_direct_refusal(fold, node.tile, stage) is not None
    ):
        return None
    if view.as_contraction() is None or not node.tile.is_tiled:
        if not stage.is_direct:
            return None
    elif not stage.is_direct:
        resolved_stage = resolve(stage)
        if resolved_stage is None or resolved_stage.choice != stage:
            return None
        if shallowest_stage(stage, resolved_stage, facts.k_axis, fold.chunked(), resolve) != stage:
            return None
    if isinstance(geometry, PlacedTile) and _paired_budget_refusal(fold, facts.producer, geometry, resolved_stage) is not None:
        return None
    return _LocalSupport(
        node,
        edges,
        work=derive_inventory((node.tile,), coop=node.reduce.coop if isinstance(node, ReductionSchedule) else 1),
        axes=(
            tuple(_AxisAgreement(side.axis.name, side.tile, side.units) for side in geometry.mn)
            if node.tile.is_tiled and isinstance(geometry, PlacedTile)
            else ()
        ),
        fragments=(
            _fragment_agreements(site, fold, node.tile, geometry, resolved_stage, facts, _producers(tile_op))
            if isinstance(geometry, PlacedTile)
            else ()
        ),
        rasters=_reorders(geometry) if node.tile.is_tiled and view.as_contraction() is not None else frozenset(),
        # A producer band splits the staged K-loop's phases across warp bands, which only the
        # contraction tier's skeleton drives; the chunk tier runs every warp through one uniform
        # ring, where an aux band decoding onto warp 0 would re-issue its elected TMA arrive.
        # TMA copies beside a compute fill (a packed weight's scales, a computed activation)
        # run as two groups of one uniform loop, which has no band split either.
        producer_eligible=not fold.chunked() and not (stage.transport == "smem-tma" and _needs_fill(tile_op, fold, node.tile)),
    )


def _reorders(geometry) -> frozenset[str]:
    """The orientations of a grouped ``RASTER`` that reorder the CTAs of a tile placed as ``geometry``: ``gm<G>`` groups
    its M blocks and ``gn<G>`` its N blocks, and a side the tile spans in one block has nothing to group (the block
    decode then renders the flat order)."""
    if not isinstance(geometry, PlacedTile):
        return frozenset()
    return frozenset(
        orient
        for orient, side in zip("mn", geometry.mn, strict=True)
        if not side.axis.extent.is_static or side.axis.extent.as_static() > side.tile
    )


def _plan_refused(tile_op, target, site: NodeId, node: NodeSchedule, geometry) -> bool:
    """Whether a contraction site's tile is refused on ``target`` whatever transport feeds it."""
    if _plan_rules_refused(tile_op, site, node, geometry):
        return True
    fold, facts = tile_op.sites[site].node, tile_op.contractions[site]
    return isinstance(geometry, PlacedTile) and _fill_budget_refusal(tile_op, target, fold, node.tile, geometry, facts) is not None


def _plan_rules_refused(tile_op, site: NodeId, node: NodeSchedule, geometry) -> bool:
    """Whether a contraction site's tile is refused by the rules no card changes."""
    if node.tile.is_tiled and not isinstance(geometry, PlacedTile):
        return True
    return isinstance(geometry, PlacedTile) and (
        _plan_node_refusal(tile_op, tile_op.sites[site].node, node.tile, geometry, tile_op.contractions[site]) is not None
    )


def _intrinsic_support(tile_op, site: NodeId, node: NodeSchedule, edges: Mapping[EdgeSite, EdgeSchedule]) -> _LocalSupport | None:
    """The card-independent local relation of a site that contracts nothing."""
    if site not in tile_op.family_sites["TILE"] and node.tile != Tile():
        return None
    if len({choice.stage for choice in edges.values()}) > 1:
        raise ScheduleRefused(f"{node_id_spelling(site)}: one contraction currently requires one transport choice across its operands")
    if any(edge not in tile_op.stage_edges and not choice.stage.is_direct for edge, choice in edges.items()):
        return None
    if any(not choice.stage.is_direct and not node.tile.is_tiled for choice in edges.values()):
        return None
    try:
        work = derive_inventory((node.tile,), coop=node.reduce.coop if isinstance(node, ReductionSchedule) else 1)
    except ValueError:
        return None
    contraction = node.tile.is_tiled and tile_op.views[site].as_contraction() is not None
    return _LocalSupport(node, edges, work=work, rasters=frozenset("mn") if contraction else frozenset())


@dataclass(frozen=True, eq=False)
class _Choice:
    """One node choice at a site: the ``p + t`` facts that are the tile's alone — the inventory it claims,
    its placed geometry and axis agreements, the seam claims that read no transport — and, derived only when
    asked, its supports, the choice paired with each transport of the site's edge catalog that resolves."""

    site: ClassicNodeSite
    node: NodeSchedule

    @property
    def edges(self) -> Mapping[EdgeSite, EdgeSchedule]:
        """A choice names no transport; a support does."""
        return frozendict()

    @cached_property
    def geometry(self):
        return self.site.problem.tile.grid_sched.placed(self.site.node, self.node.tile)

    @cached_property
    def work(self) -> Work | None:
        try:
            return derive_inventory((self.node.tile,), coop=self.node.reduce.coop if isinstance(self.node, ReductionSchedule) else 1)
        except ValueError:
            return None

    @cached_property
    def axes(self) -> tuple[_AxisAgreement, ...]:
        if not (self.node.tile.is_tiled and isinstance(self.geometry, PlacedTile)):
            return ()
        return tuple(_AxisAgreement(side.axis.name, side.tile, side.units) for side in self.geometry.mn)

    @cached_property
    def fragments(self) -> tuple[_FragmentAgreement, ...]:
        """The seam claims the tile decides: its offer, and a chunked carrier's need. The ordinary need reads
        its transport's K slab, so it is a support's claim, checked where the support is."""
        tile = self.site.problem.tile
        facts = tile.contractions.get(self.site.id)
        if facts is None or not isinstance(self.geometry, PlacedTile):
            return ()
        claims = _fragment_agreements(self.site.id, self.site.node, self.node.tile, self.geometry, None, facts, _producers(tile))
        return tuple(claim for claim in claims if claim.role == "offer" or claim.value[0] == "chunk")

    @cached_property
    def plan_refused(self) -> bool:
        """Whether the tile is refused before any transport is asked — checked once, not per edge pick."""
        tile = self.site.problem.tile
        return self.site.id in tile.contractions and _plan_refused(tile, self.site.problem.target, self.site.id, self.node, self.geometry)

    def support(self, edges: Mapping[EdgeSite, EdgeSchedule]) -> _LocalSupport | None:
        """This choice with one transport on every incident edge, resolved — once per edge pick, for the problem
        and every problem narrowed from it (:meth:`ClassicProblem.derived`)."""
        if self.plan_refused:
            return None
        problem = self.site.problem
        return problem.derived(
            ("support", self.site.id, self.node, edges),
            lambda: local_support(problem.tile, problem.target, self.site.id, self.node, edges, geometry=self.geometry, plan_checked=True),
        )

    @cached_property
    def supports(self) -> tuple[_LocalSupport, ...]:
        if self.plan_refused:
            return ()
        offered = self.site.stage_candidates[self.node]
        return tuple(
            support
            for edges in self.site.edge_picks
            if all(edge.stage in offered for edge in edges.values()) and (support := self.support(edges)) is not None
        )


@dataclass(frozen=True, eq=False)
class ClassicNodeSite(Site[ClassicSchedule]):
    """One node site's independent factor: its node choices and the transport catalog of its incident
    edges, each node choice a :class:`_Choice` whose supports are derived when a prefix reaches it. Every
    derived read is memoized on the site, including the choices a relation admits."""

    problem: ClassicProblem
    id: NodeId

    @cached_property
    def keys(self) -> tuple[str, ...]:
        tile = self.problem.tile
        keys = []
        if self.id in tile.family_sites["TILE"]:
            keys.append(classic_node_key(tile, "TILE", self.id))
        if self.id in tile.family_sites["REDUCE"]:
            keys.append(classic_node_key(tile, "REDUCE", self.id))
        if self.stage_key is not None:
            keys.append(self.stage_key)
        return tuple(keys)

    @cached_property
    def stage_key(self) -> str | None:
        tile = self.problem.tile
        return next((classic_stage_key(tile, edge) for edge in tile.stage_edges if edge[0] == self.id), None)

    @property
    def node(self) -> Fold:
        return self.problem.tile.sites[self.id].node

    def _named(self, family: str) -> str | None:
        """The row's value at this site's ``family`` key, when the row spells that exact key."""
        if self.id not in self.problem.tile.family_sites[family]:
            return None
        return self.problem.row.get(classic_node_key(self.problem.tile, family, self.id))

    def _wgmma_pin_refusal(self, named: str) -> None:
        """Refuse a named warp-group TILE that its WORK, fragment grid, K chunk or STAGE cannot
        feed, with that rule's own message: the catalog never offers such a row, so a silent empty
        site could only report an unsupported pin. Loud whatever the pin reading — the spelling is
        wrong wherever it is published."""
        atom = ATOM_REGISTRY.get(named.partition("/")[0])
        if atom is None or not atom.is_wgmma or not self.problem.loud_pins:
            return
        work = self.problem.work
        plan = Tile.parse(named, work if work is not None and work.kind == "warp" else Work(kind="warp", units=(4, 1)))
        stage = self.problem.row.get(self.stage_key) if self.stage_key is not None else None
        stage = self.problem.row.get("STAGE") if stage is None else stage
        if self.id in self.problem.tile.nested_sites:
            stage = None  # fed through its root's transport (``_contraction_support``)
        if why := _wgmma_refusal(plan, None if stage is None else Stage.parse(stage)):
            raise ValueError(why)

    def _select_plans(self, named: str | None, catalog, *, allowed, work: Work | None = None, why=None) -> tuple[Tile, ...]:
        if named is not None:
            self._wgmma_pin_refusal(named)

        def parse(spelling: str) -> Tile | None:
            try:
                return resolve_site_tile(spelling, work)
            except ValueError:
                return None

        key = classic_node_key(self.problem.tile, "TILE", self.id)
        return _select(
            named,
            catalog,
            parse=parse,
            allowed=allowed,
            spell=Tile.spell,
            bare=self.problem.bare_value("TILE", self.keys),
            validate_pins=self.problem.strict(key),
            exact=self.problem._exact(key),
            key=key,
            why=why,
        )

    @cached_property
    def nodes(self) -> tuple[NodeSchedule, ...]:
        """The node choices: the row's value where it names this site, else the catalog."""
        tile, node = self.problem.tile, self.node
        view = tile.views[self.id]
        if view.axis is None:
            if self.id not in tile.family_sites["TILE"] or not tile.place.free:
                return (ProjectionSchedule(Tile()),)
            inner = tile.place.free[-1]
            extent = inner.extent.as_static() if inner.extent.is_static else 0

            catalog = tuple(plan for plan in map_tile_moves() if plan.reg_n == 1 or (extent and extent % plan.reg_n == 0))
            # A strip never carries the worker inventory: the row's WORK is the kernel's sweep
            # width, so a named strip parses bare, as the catalog spells it.
            return tuple(
                ProjectionSchedule(plan) for plan in self._select_plans(self._named("TILE"), catalog, allowed=lambda p: p in catalog)
            )
        reductions = self._reductions()
        facts = tile.contractions.get(self.id)
        if facts is None:
            choices: Iterator[ReductionSchedule] = (ReductionSchedule(Tile(), reduction) for reduction in reductions)
        else:
            # A hand-pinned tile is an authored choice past the precision policy; a followed row is not.
            followed = self.id in tile.family_sites["TILE"] and self.problem.followed(classic_node_key(tile, "TILE", self.id))
            atoms = self.problem.policy_atoms(self.id) if followed else self.problem.atoms_of(self.id)
            untiled = self._untiled
            if untiled and (named := self._named("TILE")):  # every spelling but the empty one tiles
                note_pin_refusal(classic_node_key(tile, "TILE", self.id), named, untiled)

            def refusal(plan: Tile) -> str | None:
                return (untiled if plan.is_tiled else None) or _contraction_plan_refusal(tile, node, facts, atoms, plan)

            def catalog() -> Iterator[Tile]:
                atoms = self.problem.catalog_atoms(self.id)
                yield from (plan for plan in self._plans if not plan.is_warp or plan.atom.name in atoms)

            plans = self._select_plans(
                self._named("TILE"),
                catalog(),
                allowed=lambda plan: refusal(plan) is None,
                work=self.problem.work,
                why=refusal,
            )
            # A tiled plan folds serially per cell; an untiled one takes every per-cell reduction. So a
            # row whose reductions leave out the serial fold (a pinned ``coop`` band) rules the tiled
            # plans out too, instead of letting one realize the pin's site with a serial fold.
            serial = Reduce() in reductions
            choices = (
                ReductionSchedule(plan, reduction)
                for plan in plans
                if serial or not plan.is_tiled
                for reduction in (reductions if not plan.is_tiled else (Reduce(),))
            )
        return tuple(choice for choice in choices if self._placed_ok(choice))

    @property
    def _untiled(self) -> str | None:
        """Why the site takes no tile, or ``None``."""
        tile, node = self.problem.tile, self.node
        return self.problem.derived(
            ("untiled", self.id), lambda: _swept_root_refusal(tile, node) or _nested_refusal(tile, self.id) or _observed_refusal(node)
        )

    @property
    def _plans(self) -> tuple[Tile, ...]:
        """The tiles of the site's catalog on the card, whatever the precision policy: a narrower one takes the plans
        of its own atoms (:meth:`ClassicProblem.catalog_atoms`)."""
        problem = self.problem

        def plans() -> tuple[Tile, ...]:
            atoms = tuple(name for name in problem.atoms_of(self.id) if not ATOM_REGISTRY[name].row_only)
            offered = _contraction_plans(problem.tile, problem.target, self.node, problem.tile.contractions[self.id], atoms)
            return tuple(plan for plan in offered if not plan.is_tiled) if self._untiled else tuple(offered)

        return problem.derived(("plans", self.id), plans)

    def _reductions(self) -> tuple[Reduce, ...]:
        tile, node, target = self.problem.tile, self.node, self.problem.target
        facts = tile.contractions.get(self.id)
        catalog = self.problem.derived(
            ("reductions", self.id),
            lambda: _reduction_domain(tile, node, target) if facts is None else _contraction_reductions(tile, node, facts, target),
        )

        def parse(spelling: str) -> Reduce | None:
            try:
                return Reduce.parse(spelling, self.problem.work)
            except ValueError:
                return None

        key = classic_node_key(tile, "REDUCE", self.id)
        bare = self.problem.bare_value("REDUCE", self.keys)
        return _select(
            self._named("REDUCE"),
            catalog,
            parse=parse,
            allowed=lambda reduction: reduction in catalog,
            spell=Reduce.spell,
            bare=bare,
            validate_pins=self.problem.strict(key),
            exact=self.problem._exact(key),
            key=key,
            why=lambda reduction: f"this reduction offers {', '.join(r.spell() or 'serial' for r in catalog)}",
        )

    def _placed_ok(self, choice: NodeSchedule) -> bool:
        return self.problem.derived(("placed", self.id, choice), lambda: self._placement_ok(choice))

    def _placement_ok(self, choice: NodeSchedule) -> bool:
        tile, node = self.problem.tile, self.node
        geometry = tile.grid_sched.placed(node, choice.tile)
        if choice.tile.is_tiled and not isinstance(geometry, PlacedTile):
            return False
        facts = tile.contractions.get(self.id)
        return not (
            isinstance(geometry, PlacedTile)
            and facts is not None
            and _plan_node_refusal(tile, node, choice.tile, geometry, facts) is not None
        )

    @cached_property
    def warp_eligible(self) -> bool:
        """Whether the CATALOG holds a warp plan for this site — a property of the offered space,
        read the same way whatever the row names, and found without walking the scalar tier."""
        tile, node = self.problem.tile, self.node
        facts = tile.contractions.get(self.id)
        if facts is None:
            return any(choice.tile.is_warp for choice in self.nodes)
        # The reading the priors were fit on is of a product with an operand of 16 bits or fewer: a product of f32
        # operands keeps the scalar ranking they learned, and its cells (TF32, and bf16 by rounding) join this
        # reading with the featurizer version that refits them.
        if _f32_product(tile, self.problem.target, node):
            return False
        plans = _warp_plans(tile, self.problem.target, node, facts, self.problem.atoms_of(self.id))
        return any(self._placed_ok(ReductionSchedule(plan, Reduce())) for plan in plans)

    @cached_property
    def node_set(self) -> frozenset[NodeSchedule]:
        return frozenset(self.nodes)

    @cached_property
    def stage_candidates(self) -> Mapping[NodeSchedule, tuple[Stage, ...]]:
        """The transports each node choice can be fed by (:func:`_stage_candidates`). The edge catalog is
        their union, so a row can name any of them; a choice's supports pair it with its own only, never
        with a transport another choice brought — the leaf a draw reaches must be the leaf the row rebuilds.
        A site below a kernel root takes none of its own (``TileOp.nested_sites``)."""
        tile, target, node = self.problem.tile, self.problem.target, self.node
        if self.id not in tile.contractions or self.id in tile.nested_sites:
            return {choice: (Stage.direct(),) for choice in self.nodes}
        unfed = _paged_transports(tile, node, self.problem.paged)
        return {
            choice: tuple(
                stage
                for stage in self.problem.derived(
                    ("stages", self.id, choice), lambda choice=choice: _stage_candidates(tile, target, node, choice)
                )
                if stage.transport not in unfed
            )
            for choice in self.nodes
        }

    @cached_property
    def edges(self) -> tuple[EdgeSchedule, ...]:
        """The transport choices of every incident edge — one tuple, shared by all of them."""
        incident = self.problem.tile.incident_edges[self.id]
        if not incident:
            return ()
        tile, target = self.problem.tile, self.problem.target
        if self.id not in tile.contractions:
            return (EdgeSchedule(Stage.direct()),)
        candidates = self.stage_candidates
        catalog = tuple(dict.fromkeys(EdgeSchedule(stage) for stages in candidates.values() for stage in stages))

        def parse(spelling: str) -> EdgeSchedule | None:
            try:
                stage = Stage.parse(spelling)
            except ValueError:
                return None
            if why := stage_target(stage, target):
                if self.problem.loud_pins:
                    raise ValueError(why)  # a spelling the card cannot run is wrong wherever it is published
                return None
            return EdgeSchedule(stage)

        return _select(
            None if self.stage_key is None else self.problem.row.get(self.stage_key),
            catalog,
            parse=parse,
            allowed=lambda choice: any(choice.stage in stages for stages in candidates.values()),
            spell=lambda choice: choice.stage.spell(),
            bare=self.problem.bare_value("STAGE", self.keys),
            validate_pins=False if self.stage_key is None else self.problem.strict(self.stage_key),
            exact=self.stage_key is not None and self.problem._exact(self.stage_key),
            key=self.stage_key,
            why=lambda choice: "no tile this site offers is fed by that transport",
        )

    @cached_property
    def edge_set(self) -> frozenset[EdgeSchedule]:
        return frozenset(self.edges)

    @cached_property
    def edge_picks(self) -> tuple[Mapping[EdgeSite, EdgeSchedule], ...]:
        """Each transport of the catalog on every incident edge — the edge half of a support."""
        incident = self.problem.tile.incident_edges[self.id]
        return tuple(frozendict({edge: choice for edge in incident}) for choice in self.edges) if incident else (frozendict(),)

    @cached_property
    def settled(self) -> _LocalSupport | None:
        """The one support of a site that has no choice, where it decides nothing for any other site: its values are
        off and it claims no inventory, axis or seam, so every prefix admits it and no later pick reads it
        (:func:`_relation_refusal`). ``None`` for every other site, the root of a folded score among them, whose tile
        the score's asks after."""
        if len(self.nodes) != 1 or self.id in self.problem.tile.score_roots:
            return None
        supports = [support for choice in self.compatible(_Relation()) for support in choice.supports]
        if len(supports) != 1 or len(self.edge_picks) != 1:
            return None
        (support,) = supports
        claims = support.work, support.axes, support.fragments, support.rasters
        return support if is_off(support.node) and support.producer_eligible and not any(claims) else None

    @cached_method
    def choice(self, node: NodeSchedule) -> _Choice:
        return _Choice(self, node)

    @cached_property
    def choices(self) -> tuple[_Choice, ...]:
        return tuple(self.choice(node) for node in self.nodes)

    def refusal(self, pick: _Choice | _LocalSupport, relation: _Relation) -> str | None:
        """Why ``pick`` cannot extend a prefix with these compatibility facts, or ``None`` — recorded against
        any pinned value the pick spells (:func:`note_pin_refusal`), so the pin check can name the rule."""
        tile = self.problem.tile
        why = _relation_refusal(
            self.id,
            pick,
            relation,
            roots=tile.shared_roots,
            swept=tile.swept_sites,
            pairs=tile.chain_pairs,
            nests=tile.nested_tiles,
            allowed_works=self.problem.allowed_works,
        )
        if why is None or not any(key in self.problem.row for key in self.keys):
            return why
        families = tile.family_sites
        spelled = {classic_node_key(tile, "TILE", self.id): pick.node.tile.spell()} if self.id in families["TILE"] else {}
        if isinstance(pick.node, ReductionSchedule) and self.id in families["REDUCE"]:
            spelled[classic_node_key(tile, "REDUCE", self.id)] = pick.node.reduce.spell()
        if self.stage_key is not None:
            for edge in pick.edges.values():
                spelled[self.stage_key] = edge.stage.spell()
        for key, value in spelled.items():
            if self.problem.row.get(key) == value:
                note_pin_refusal(key, value, why)
        return why

    @cached_property
    def _choices_by_work(self) -> Mapping[Work | None, tuple[_Choice, ...]]:
        """The choices by the inventory they claim — what a prefix that claimed one reads, beside the choices
        claiming none, instead of refusing every other inventory one choice at a time."""
        by_work: dict[Work | None, list[_Choice]] = {}
        for choice in self.choices:
            by_work.setdefault(choice.work, []).append(choice)
        return {work: tuple(choices) for work, choices in by_work.items()}

    @cached_method
    def compatible(self, relation: _Relation) -> tuple[_Choice, ...]:
        """The choices whose tile-level facts extend a prefix with these compatibility facts — one filter per
        relation, kept, so every prefix that agrees on the facts reads the same answer."""
        self.problem.kernel_site.check_shared_pins()
        self._check_stage_pin()
        self._check_tile_pin()
        if relation.work is None:
            candidates = self.choices
        else:
            candidates = (*self._choices_by_work.get(None, ()), *self._choices_by_work.get(relation.work, ()))
        return tuple(choice for choice in candidates if self.refusal(choice, relation) is None)

    def admitted(self, choice: _Choice, relation: _Relation) -> tuple[_LocalSupport, ...]:
        """``choice``'s supports that extend the prefix: the claim only a support carries, checked here."""
        return tuple(support for support in choice.supports if self.refusal(support, relation) is None)

    @cached_method
    def frontier(self, relation: _Relation) -> tuple[_LocalSupport, ...]:
        """Every support that extends the prefix — what a walk reads; a draw never asks for it."""
        return tuple(support for choice in self.compatible(relation) for support in self.admitted(choice, relation))

    def _check_stage_pin(self) -> None:
        """A hand-pinned non-direct transport no support resolves is a wrong spelling, not an empty pool:
        raised with the rule's own message the first time a prefix reads this site, and with the reason of the pinned
        tile where that one left nothing to copy for."""
        problem = self.problem
        pinned = None if self.stage_key is None else problem.row.get(self.stage_key)
        if pinned and problem.loud_pins and problem.validate_pins and not any(choice.supports for choice in self.choices):
            named = self._named("TILE")
            why = pin_refusal(classic_node_key(problem.tile, "TILE", self.id), named) if named else None
            tile = f": TILE={named} is refused: {why}" if why else ""
            raise ValueError(f"STAGE pin {pinned!r} does not resolve for this contraction{tile}")

    def _check_tile_pin(self) -> None:
        """A hand pin naming this site (``TILE@<route>``) and a tile the site does not offer is a wrong pin, not an
        empty pool: raised with the rule's own reason the first time a prefix reads this site. An empty site would
        leave the walk to try every prefix of the other sites before it found no schedule. A bare ``TILE`` names no
        site: it reaches every kernel, and one that cannot take it empties its site. A row the compile follows is not
        a hand pin."""
        problem = self.problem
        named = self._named("TILE")
        if named is None or not (problem.loud_pins and problem.validate_pins):
            return
        key = classic_node_key(problem.tile, "TILE", self.id)
        if key == "TILE" or problem.followed(key) or any(choice.tile.spell() == named for choice in self.nodes):
            return
        raise ValueError(f"TILE pin {key}={named} is not offered at this site: {pin_refusal(key, named) or 'the site does not offer it'}")


@dataclass(frozen=True, eq=False)
class ClassicKernelSite(Site[ClassicSchedule]):
    """The kernel-level factor: the worker inventory and raster, spelled bare (``WORK``, ``RASTER``), and the
    storage of the state the kernel carries between steps (``STAGE`` at the carrying fold's route). Its catalog
    is what the node sites' choices imply, so it is the last site."""

    problem: ClassicProblem

    @cached_property
    def keys(self) -> tuple[str, ...]:
        tile = self.problem.tile
        return ("WORK", "RASTER", *classic_state_tile_keys(tile), *classic_state_keys(tile))

    @cached_property
    def kernels(self) -> tuple[KernelSchedule, ...]:
        """The kernel choices, those that keep buffers in shared memory with one choice of buffers each: every
        inventory, raster and storage the kernel may take (:meth:`offered` has every choice of buffers)."""
        return tuple(self._each(lambda: islice(self._held(), 1)))

    def offered(self) -> Iterator[KernelSchedule]:
        """Every kernel choice, a choice of the buffers shared memory holds at a time: a pool is walked, never built."""
        return self._each(self._held)

    def drawn(self, rng: random.Random) -> Iterator[KernelSchedule]:
        """The kernel choices, those that keep buffers in shared memory with one draw of the buffers each: of the ones
        that may be there, each as likely as not, while they fit."""
        return self._each(partial(self._drawn, rng))

    def offers(self, kernel: KernelSchedule) -> bool:
        """Whether :meth:`offered` has ``kernel``."""
        if not kernel.held:
            return kernel in self._unshared
        named, free = self._shareable
        return (
            replace(kernel, state=Stage.direct(), held=frozenset()) in self._sharing
            and named <= kernel.held <= named | set(free)
            and self._fits(kernel.held)
        )

    @cached_property
    def bound(self) -> int:
        """At most how many kernel choices there are."""
        return len(self._unshared) + len(self._sharing) * (2 ** len(self._shareable[1]) if any(self._shareable) else 0)

    def _each(self, held: Callable[[], Iterable[frozenset[str]]]) -> Iterator[KernelSchedule]:
        states = self._states
        for work in self._works:
            for raster in self._rasters:
                for state in states:
                    if state == _SHARED:
                        yield from (KernelSchedule(work, raster, state, held=each) for each in held() if holds_state(work, raster))
                    elif state != _RESIDENT:
                        yield KernelSchedule(work, raster, state)
        if _RESIDENT in states:
            yield from self._in_registers()

    @cached_property
    def _unshared(self) -> frozenset[KernelSchedule]:
        return frozenset(kernel for kernel in self.kernels if not kernel.held)

    @cached_property
    def _sharing(self) -> frozenset[KernelSchedule]:
        """The kernel choices that may keep buffers in shared memory, none of them there."""
        return frozenset(replace(kernel, state=Stage.direct(), held=frozenset()) for kernel in self.kernels if kernel.held)

    @cached_property
    def _shareable(self) -> tuple[frozenset[str], tuple[str, ...]]:
        """The buffers of the kernel's own the row keeps in shared memory, and the others that may be there: each one
        a block's room holds alone (:attr:`ClassicProblem.state_bytes`). A bare pin takes every one of them."""
        problem, spelled = self.problem, _SHARED.spell()
        bytes_, bare = problem.state_bytes, problem.bare_pins.get("STAGE")
        keyed = dict(zip(problem.tile.state_routes, classic_state_keys(problem.tile), strict=True))
        if bare is not None and not any(key in problem.row for key in keyed.values()):
            return frozenset(bytes_) if bare == spelled else frozenset(), ()
        named = {route: problem.row.get(key) for route, key in keyed.items()}
        taken = frozenset(route for route in bytes_ if named[route] == spelled)
        return taken, tuple(route for route in bytes_ if route not in taken and named[route] != Stage.direct().spell())

    def _fits(self, held: Iterable[str]) -> bool:
        return sum(self.problem.state_bytes[route] for route in held) <= self.problem.target.max_dynamic_smem

    def check_shared_pins(self) -> None:
        """Hand pins that keep buffers in shared memory by name (``STAGE@<buffer>=d1/smem``) and together ask for more
        than a block has, or stand beside a ``WORK`` that shares out no sweep, are a wrong row, not an empty pool:
        raised with the reason the first time a prefix reads a site. Left to the last site, which this is, they would
        have the walk try every prefix of the others. The key names the buffer by its content, so the row is wrong for
        a piece of a cut too. A bare ``STAGE`` names no buffer, and a row the compile follows is not a hand pin."""
        problem, taken = self.problem, self._shareable[0]
        if not (taken and problem.loud_pins and any(key in problem.row for key in classic_state_keys(problem.tile))):
            return
        if not self._fits(taken):
            total, room = sum(problem.state_bytes[route] for route in taken), problem.target.max_dynamic_smem
            sizes = ", ".join(f"{route} {problem.state_bytes[route]}" for route in sorted(taken))
            raise ValueError(f"the STAGE pins keep {total} bytes in shared memory, and a block has {room}: {sizes}")
        if problem.work is not None and not holds_state(problem.work, Raster()):
            raise ValueError(f"the STAGE pins keep buffers in shared memory, which takes a WORK of threads, not {problem.work.spell()!r}")

    def _held(self) -> Iterator[frozenset[str]]:
        """Each choice of the buffers shared memory holds together, the most first."""
        named, free = self._shareable
        for count in range(len(free), -1, -1):
            for more in combinations(free, count):
                if (held := named | set(more)) and self._fits(held):
                    yield held

    def _drawn(self, rng: random.Random) -> Iterator[frozenset[str]]:
        named, free = self._shareable
        held = set(named)
        for route in rng.sample(free, len(free)):
            if self._fits((*held, route)) and (len(free) == 1 or rng.random() < 0.5):
                held.add(route)
        if not held and free:
            held.add(rng.choice(free))
        if held and self._fits(held):
            yield frozenset(held)

    def _in_registers(self) -> tuple[KernelSchedule, ...]:
        """The kernel choices that keep the state in registers: warps to a CTA and a fragment geometry the state's
        shape gives (:attr:`ClassicProblem.state_tiles`). The atoms are under the precision policy of any product: one
        of 16-bit operands rounds a product of f32 values, and a narrow accumulator has a gate of its own. Where the
        policy takes no atom of f32 operands that rounds them, the one that splits each operand is offered, which a
        product elsewhere gets by name alone. A row that names a geometry gets it whatever the policy."""
        problem = self.problem
        (key,) = classic_state_tile_keys(problem.tile)
        rounded = () if problem.allow_f32_as_bf16 else _rounding_state_atoms(problem.tile, problem.target)
        named = problem.row.get(key) or (problem.bare_pins.get("TILE") if self._states == (_RESIDENT,) else None)
        pinned = problem.row.get("WORK")
        return tuple(
            KernelSchedule(work, Raster.parse(""), _RESIDENT, tile)
            for work in (Work.parse(f"w{warps}x1") for warps in (1, 2, 4, 8))
            if pinned is None or work.spell() == pinned
            for tile in problem.state_tiles
            if tile.spell() == named
            or not named
            and tile.atom.name not in rounded
            and not (tile.atom.row_only and problem.allow_tf32)
            and _atom_policy_ok(tile.atom, problem)
        )

    @cached_property
    def _states(self) -> tuple[Stage, ...]:
        """The storages the row leaves the kernel, of :attr:`ClassicProblem.state_stages`: shared memory where some
        buffer may be there, global memory where the row keeps none there."""
        keys = classic_state_keys(self.problem.tile)
        catalog = self.problem.state_stages
        if not keys:
            return catalog
        spelled = {stage.spell(): stage for stage in catalog}
        if (bare := self.problem.bare_pins.get("STAGE")) is not None and not any(key in self.problem.row for key in keys):
            # A bare pin names one site of the kernel: the states offer its value beside direct, and
            # ``unrealized_bare_pin`` asks the completed schedule which site carried it.
            return tuple(dict.fromkeys(stage for stage in (Stage.direct(), spelled.get(bare, Stage.direct())) if stage in catalog))
        # A value no state takes (an operand transport published to every kernel) names another site.
        ours = {stage.spell() for stage in _STATE_STAGES}
        for route, key in zip(self.problem.tile.state_routes, keys, strict=True):
            named = self.problem.row.get(key)
            offered = named in spelled and (named != _SHARED.spell() or route in self.problem.state_bytes)
            if named in ours and not offered and self.problem.strict(key):
                return ()
        if _SHARED in catalog:
            taken, free = self._shareable
            return tuple(stage for stage in catalog if (not taken if stage != _SHARED else taken or free))
        named = self.problem.row.get(keys[0])
        return (spelled[named],) if named in spelled else catalog

    def _inventories(self) -> Iterator[Work]:
        for site in self.problem.node_sites:
            for choice in site.nodes:
                work = derive_inventory((choice.tile,), coop=choice.reduce.coop if isinstance(choice, ReductionSchedule) else 1)
                if work is not None:
                    yield work

    def _packed(self) -> set[Work]:
        # Several cells of a warp-wide cooperative reduce in one CTA (:func:`packed_works`).
        return {
            packed
            for site in self.problem.node_sites
            for choice in site.nodes
            if isinstance(choice, ReductionSchedule) and choice.reduce.coop > 1 and not choice.reduce.coop_transposed
            for packed in packed_works(Work(kind="thread", units=(choice.reduce.coop, 1)))
        }

    def _sweep_widths(self) -> set[Work]:
        # A kernel whose work IS its output sweep — a bare elementwise map or a placement residual
        # whose reduction sites stay serial — otherwise has one worker per output cell with the
        # sweep serial inside it. Offer the widths a cooperative reduction would, so each sibling
        # sweep can be split across workers (``_factor`` distributes it through ``_lane_close``).
        # This widens only the worker inventory; the grid stays the cell count.
        tile = self.problem.tile
        return set(output_sweep_works(tile))

    @cached_property
    def _works(self) -> tuple[Work, ...]:
        def catalog() -> tuple[Work, ...]:
            domain = {Work(), *self._inventories(), *self._sweep_widths(), *self._packed()}
            return tuple(
                sorted(
                    {
                        Work(kind=work.kind, units=work.units, producer=producer)
                        for work in domain
                        for producer in (producer_band_moves() if work.kind == "warp" else (0,))
                    },
                    key=lambda work: work.spell(),
                )
            )

        def allowed(work: Work) -> bool:
            if work.producer and (work.kind != "warp" or work.producer not in producer_band_moves()):
                return False
            bare = Work(kind=work.kind, units=work.units)
            return (
                bare == Work()
                or bare in self._sweep_widths()
                or bare in self._packed()
                or any(inventory == bare for inventory in self._inventories())
            )

        named = self.problem.row.get("WORK")
        if named is not None:
            work = self.problem.work
            if work is not None and allowed(work):
                return (work,)
            if self.problem.strict("WORK"):
                return ()
        return catalog()

    @cached_property
    def _rasters(self) -> tuple[Raster, ...]:
        tile = self.problem.tile
        values = raster_moves() if any(view.as_contraction() is not None for view in tile.views) else ("",)
        named = self.problem.row.get("RASTER")
        if named is not None:
            if named in values:
                return (Raster.parse(named),)
            if self.problem.strict("RASTER"):
                return ()
        # A transposed raster is never the catalog's own offer: it is taken only where a row names
        # it, the reading the restriction gave the ``gn`` values.
        return tuple(Raster.parse(value) for value in values if not value.startswith("gn"))


@dataclass(frozen=True, eq=False)
class ClassicProblem(ScheduleProblem[ClassicSchedule]):
    """``p + t`` and the row: one unscheduled ``TileOp``, its target, and the knob row whose
    values the sites offer where it names them. The precision policy and the pin
    reading (``validate_pins``: a named value the site cannot take empties it, else the site keeps
    its catalog — the reading a row published across peer kernels takes) are the problem's
    parameters, because they change what a site offers."""

    tile: TileOp
    target: Context
    row: Mapping[str, str] = field(default_factory=frozendict)
    allow_f16_accumulate: bool = True
    allow_fp8: bool = True
    allow_tf32: bool = True
    #: Whether a product of f32 operands is offered the bf16 atoms, each operand rounded to bf16 in its fill. Those
    #: cells stage through the compute fill alone, so a problem built with no policy keeps the copy stages' catalog.
    allow_f32_as_bf16: bool = False
    validate_pins: bool = True
    #: A split's finalize tolerates a bare WORK / RASTER / REDUCE pin its own domain cannot take:
    #: it may name the partial's row, so the finalize keeps its catalog instead of offering nothing.
    tolerate_kernel_pins: bool = False
    #: The kernel's paged buffers, ``{name: (axis, page, bound)}`` — the graph's ``cuda.paged_buffers``
    #: hint, which the lowering virtualizes into a page table. No fixed base address stands behind
    #: such an operand, so the stage catalog keeps the transports that need one off it
    #: (:func:`~.refusals._paged_transports`).
    paged: Mapping[str, tuple[int, int, int | None]] = field(default_factory=frozendict)
    #: The fragment geometries a state in registers may take, offered on the state's shape alone: a step the
    #: fragments cannot evaluate declines the row where it is lowered. Empty where :attr:`state_stages` holds no
    #: register storage.
    state_tiles: tuple[Tile, ...] = ()
    #: The storages the kernel's own buffers may take. Direct is global memory: one launch for a kernel that runs its
    #: steps itself, a launch a step for the kernel launched once a step. Shared memory keeps buffers of
    #: :attr:`state_bytes` at the cells a block holds, registers the state of a kernel launched once a step where
    #: :attr:`state_tiles` offers a geometry.
    state_stages: tuple[Stage, ...] = (Stage.direct(),)
    #: The buffers of the kernel's own a block's shared memory has room for alone, by route, and the bytes each takes.
    state_bytes: Mapping[str, int] = field(default_factory=frozendict)
    #: Row keys whose values must be accepted exactly. Strict replay adds only the keys it supplies,
    #: leaving unrelated inherited pins under their original published-row reading.
    _strict_row_keys: frozenset[str] = frozenset()
    #: Row keys a descent supplied rather than the hand pins the fork was built with. Such a row is
    #: evidence, and evidence obeys the precision policy: only a hand pin authors a tile past it.
    _followed_row_keys: frozenset[str] = frozenset()
    #: Whether a named value the rules refuse outright — a warp-group tile its grid cannot feed, a
    #: transport the card cannot run, a stage no support resolves — is an error naming the rule.
    #: True for a hand pin, which is wrong wherever it is published; ``with_row`` turns it off, since
    #: a row a descent follows is answered by an empty site and the caller re-decides.
    loud_pins: bool = True
    #: What :meth:`derived` has derived so far, one table for a problem and every ``replace`` of it that keeps its tile.
    _derived: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "row", frozendict({str(key): str(value) for key, value in self.row.items()}))

    def derived[T](self, key: tuple, derive: Callable[[], T]) -> T:
        """``derive()``, once for this problem and every problem narrowed from it. ``key`` names a derivation that
        reads the tile and the card, never the row, the precision policy or the pages — a node choice's supports, its
        placement, its transports, a site's plans and reductions — so a narrowed problem reads its root's: the
        schedule fork narrows the walk's problem to the pins and the regime (``_row.kernel_offers``), a draw narrows
        the fork's to every golden row of the card (``PoolSample.draw``)."""
        if key not in self._derived:
            self._derived[key] = derive()
        return self._derived[key]

    def strict(self, key: str) -> bool:
        """Whether a named value at ``key`` the site cannot take empties the site (else the site
        keeps its catalog): pins are validated, and a bare kernel-family pin is not tolerated."""
        return key in self._strict_row_keys or (
            self.validate_pins and not (self.tolerate_kernel_pins and key in ("WORK", "RASTER", "REDUCE"))
        )

    def _exact(self, key: str) -> bool:
        """Whether strict replay supplied this exact row key."""
        return key in self._strict_row_keys and key in self._followed_row_keys

    def with_row(self, row: Mapping[str, str], *, strict: bool = False) -> ClassicProblem:
        supplied = {str(key): str(value) for key, value in row.items()}
        strict_row_keys = self._strict_row_keys | supplied.keys() if strict else self._strict_row_keys
        # ``self.row`` is the live hand-pin restriction installed when the schedule fork was
        # built. A measured/prior row narrows that fork to one leaf, but cannot overwrite the
        # restriction: hard pins are authoritative over every ranking source.
        followed = self._followed_row_keys | {key for key in supplied if key not in self.row}
        return replace(
            self,
            row=frozendict({**supplied, **self.row}),
            _strict_row_keys=frozenset(strict_row_keys),
            _followed_row_keys=frozenset(followed),
            loud_pins=False,
        )

    def followed(self, key: str) -> bool:
        """Whether the row's value at ``key`` (or its bare family) came from a descent, not a hand pin."""
        return bool({key, key.partition("@")[0]} & self._followed_row_keys)

    @cached_property
    def node_sites(self) -> tuple[ClassicNodeSite, ...]:
        return tuple(ClassicNodeSite(self, site) for site in self.tile.node_sites)

    @cached_method
    def settled_run(self, order: tuple[NodeId, ...], position: int) -> ClassicSchedule | None:
        """The choices of the settled sites (:attr:`ClassicNodeSite.settled`) that stand next to each other in
        ``order`` from ``position`` on, ``None`` where the site there has a choice."""
        nodes: dict[NodeId, NodeSchedule] = {}
        edges: dict[EdgeSite, EdgeSchedule] = {}
        for site in order[position:]:
            if (support := self.node_site(site).settled) is None:
                break
            nodes[site] = support.node
            edges.update(support.edges)
        return Schedule(None, nodes, edges) if nodes else None

    @cached_property
    def kernel_site(self) -> ClassicKernelSite:
        return ClassicKernelSite(self)

    @cached_property
    def sites(self) -> tuple[Site[ClassicSchedule], ...]:
        return (*self.node_sites, self.kernel_site)

    @cached_method
    def node_site(self, site: NodeId) -> ClassicNodeSite:
        return self.node_sites[self.tile.node_sites.index(site)]

    @cached_property
    def work(self) -> Work | None:
        """The row's ``WORK`` inventory, the one every parsed site value decodes against."""
        named = self.row.get("WORK")
        if named is None:
            return None
        try:
            return Work.parse(named)
        except ValueError:
            return None

    @cached_property
    def allowed_works(self) -> frozenset[tuple[str, tuple[int, ...]]] | None:
        """The inventories a kernel may still take when the row names ``WORK`` — what lets a node
        pick that cannot reach it be refused before its subtree."""
        if "WORK" not in self.row:
            return None
        return frozenset((kernel.work.kind, kernel.work.units) for kernel in self.kernel_site.kernels)

    @cached_method
    def atoms_of(self, site: NodeId) -> tuple[str, ...]:
        """The tensor-core atoms the static facts allow at one contraction site."""
        return self.derived(("atoms", site), lambda: _warp_atoms(self.tile, self.target, self.tile.sites[site].node))

    @cached_method
    def policy_atoms(self, site: NodeId) -> tuple[str, ...]:
        """The atoms a row a descent follows may deploy: :meth:`atoms_of` under the precision policy."""
        rounded = () if self.allow_f32_as_bf16 else _f32_as_bf16_atoms(self.tile, self.target, self.tile.sites[site].node)
        return tuple(name for name in self.atoms_of(site) if name not in rounded and _atom_policy_ok(ATOM_REGISTRY[name], self))

    def catalog_atoms(self, site: NodeId) -> tuple[str, ...]:
        """The atoms the unpinned catalog offers: :meth:`policy_atoms` less the cells only a row or a pin names."""
        return tuple(name for name in self.policy_atoms(site) if not ATOM_REGISTRY[name].row_only)

    @cached_property
    def bare_pins(self) -> frozendict[str, str]:
        """The bare pins of ambiguous families: a family key the row spells while this kernel
        spells the family at routes alone (several sites, or a carried state, whose key is always its route).
        Such a pin names ONE site — some site carries the value and every other is OFF — so each site offers
        the value beside OFF, and :meth:`unrealized_bare_pin` asks the completed schedule which site carried it."""
        keys = {key for site in self.node_sites for key in site.keys} | set(self.kernel_site.keys)
        return frozendict(
            {
                family: value
                for family in ("TILE", "REDUCE", "STAGE")
                if (value := self.row.get(family)) is not None
                and family not in keys
                and any(key.partition("@")[0] == family for key in keys)
            }
        )

    def bare_value(self, family: str, keys: tuple[str, ...]) -> str | None:
        """The bare pin that reaches a site spelling ``family`` at a scoped key, or ``None``."""
        value = self.bare_pins.get(family)
        if value is None or not any(key.partition("@")[0] == family for key in keys):
            return None
        return value

    def unrealized_bare_pin(self, schedule: ClassicSchedule) -> str | None:
        """Why a completed schedule leaves a bare pin unrealized — the half of the bare reading
        a site cannot decide alone. A pin no site can offer is ignored unless pins are validated,
        the reading a row published across the peer kernels of a multi-kernel target takes."""
        for family, value in self.bare_pins.items():
            if not value or value in self._spelled(schedule, family).values():
                continue
            if (
                self.validate_pins
                or family in self._strict_row_keys
                or any(self._site_offers(site, family, value) for site in self.node_sites)
                or (family == "STAGE" and any(kernel.state.spell() == value for kernel in self.kernel_site.kernels))
            ):
                return f"bare {family} pin {value} is realized by no site of this kernel"
        return None

    @staticmethod
    def _site_offers(site: ClassicNodeSite, family: str, value: str) -> bool:
        if family == "STAGE":
            return any(choice.stage.spell() == value for choice in site.edges)
        if family == "TILE":
            return any(choice.tile.spell() == value for choice in site.nodes)
        return any(isinstance(choice, ReductionSchedule) and choice.reduce.spell() == value for choice in site.nodes)

    def _spelled(self, schedule: ClassicSchedule, family: str) -> dict[str, str]:
        tile = self.tile
        if family == "TILE":
            return {
                **{classic_node_key(tile, "TILE", site): schedule.nodes[site].tile.spell() for site in tile.family_sites["TILE"]},
                **dict.fromkeys(classic_state_tile_keys(tile), schedule.kernel.state_tile.spell()),
            }
        if family == "REDUCE":
            return {
                classic_node_key(tile, "REDUCE", site): node.reduce.spell()
                for site in tile.family_sites["REDUCE"]
                if isinstance(node := schedule.nodes[site], ReductionSchedule)
            }
        return {
            **{classic_stage_key(tile, edge): schedule.edges[edge].stage.spell() for edge in tile.stage_edges},
            **{key: schedule.kernel.storage(route).spell() for route, key in zip(tile.state_routes, classic_state_keys(tile), strict=True)},
        }

    @cached_property
    def warp_eligible(self) -> bool:
        """Whether any site's catalog holds a warp plan — the offered space's own property."""
        return any(site.warp_eligible for site in self.node_sites)

    @cached_property
    def bound(self) -> int:
        size = self.kernel_site.bound
        for site in self.node_sites:
            incident = len(self.tile.incident_edges[site.id])
            size *= len(site.nodes) * (len(site.edges) ** incident)
        return size


def site_offers(problem: ClassicProblem) -> dict[str, tuple[str, ...]]:
    """Each key the kernel's classic schedule spells (:func:`~.schedule.classic_keys`) with the values its site's own
    catalog offers in ``problem``, never the composed space."""
    tile, kernels = problem.tile, problem.kernel_site.kernels

    def offer(values) -> tuple[str, ...]:
        return tuple(sorted({value.spell() for value in values}))

    offers = {"WORK": offer(kernel.work for kernel in kernels), "RASTER": offer(kernel.raster for kernel in kernels)}
    for site in problem.node_sites:
        if site.id in tile.family_sites["TILE"]:
            offers[classic_node_key(tile, "TILE", site.id)] = offer(choice.tile for choice in site.nodes)
        if site.id in tile.family_sites["REDUCE"]:
            offers[classic_node_key(tile, "REDUCE", site.id)] = offer(c.reduce for c in site.nodes if isinstance(c, ReductionSchedule))
        if site.stage_key is not None:
            offers[site.stage_key] = offer(choice.stage for choice in site.edges)
    offers.update(dict.fromkeys(classic_state_tile_keys(tile), offer(kernel.state_tile for kernel in kernels)))
    shared = {_SHARED} if any(kernel.held for kernel in kernels) else set()
    unshared = {kernel.state for kernel in kernels if not kernel.held}
    for route, key in zip(tile.state_routes, classic_state_keys(tile), strict=True):
        offers[key] = offer(unshared | (shared if route in problem.state_bytes else set()))
    return offers
