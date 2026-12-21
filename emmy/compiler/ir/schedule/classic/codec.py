"""The strict wire boundary of a classic schedule: ``ClassicScheduleCodec`` encodes an accepted schedule as
its canonical row and decodes one row into a typed schedule, validating through one context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from emmy.compiler.ir.atom import ATOM_REGISTRY
from emmy.compiler.ir.schedule.base import Schedule, ScheduleRefused
from emmy.compiler.ir.schedule.choices import Raster, Reduce, Stage, Tile, Work, resolve_site_tile
from emmy.compiler.ir.schedule.views import NodeId

from .context import ClassicScheduleContext
from .refusals import chunk_score_tile, shallowest_stage
from .schedule import (
    ClassicSchedule,
    EdgeSchedule,
    KernelSchedule,
    NodeSchedule,
    ProjectionSchedule,
    ReductionSchedule,
    classic_keys,
    classic_node_key,
    classic_stage_key,
    classic_state_keys,
    classic_state_tile_keys,
    node_id_spelling,
    unspelled,
)
from .sites import stage_resolver


class ClassicScheduleCodec:
    """Strict wire boundary for complete classic schedules.

    Kernel families are bare. A node family is bare when it has one applicable site and carries
    its site's route (``@map.1/twist.1/inner``) only when the family is ambiguous. STAGE is one
    transport decision per consumer node and one storage decision per carried state, under the same rule.
    Decoding accepts no aliases, missing direct values,
    or unknown fields.

    ``offers`` are the values each site offers (the kernel's walk, ``_row.kernel_offers``): a site with one spells no
    key (:func:`~.schedule.unspelled`), and a row that says nothing there takes that value. A value the site's catalog
    does not hold, which only a pin names, is spelled. With no ``offers`` (a scheduled op's own wire) every key is.
    """

    def __init__(self, context: ClassicScheduleContext, offers: Mapping[str, tuple[str, ...]] | None = None) -> None:
        if not isinstance(context, ClassicScheduleContext):
            raise TypeError("classic codec requires a ClassicScheduleContext")
        self.context = context
        self.tile_op = context.tile_op
        self._offers = offers
        every = classic_keys(self.tile_op)
        self._only = {key: value for key, value in unspelled(offers or {}).items() if key in every}
        self._key_order = tuple(key for key in every if key not in self._only)
        self._keys = frozenset(self._key_order)

    def on(self, context: ClassicScheduleContext) -> ClassicScheduleCodec:
        """This codec over ``context``, a narrowing of its own: the same keys."""
        return ClassicScheduleCodec(context, self._offers)

    def encode(self, schedule: ClassicSchedule) -> dict[str, str]:
        """Encode one accepted typed schedule in canonical scope order."""
        accepted = self.context.extend(schedule).schedule
        return self._encode(accepted)

    def _encode(self, schedule: ClassicSchedule) -> dict[str, str]:
        """Encode a schedule already accepted by this codec's context traversal."""
        return self._spelled(self._every(schedule))

    def _spelled(self, row: Mapping[str, str]) -> dict[str, str]:
        """``row`` less each key whose site offers one value, at that value."""
        return {key: value for key, value in row.items() if self._only.get(key) != value}

    def _every(self, schedule: ClassicSchedule) -> dict[str, str]:
        """Every key of the kernel's schedule, the keys a site with one value spells included."""
        row = {
            "WORK": schedule.kernel.work.spell(),
            "RASTER": schedule.kernel.raster.spell(),
        }
        for site in self.tile_op.family_sites["TILE"]:
            row[classic_node_key(self.tile_op, "TILE", site)] = schedule.nodes[site].tile.spell()
        for site in self.tile_op.family_sites["REDUCE"]:
            choice = schedule.nodes[site]
            assert isinstance(choice, ReductionSchedule)
            row[classic_node_key(self.tile_op, "REDUCE", site)] = choice.reduce.spell()
        stage_consumers = tuple(dict.fromkeys(edge[0] for edge in self.tile_op.stage_edges))
        for site in stage_consumers:
            edges = tuple(edge for edge in self.tile_op.stage_edges if edge[0] == site)
            stages = {schedule.edges[edge].stage for edge in edges}
            if len(stages) != 1:
                raise ValueError(f"{node_id_spelling(site)}: one STAGE value must cover every operand edge")
            row[classic_stage_key(self.tile_op, edges[0])] = stages.pop().spell()
        for key in classic_state_tile_keys(self.tile_op):
            row[key] = schedule.kernel.state_tile.spell()
        for route, key in zip(self.tile_op.state_routes, classic_state_keys(self.tile_op), strict=True):
            row[key] = schedule.kernel.storage(route).spell()
        return row

    def delta(self, before: ClassicScheduleContext, after: ClassicScheduleContext) -> dict[str, str]:
        """Encode the canonical row fields introduced by one compatibility step."""
        if any(context.tile_op != self.context.tile_op for context in (before, after)):
            raise ValueError("classic codec delta requires contexts for its problem")
        row = {}
        assert before.order is not None and after.order is not None
        for site in after.order[before.position : after.position]:
            node = after.node_choice(site)
            if site in after.tile_op.family_sites["TILE"]:
                row[after.node_key("TILE", site)] = node.tile.spell()
            if site in after.tile_op.family_sites["REDUCE"]:
                assert isinstance(node, ReductionSchedule)
                row[after.node_key("REDUCE", site)] = node.reduce.spell()
            staged = tuple(edge for edge in after.incident_edges(site) if edge in after.tile_op.stage_edges)
            if staged:
                choices = {after.edge_choice(edge) for edge in staged}
                if len(choices) == 1:
                    row[after.stage_key(staged[0])] = choices.pop().stage.spell()
        if after.work is not None:
            row["WORK"] = after.work.spell()
        return self._spelled(row)

    def decode(self, row: Mapping[str, str]) -> ClassicSchedule:
        """Decode one complete canonical row and reject every other key set or schedule."""
        schedule = self._parse(row)
        return self._validate_row(schedule, row)

    def _parse(self, row: Mapping[str, str]) -> ClassicSchedule:
        """Parse typed values before a reconstructed TileOp supplies materialization for validation."""
        self._check_keys(row)
        row = {**self._only, **row}

        work = Work.parse(row["WORK"])
        nodes: dict[NodeId, NodeSchedule] = {}
        for site in self.tile_op.node_sites:
            view = self.tile_op.views[site]
            reduce = None
            if view.axis is not None:
                reduce = Reduce.parse(row[classic_node_key(self.tile_op, "REDUCE", site)], work)
            # A map's strip never carries the worker inventory — the row's WORK is the kernel's
            # sweep width — so a projection site's spelling parses bare, as its catalog spells it.
            tile = (
                resolve_site_tile(
                    row[classic_node_key(self.tile_op, "TILE", site)],
                    work if reduce is not None else None,
                    reduce.coop if reduce is not None else 1,
                )
                if site in self.tile_op.family_sites["TILE"]
                else Tile()
            )
            nodes[site] = ProjectionSchedule(tile) if reduce is None else ReductionSchedule(tile, reduce)
        # Each buffer of the kernel's own is in shared memory or in global memory; any other storage is all of theirs.
        kept = dict(zip(self.tile_op.state_routes, (Stage.parse(row[key]) for key in classic_state_keys(self.tile_op)), strict=True))
        held = frozenset(route for route, stage in kept.items() if stage.transport == "smem")
        states = {stage for route, stage in kept.items() if route in held or not (held and stage.is_direct)} or {Stage.direct()}
        geometry = next((row[key] for key in classic_state_tile_keys(self.tile_op)), "")
        if len(states) != 1:
            raise ValueError("the storages a row names for the buffers of the kernel's own go together in no kernel")
        return Schedule(
            KernelSchedule(work, Raster.parse(row["RASTER"]), states.pop(), Tile.parse(geometry, work) if geometry else Tile(), held),
            nodes,
            {
                edge: EdgeSchedule(Stage.parse(row[classic_stage_key(self.tile_op, edge)]))
                if edge in self.tile_op.stage_edges
                else EdgeSchedule(Stage.direct())
                for edge in self.tile_op.edge_sites
            },
        )

    def canonical(self, row: Mapping[str, str]) -> dict[str, str]:
        """The canonical row of the kernel ``row`` builds: each value the kernel builder does not read set to the one
        the offer spells for that kernel — no tile and no transport below a reduce that does not fold the site
        (:attr:`TileOp.nested_tiles`), a chunked carrier's score as the chunk tier builds it
        (:func:`~.refusals.chunk_score_tile`), a ring at its shallowest depth the builder builds alike
        (:func:`~.refusals.shallowest_stage`), and, where the node choices realize no ``WORK`` or ``RASTER`` the row
        spells, the inventory they claim (none when they claim none) and the direct raster. A partial row (a hand pin)
        takes the site rewrites of the keys it spells alone. Raises ``ValueError`` (``ScheduleRefused`` among them)
        for a complete row that does not decode."""
        out = dict(row)
        unfolded = {site for (_, site), folded in self.tile_op.nested_tiles.items() if not folded}
        for site in self.tile_op.nested_sites:
            key = classic_node_key(self.tile_op, "TILE", site)
            value = out.get(key)
            if site in unfolded and value:
                out[key] = ""
            elif value and value.partition("/")[0] in ATOM_REGISTRY:  # the units ride WORK, which the spelling never reads
                out[key] = chunk_score_tile(Tile.parse(value, Work(kind="warp", units=(1, 1)))).spell()
            stage = next((classic_stage_key(self.tile_op, edge) for edge in self.tile_op.stage_edges if edge[0] == site), None)
            if stage in out:
                out[stage] = ""
        out = self._spelled(out)
        if not self._keys <= out.keys():
            return out
        parsed = self._parse(out)
        edges = dict(parsed.edges)
        for site, facts in self.tile_op.contractions.items():
            staged = [edge for edge in self.tile_op.incident_edges[site] if not edges[edge].stage.is_direct]
            if not staged or self.context.target is None:
                continue
            stage = edges[staged[0]].stage
            resolve = stage_resolver(self.tile_op, self.context.target, site, parsed.nodes[site])
            if (resolved := resolve(stage)) is not None and resolved.choice == stage:
                chunked = self.tile_op.sites[site].node.chunked()
                edges.update(dict.fromkeys(staged, EdgeSchedule(shallowest_stage(stage, resolved, facts.k_axis, chunked, resolve))))
        prefix = self.context.composed(Schedule(parsed.kernel, parsed.nodes, edges))
        # The row's kernel choice, then its raster where nothing it groups spans two blocks, then the inventory the
        # node choices claim: the first the prefix takes. The last raises for a row that does not decode.
        kernel = parsed.kernel
        raster = kernel.raster if kernel.raster.is_direct or kernel.raster.orient in prefix.rasters else Raster()
        picks = (kernel, replace(kernel, raster=raster), replace(kernel, raster=raster, work=prefix.work or Work()))
        for pick in picks[:-1]:
            try:
                return {**out, **self._encode(prefix.extend(Schedule(pick, {}, {})).schedule)}
            except ScheduleRefused:
                continue
        return {**out, **self._encode(prefix.extend(Schedule(picks[-1], {}, {})).schedule)}

    def _validate_row(self, schedule: ClassicSchedule, row: Mapping[str, str]) -> ClassicSchedule:
        """Validate a parsed schedule and its claimed canonical row exactly once."""
        accepted = self.context.extend(schedule).schedule
        canonical = self._encode(accepted)
        if dict(row) != canonical:
            raise ValueError("classic schedule row is not its typed schedule's canonical encoding")
        return accepted

    def _check_keys(self, row: Mapping[str, str]) -> None:
        """Require the codec's exact key set before parsing or validating values."""
        expected = self._keys
        actual = set(row)
        if missing := expected - actual:
            raise ValueError(f"classic schedule row is missing {', '.join(sorted(missing))}")
        if extra := actual - expected - {key for key in self._only if key in row and row[key] != self._only[key]}:
            raise ValueError(f"classic schedule row has unknown keys {', '.join(sorted(extra))}")

    def keys(self) -> tuple[str, ...]:
        """Return accepted keys in canonical encoding order."""
        return self._key_order
