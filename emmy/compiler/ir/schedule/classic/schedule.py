"""What a classic schedule is written in: the kernel, node and edge choice types, the sites' wire spellings and
keys, and ``ClassicSchedule`` — this family's filling of the generic :class:`~emmy.compiler.ir.schedule.base.Schedule`.

Which of these values a site may actually take is the sites' business (``classic.sites``); this module only says
what they are and how each one is spelled."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from emmy.compiler.ir.schedule.base import Schedule
from emmy.compiler.ir.schedule.catalog import coop_reduce_moves
from emmy.compiler.ir.schedule.choices import Raster, Reduce, Stage, Tile, Work
from emmy.compiler.ir.schedule.views import EdgeSite, NodeId

CLASSIC_FAMILIES = ("TILE", "REDUCE", "STAGE")


def node_id_spelling(node_id: NodeId) -> str:
    """Return one node identity's canonical wire spelling."""
    if type(node_id) is not int or node_id < 0:
        raise ValueError(f"node id must be a non-negative integer, got {node_id!r}")
    return f"n{node_id}"


def parse_node_id(value: str) -> NodeId:
    """Parse one canonical node identity."""
    if not value.startswith("n") or not value[1:].isdigit() or str(int(value[1:])) != value[1:]:
        raise ValueError(f"node id must be n<ordinal>, got {value!r}")
    return int(value[1:])


def edge_site_spelling(edge: EdgeSite) -> str:
    """Return one consumer operand position's canonical wire spelling."""
    if not _is_edge_site(edge):
        raise ValueError(f"edge site must be a (node id, operand) pair, got {edge!r}")
    return f"{node_id_spelling(edge[0])}.e{edge[1]}"


def parse_edge_site(value: str) -> EdgeSite:
    """Parse one canonical consumer operand position."""
    node, separator, operand = value.partition(".e")
    if separator != ".e" or not operand.isdigit() or str(int(operand)) != operand:
        raise ValueError(f"edge site must be n<ordinal>.e<operand>, got {value!r}")
    return parse_node_id(node), int(operand)


def _is_node_id(node_id: NodeId) -> bool:
    return type(node_id) is int and node_id >= 0


def _is_edge_site(edge: EdgeSite) -> bool:
    return isinstance(edge, tuple) and len(edge) == 2 and _is_node_id(edge[0]) and type(edge[1]) is int and edge[1] >= 0


@dataclass(frozen=True, slots=True)
class KernelSchedule:
    """Kernel-scoped choices: the worker inventory, the raster, and where the kernel keeps the buffers of its own —
    direct (global memory, in one launch), ``serial`` (global memory, one launch per step), shared memory
    (``d1/smem``: the buffers ``held`` names by their routes, the others in global memory) or registers (``d1/reg``:
    the state in the fragments ``state_tile`` spells, one warp to sixteen rows; the step's own sites then take no
    choice)."""

    work: Work
    raster: Raster
    state: Stage = field(default_factory=Stage.direct)
    state_tile: Tile = field(default_factory=Tile)
    held: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.work, Work) or not isinstance(self.raster, Raster) or not isinstance(self.state, Stage):
            raise TypeError("classic kernel choices must be Work, Raster and Stage values")
        if not isinstance(self.state_tile, Tile) or (self.state.transport == "reg") != self.state_tile.is_tiled:
            raise TypeError("a carried state has fragment geometry exactly when registers hold it")
        if (self.state.transport == "smem") != bool(self.held):
            raise TypeError("a kernel names the buffers shared memory holds exactly when it holds any")

    def storage(self, route: str) -> Stage:
        """Where the buffer of the kernel's own at ``route`` is kept."""
        return Stage.direct() if self.held and route not in self.held else self.state


@dataclass(frozen=True, slots=True)
class ProjectionSchedule:
    """The choices of a projection node."""

    tile: Tile

    def __post_init__(self) -> None:
        if not isinstance(self.tile, Tile):
            raise TypeError("classic projection TILE must be an unplaced Tile choice")


@dataclass(frozen=True, slots=True)
class ReductionSchedule:
    """The choices of a reduction node, including a contraction-capable reduction."""

    tile: Tile
    reduce: Reduce

    def __post_init__(self) -> None:
        if not isinstance(self.tile, Tile):
            raise TypeError("classic reduction TILE must be an unplaced Tile choice")
        if not isinstance(self.reduce, Reduce):
            raise TypeError("classic reduction REDUCE must be a Reduce choice")


NodeSchedule = ProjectionSchedule | ReductionSchedule


@dataclass(frozen=True, slots=True)
class EdgeSchedule:
    """The transport choice of one operand use."""

    stage: Stage

    def __post_init__(self) -> None:
        if not isinstance(self.stage, Stage):
            raise TypeError("classic edge STAGE must be a Stage choice")


type ClassicSchedule = Schedule[KernelSchedule, NodeSchedule, EdgeSchedule]


def classic_node_key(sites, family: str, site: NodeId) -> str:
    """Return the canonical key for one node-scoped classic family: bare when the family has one
    applicable site on this kernel, else ``FAMILY@<route>`` — the site's route from the root in the
    tree-path grammar (``TILE@map.1/twist.1/inner``), the spelling placement keys use too."""
    family_sites = sites.family_sites.get(family)
    if family_sites is None:
        raise ValueError(f"{family} is not a classic node family")
    if site not in family_sites:
        raise ValueError(f"{sites.sites[site].path} is not a {family} site")
    alone = len(family_sites) == 1 and not (family == "TILE" and sites.resident_state is not None)
    return family if alone else f"{family}@{sites.sites[site].path}"


def classic_keys(tile_op) -> tuple[str, ...]:
    """The row keys a kernel's classic schedule spells, in canonical encoding order: the kernel's ``WORK`` and
    ``RASTER``, one ``TILE`` and one ``REDUCE`` key per site of the family, one ``STAGE`` key per staged consumer and
    one per carried state."""
    stage_consumers = tuple(dict.fromkeys(edge[0] for edge in tile_op.stage_edges))
    return (
        "WORK",
        "RASTER",
        *(classic_node_key(tile_op, "TILE", site) for site in tile_op.family_sites["TILE"]),
        *(classic_node_key(tile_op, "REDUCE", site) for site in tile_op.family_sites["REDUCE"]),
        *(classic_stage_key(tile_op, next(edge for edge in tile_op.stage_edges if edge[0] == site)) for site in stage_consumers),
        *classic_state_tile_keys(tile_op),
        *classic_state_keys(tile_op),
    )


def unspelled(offers: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    """The keys of ``offers`` (``sites.site_offers``) a row does not spell, each with the one value its site offers: a
    site with one legal value spells no key, and a row says what it takes there by saying nothing."""
    return {key: offer[0] for key, offer in offers.items() if len(offer) == 1}


def classic_stage_key(sites, edge: EdgeSite) -> str:
    """Return the canonical key for one staged consumer: bare for one consumer, else its route."""
    if edge not in sites.stage_edges:
        raise ValueError(f"{edge_site_spelling(edge)} is not a STAGE edge")
    consumers = tuple(dict.fromkeys(candidate[0] for candidate in sites.stage_edges))
    return "STAGE" if len(consumers) == 1 and not sites.state_routes else f"STAGE@{sites.sites[edge[0]].path}"


def classic_state_keys(sites) -> tuple[str, ...]:
    """The canonical key of each carried state's storage: the state's content (:attr:`TileOp.state_routes`), never
    bare, so a state is spelled one way whatever storage it takes, whichever term of its kernel takes it and whatever
    its buffer is named."""
    keys = tuple(f"STAGE@{route}" for route in sites.state_routes)
    if taken := {f"STAGE@{sites.sites[edge[0]].path}" for edge in sites.stage_edges} & set(keys):
        raise ValueError(f"a carried state and a staged consumer share the key {sorted(taken)[0]}")
    return keys


def classic_state_tile_keys(sites) -> tuple[str, ...]:
    """The key of the fragment geometry of a state registers can hold (:attr:`TileOp.resident_state`): ``TILE`` at
    the state's route, bare when the step has no ``TILE`` site of its own."""
    if sites.resident_state is None:
        return ()
    return ("TILE",) if not sites.family_sites["TILE"] else (f"TILE@{sites.state_routes[0]}",)


def holds_state(work: Work, raster: Raster) -> bool:
    """Whether a kernel under this inventory can keep buffers of its own in shared memory: the threads of a block share
    out the sweeps of one cell of the grid."""
    return work.kind == "thread" and work.count > 1 and raster.is_direct


def binds_root(choice: ProjectionSchedule | ReductionSchedule) -> bool:
    """Whether the kernel binder builds around this node: an output tile, or a reduce that claims
    a worker inventory. ``TILE`` and ``REDUCE`` both select the root the binder builds around, so
    the offer and the binder read one predicate."""
    return choice.tile.is_tiled or (isinstance(choice, ReductionSchedule) and (choice.reduce.coop > 1 or choice.reduce.reg > 1))


def is_off(choice: ProjectionSchedule | ReductionSchedule) -> bool:
    """Whether this node takes no choice: no tile, and a fold that runs serially."""
    return not choice.tile.spell() and not (isinstance(choice, ReductionSchedule) and choice.reduce.spell())


#: Threads in a CTA that packs cells of a warp-wide cooperative reduce (``WORK=t<coop>x<cells>``).
PACKED_CTA_THREADS = 128


def packed_works(work: Work | None) -> frozenset[Work]:
    """The inventory that packs several cells of a cooperative reduce into one CTA.

    A cooperative reduce launches one CTA per output cell, ``coop`` threads each. When ``coop`` is
    at most a warp, its combine is a lane butterfly that never leaves the cell's lanes, so the
    launch can stack cells in one CTA (``t<coop>x<cells>``, ``PACKED_CTA_THREADS`` threads): the
    flat thread decode already hands consecutive cells to consecutive lane groups. At a 128-wide
    row the one-cell CTA is 32 or 64 threads, and the launch pays per CTA."""
    if work is None or work.kind != "thread" or work.units[1] != 1 or not 1 < work.units[0] <= 32:
        return frozenset()
    return frozenset({Work(kind="thread", units=(work.units[0], PACKED_CTA_THREADS // work.units[0]))})


def output_sweep_works(tile_op, nodes=()) -> frozenset[Work]:
    """The ``WORK`` values that may stripe the output sweeps of a kernel whose node choices ``nodes`` stay serial.

    The threads of a block share out each sweep, and every lane runs the rest of the body: a scalar store writes the
    same value from each, a state's scalar seed included, so an atomic store with no sweep, which would add once a
    lane, takes no width. A kernel is offered the widths where some store has a sweep, or where it runs its states
    itself and each round of its steps has the loops of a state's cells to share (:attr:`TileOp.own_buffers`). A
    single-cell kernel is no exception: its free loops are shared as any sweep is. The binder distributes a sweep only
    on its untiled, unpartitioned arm: a reduce it builds around (:func:`binds_root`) takes another, so a tiled or
    cooperative choice's inventory must agree through the ordinary compatibility relation instead, and a register
    fold, which claims none, leaves a sweep width beside it unread. A map's register strip is applied after that arm
    and keeps it.
    """
    own = () if tile_op.place.serial else tile_op.own_buffers
    specs = tile_op.output_specs
    if (
        any(isinstance(choice, ReductionSchedule) and binds_root(choice) for choice in nodes)
        or not (own or any(spec.sweep for spec in specs))
        or any(spec.write.atomic and not spec.sweep for spec in specs)
    ):
        return frozenset()
    return frozenset(Work(kind="thread", units=(move.coop, 1)) for move in coop_reduce_moves() if move.coop > 1)
