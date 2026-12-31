r"""The geometry-free compute layer — node lowering and the structural reads.

A kernel's compute is one stored :class:`~emmy.compiler.ir.pure.fold.Fold`: a bare reduction, a
pure pointwise cell, or the zero-axis projection over another Fold. :func:`head` reaches the
iterating node through that projection, and every structural fact a pass dispatches on — its
derived role, reduce ``Axis``, and operand edges — comes directly from the tree. Reading those
facts off a synthesized nest is the inversion this module exists to prevent; :meth:`Fold.lower`
is for callers that consume a body.

This module holds the structural reads over a node tree — the cone seam (:func:`~emmy.compiler.ir.schedule.views.cone_seam`), the
iteration-space names (:func:`axis_names`) — plus the typed schedule accessor (:class:`Sched`). Lowering itself
has ONE spelling and it lives on the node: :meth:`Fold.lower` (a fold flattens through
:attr:`Fold.loop`, a wrapping projection appends its operand nests). Stored trees are already
resolved — a computed operand is an inline node on its edge, so there is no name-resolution step
ahead of a lowering walk."""

from __future__ import annotations

import math
from dataclasses import replace

from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.ir.address import digits_of, gmem_axis_step
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Var, promoted_dtype
from emmy.compiler.ir.pure.fold import (
    Fold,
)
from emmy.compiler.ir.schedule import PlacedTile, Reduce
from emmy.compiler.ir.schedule.classic import (
    ReductionSchedule,
    classic_node_key,
    classic_stage_key,
)
from emmy.compiler.ir.stmt import Accum, Assign, Body, Init, Let, Load, Loop, Select, Statement
from emmy.compiler.ir.tile.boundary import apply_output_specs
from emmy.compiler.ir.tile.path import UnknownSiteError, sites


def cone_stat_dtypes(pro: tuple, stats: tuple[str, ...], inputs) -> dict[str, object]:
    """The dtype each value bridged across the cone's K seam carries (:func:`cone_seam`).

    The prologue runs once per tile row and publishes its results through smem rows the cell reads
    back, so those rows are the only place a bridged value's dtype is declared. Declaring them all
    float would decide the CELL's arithmetic too: a value that crosses as an integer — a shift
    amount, a nibble mask — comes back f32, and the bit operations reading it have no f32 spelling.

    Typed the same way :func:`edge_dtypes` types an edge's results, over the prologue's flat stmt
    list. A name whose statement type carries no dtype is absent from the result; its row keeps the
    float default."""
    env: dict[str, object] = {}
    for stmt in pro:
        if isinstance(stmt, Load):
            tensor = inputs.get(stmt.input) if inputs else None
            env.update((name, tensor.dtype if tensor is not None else None) for name in stmt.names)
        elif isinstance(stmt, Assign):
            env[stmt.name] = assign_dtype(stmt, env)
        elif isinstance(stmt, (Init, Let)):
            env[stmt.name] = stmt.dtype
        else:
            env.update((name, None) for name in stmt.defines())
    return {nm: dt for nm in stats if (dt := env.get(nm)) is not None}


def assign_dtype(stmt: Assign, env: dict) -> object:
    """The dtype ``stmt`` computes at: its stamp, else the promotion of its value's named operands, node by node;
    ``None`` while an operand is untyped."""
    if stmt.dtype is not None:
        return stmt.dtype
    names = stmt.value.free_vars()
    if not names or not all(env.get(name) for name in names):
        return None
    return get_dtype(promoted_dtype(stmt.value, lambda name: env[name].name))


def edge_dtypes(edge, inputs, cache: dict[int, tuple] | None = None, scope: dict | None = None) -> tuple:
    """Infer an edge's result dtypes in the lexical scope where the edge occurs.

    A term is closed, so an edge types the same wherever it occurs: its values arrive positionally
    through its own operand edges, never from the scope around it. The ``cache`` is therefore keyed
    by object identity alone, and a shared node is typed once.
    """
    cache = {} if cache is None else cache
    # Identity alone: a term is CLOSED, so it captures nothing and its dtypes cannot depend on the
    # occurrence. Keying is valid while the tree is alive, which it is for every caller — each
    # holds the root across the walk.
    key = id(edge)
    if key in cache:
        return cache[key]
    if edge.as_slab() is not None:
        load = edge.as_slab().load
        tensor = inputs.get(load.input) if inputs else None
        result = (tensor.dtype if tensor is not None else None,) * len(load.names)
        cache[key] = result
        return result
    if not isinstance(edge, Fold):
        result = (None,) * len(edge.exposes)
        cache[key] = result
        return result

    env = dict(scope or {})
    for param, operand, index in edge.bindings:
        env[param] = edge_dtypes(operand, inputs, cache, env)[index]
    for stmt in edge.lift.body:
        if isinstance(stmt, Load):
            tensor = inputs.get(stmt.input) if inputs else None
            env.update((name, tensor.dtype if tensor is not None else None) for name in stmt.names)
        elif isinstance(stmt, Fold):
            env.update(zip(stmt.exposes, edge_dtypes(stmt, inputs, cache, env), strict=True))
        elif isinstance(stmt, Assign):
            env[stmt.name] = assign_dtype(stmt, env)
        elif isinstance(stmt, (Init, Let)):
            env[stmt.name] = stmt.dtype
        elif isinstance(stmt, Select):
            branch_dtypes = [env.get(branch.value) for branch in stmt.branches]
            env[stmt.name] = branch_dtypes[0] if branch_dtypes and all(dtype == branch_dtypes[0] for dtype in branch_dtypes) else None
        else:
            env.update((name, None) for name in stmt.defines())

    lifted = tuple(env.get(result) for result in edge.lift.results)
    if edge.axis is None:
        result = lifted
    else:
        carried = lifted[: len(edge.combine.results)]
        result = carried + tuple(env.get(name) for name in edge.exposes[len(carried) :])
    cache[key] = result
    return result


class Sched:
    """Read-only view of one kernel's schedule choices and materialization facts.

    Node families use stable integer identities; transport is keyed by consumer and operand.
    ``PLACE`` is structural and remains outside this view. A node outside the problem, or a family
    outside that node's classified schedule sum, fails loudly.
    """

    def __init__(self, tile, place=None, schedule=None, materialization=None) -> None:
        if not isinstance(getattr(tile, "op", None), Fold):
            raise TypeError("a schedule view reads a TileOp — it is the term's site index")
        self.tile = tile
        self.root = tile.op
        self.axis_of = tile.axis_of  # the kernel's axis table: a term names its axes, the tile holds their extents
        self.schedule = schedule
        self.materialization = materialization
        #: The kernel's free→grid :class:`~emmy.compiler.ir.schedule.Placement`. A ``TILE`` slice
        #: is geometry over an ``(m, n)`` output pair, and WHICH pair is a function of the site's
        #: position in the tree — so the binding belongs here, on the scheduling structure, and
        #: not at each reader (:meth:`tile_of`).
        self.place = place
        self._site_by_id = None
        self._mn_by_id = {}

    def _all_sites(self):
        # The tile already walked its term once (``TileOp.sites``); a second walk here would only
        # rebuild the same records under a different owner.
        return self.tile.sites

    def site_of(self, node):
        """The :class:`~emmy.compiler.ir.tile.path.Site` of ``node`` on this tree — how a consumer
        holding a node learns its own address. A shared subtree keeps its FIRST site (one node,
        one schedule, however many paths reach it). A node that is not a site RAISES
        :class:`~emmy.compiler.ir.tile.path.UnknownSiteError` — an identity miss (a copied or
        rebuilt node) must be loud, never a silent fall-through to the untiled path."""
        if self._site_by_id is None:
            by_id = {}
            for s in self._all_sites():
                by_id.setdefault(id(s.node), s)
            self._site_by_id = by_id
        site = self._site_by_id.get(id(node))
        if site is None:
            raise UnknownSiteError(
                f"{type(node).__name__} is not a site of this tree — the caller holds a copied or "
                f"rebuilt node, not the stored object the site walk enumerated"
            )
        return site

    def key(self, family: str, node) -> str | None:
        """The canonical node-family key, or ``None`` when the family does not apply."""
        try:
            site = self.tile.node_id(node)
        except KeyError as error:
            raise UnknownSiteError(str(error)) from None
        if family == "STAGE":
            family_sites = tuple(dict.fromkeys(edge[0] for edge in self.tile.stage_edges))
        elif family in self.tile.family_sites:
            family_sites = self.tile.family_sites[family]
        else:
            raise ValueError(f"unknown classic schedule family {family!r}")
        if site not in family_sites:
            return None
        if family == "STAGE":
            return classic_stage_key(self.tile, next(edge for edge in self.tile.stage_edges if edge[0] == site))
        return classic_node_key(self.tile, family, site)

    def get(self, family: str, node):
        if self.schedule is None:
            return None
        site = self.tile.node_id(node)
        choice = self.schedule.nodes[site]
        if family == "TILE":
            return choice.tile if choice.tile.is_tiled else None
        if family == "REDUCE":
            if not isinstance(choice, ReductionSchedule) or not choice.reduce.stages:
                return None
            return choice.reduce
        if family == "STAGE":
            if self.materialization is None:
                return None
            stages = {stage for edge, stage in self.materialization.stages.items() if edge[0] == site}
            if len(stages) > 1:
                raise ValueError("current kernel lowering requires one resolved transport across a node's operand edges")
            return next(iter(stages), None)
        raise ValueError(f"unknown classic schedule family {family!r}")

    def tile_of(self, node):
        """The node's ``TILE`` slice, ALREADY PLACED — its ``(m, n)`` output axes bound
        (:attr:`Tile.axes`), so a reader gets the geometry off the slice and never re-derives
        placement of its own. ``axes`` stays ``compare=False`` / ``repr=False``, so binding it here
        cannot reach ``spell()``, a stamped row, a golden or a prior key.

        The pair is a function of the SITE (:meth:`mn_of`), which is what makes one rule
        possible where there used to be three hand-written ``.at(...)`` calls."""
        if self.schedule is None or self.materialization is None:
            return None
        return self.materialization.tiles.get(self.tile.node_id(node))

    def placed(self, node, plan):
        """``plan`` bound to the ``(m, n)`` output axes a ``TILE`` slice at ``node``'s site tiles —
        the same one rule :meth:`tile_of` reads through, offered to a caller holding a CANDIDATE
        plan the table does not carry yet (the enumeration, whose legality predicates read the
        placed geometry). Already-placed and unplaceable plans pass through."""
        if plan is None or self.place is None or isinstance(plan, PlacedTile):
            return plan
        mn = self.mn_of(node)
        return plan.at(*mn) if mn is not None else plan

    def swept(self, node) -> bool:
        """Whether ``node``'s output rides a store's sweep, a loop of the block the grid does not bind: a tile there
        is walked by that loop, its cells the block's threads."""
        return bool({axis.name for spec in self.tile.output_specs for axis in spec.sweep} & node.free_axes)

    def swept_pair(self, node):
        """The block's threads walk the sweep: each side of ``node`` tiles the one sweep coordinate of its own operand
        (:meth:`swept_sides`), as one axis over its digits, or ``None`` where a side has none."""
        sides = self.swept_sides(node)
        if sides is None:
            return None
        return tuple(side[0] if len(side) == 1 else _coordinate(side) for side in sides)

    def swept_sides(self, node):
        """The sweep axes each side of ``node`` owns, the highest digit first, or ``None`` where a side owns none or
        several that are not one coordinate. Several sweep axes are one coordinate where every index entry of the
        side's operand that reads any of them reads all of them, as its digits (:func:`digits_of`), and in the same
        way, each a loop over its whole extent (no window). A digit read alone, or two digits read apart, are not one
        coordinate."""
        view = node.as_contraction()
        if view is None:
            return None
        sweeps = {axis.name: axis for spec in self.tile.output_specs for axis in spec.sweep}
        sides = []
        for operand, axes in zip(node.operands[:2], (view.left_axes, view.right_axes), strict=True):
            own = {name: sweeps[name] for name in sorted(axes) if name in sweeps}
            if len(own) == 1:
                sides.append(tuple(own.values()))
                continue
            if not own or not all(axis.extent.is_static and axis.window is None for axis in own.values()):
                return None
            extents = {name: axis.extent.as_static() for name, axis in own.items()}
            entries = (entry for load in loaded_buffers(operand) for entry in load.index if set(entry.free_vars()) & set(own))
            read = {digits_of(entry, extents) for entry in entries}
            digits = next(iter(read)) if len(read) == 1 else None
            if digits is None or set(digits) != set(own):
                return None
            sides.append(tuple(own[name] for name in digits))
        return tuple(sides)

    def mn_of(self, node):
        """The ``(m, n)`` output axes a ``TILE`` slice at ``node``'s site tiles, or ``None`` where none does: the
        sweep's where ``node`` rides one and has a pair there (:meth:`swept_pair`), else the grid's. Placement is a
        site fact, cached: candidate plans change tile sizes, never which output axes they tile."""
        key = id(node)
        if key not in self._mn_by_id:
            self._mn_by_id[key] = self._derive_mn(node)
        return self._mn_by_id[key]

    def _derive_mn(self, node):
        """The ``(m, n)`` output axes a ``TILE`` slice at ``node``'s site tiles, or ``None`` when
        the placement cannot supply them (an unmapped / rank-<2 grid — the caller's untiled path).

        THREE site shapes, one rule each — the geometry the retired ``Contraction`` node used to
        carry as stamped fields, now read off the tree instead:

        - a ROOT contraction, including one directly under a zero-axis projection that groups
          several kernel outputs, tiles the kernel grid's trailing pair (``Placement.root_mn``,
          the same reading the scheduler binds through at option assembly);
        - a derived unit-axis contraction inherits its parent Fold's reduction domain, so its
          result tiles the placement's trailing free pair;
        - any other nested contraction takes the free m axis and its nearest ENCLOSING fold's axis as n —
          read through a slice partial's window PARENT, so the view carries the pre-slice geometry
          the fragment clamps were built against.
        """
        free = tuple(self.place.free)
        if self.swept(node) and (pair := self.swept_pair(node)) is not None:
            return pair
        site = self.site_of(node)
        ancestors = tuple(candidate for candidate in self._all_sites() if site.under(candidate))

        def orient(mn):
            # The pair is each side's own free axis, the first operand's leading — the placement
            # binds both, and a sibling output's sweep promoted beside them (the fused q/k/v
            # projections, N 64 beside N 32) never stands in for either. With several own axes,
            # tile the smallest output stride, so a reordered grid still tiles channels rather
            # than heads — except that a streamed operand read straight from gmem reaches its
            # fragment through one leading dimension: unless its reduction axis is unit-stride, its
            # column must be, whatever the output's layout. Undetermined layouts retain the
            # trailing-grid choice.
            view = node.as_contraction()
            if mn is None or view is None:
                return mn
            order = {axis.name: (position, axis) for position, axis in enumerate((*self.place.free, *self.place.grid))}

            def rank(item):
                position, axis = item
                steps = (
                    gmem_axis_step(Load(("",), spec.write.output, spec.write.index), axis.name, self.tile.outputs)
                    for spec in self.tile.output_specs
                )
                return min((abs(step[0]) for step in steps if step is not None and step[0]), default=float("inf")), -position

            # An operand role with no axes of its own takes the unit coordinate the placement added for it.
            unit = next((pair for name, pair in order.items() if name not in node.free_axes and pair[1].extent == 1), None)

            b = node.operands[1].as_slab() if len(node.operands) > 1 else None

            def unit_in_b(name):
                step = gmem_axis_step(b.load, name, self.tile.loaded)
                return step is not None and abs(step[0]) == 1

            strided_b = b is not None and gmem_axis_step(b.load, view.axis, self.tile.loaded) is not None and not unit_in_b(view.axis)

            def side(axes, reach=False):
                pairs = (order[name] for name in axes if name in order)
                return min(pairs, key=lambda item: (reach and not unit_in_b(item[1].name), *rank(item)), default=None) if axes else unit

            left, right = side(view.left_axes), side(view.right_axes, reach=strided_b)
            if left is not None and right is not None:
                return (left[1], right[1])
            first, second = mn
            return (second, first) if second.name == view.left and first.name != view.left else mn

        if all(getattr(candidate.node, "axis", None) is None for candidate in ancestors):
            return orient(self.place.root_mn)
        if len(free) < 2:
            return None
        # The nearest ENCLOSING fold, through any zero-axis projection between them — a projection
        # binds no coordinate, so it cannot be the one the result is evaluated over. A weight cone
        # reaches the score it is built over through exactly one such level.
        parent = next(
            (
                found
                for depth in range(len(site.hops) - 1, -1, -1)
                if (found := next((s for s in self._all_sites() if s.hops == site.hops[:depth]), None)) is not None
                and getattr(found.node, "axis", None) is not None
            ),
            None,
        )
        ax = self.axis_of(parent.node.axis) if parent is not None else None
        if ax is None:
            return None
        stream = ax.window.parent if ax.window is not None else ax
        # Under a CHUNKED carrier the orientation is the CONSUMER's, not the term's: the tier
        # builds a ``(row, chunk)`` tile per chunk whichever operand the canonical form put in A,
        # so inherit its placed row axis even when batch axes follow it in the free-axis order.
        if parent.node.chunked():
            consumer = self.mn_of(parent.node)
            return (consumer[0], stream) if consumer is not None else None
        return orient((free[-2], stream))


def sched_of(tile) -> Sched:
    """Return the typed schedule view of a ``TileOp``."""
    return Sched(
        tile,
        place=tile.place,
        schedule=tile.schedule,
        materialization=tile.materialization,
    )


def scheduled(
    tile,
    *,
    place,
    knobs: dict,
    schedule=None,
    materialization=None,
    workers=None,
):
    """Build a scheduled ``TileOp`` from one accepted semantic schedule.

    The one constructor every row materializer shares (a split piece is not built here — it leaves
    ``030_cut`` unscheduled and reaches this through its own row). The accepted schedule
    is the sole worker-inventory source; the encoded row must agree with it."""
    if schedule is None:
        raise ValueError("cannot construct a scheduled TileOp without a Schedule")
    work = schedule.kernel.work
    producer = workers.producer_warps if workers is not None else 0
    if work.producer != producer:
        raise ValueError(f"WORK producer band {work.producer} disagrees with WarpSpec producer band {producer}")
    if knobs.get("WORK", work.spell()) != work.spell():  # a row spells no WORK where the kernel offers one
        raise ValueError("encoded WORK does not agree with the accepted classic schedule")
    return replace(
        tile,
        place=place,
        workers=workers,
        knobs=knobs,
        schedule=schedule,
        materialization=materialization,
    )


def axis_names(root) -> set[str]:
    """Every ITERATION-SPACE name in ``root``'s tree — the structural nodes' axes plus every loop
    induction variable in their bodies, over the ONE node walk (``path.sites``). An induction
    variable is bound by the enclosing loop nest, not by any value tree, so a subtree reading one
    is never capturing a value.

    The ONE reading that separates the two kinds of free name a λ body can carry: an iteration var
    (bound by the nest, free by construction) and a captured VALUE. The structural dump shows
    what remains as the λ's capture set."""
    out: set[str] = set()
    for site in sites(root):
        node = site.node
        if not isinstance(node, Fold):
            continue
        if node.axis is None:
            out |= stmt_axis_names(node.lift.body)
        else:
            out.add(node.axis)
            out |= stmt_axis_names(tuple(node.lift.body))
    return out


def projection_tail(tile) -> list[Statement]:
    """The kernel's EFFECTFUL projection stmt stream — the root zero-axis fold's (pure) body with the
    kernel-boundary ``TileOp.output_specs`` reconstituted (:func:`~emmy.compiler.ir.tile.ir.apply_output_specs`).
    This reads the outer projection, not work nested in its operands. The ``coop-t`` band's
    no-sweep-``Loop`` condition keeps excluding rms/softmax rows after their sweep moved to an
    ``OutputSpec`` decoration; fragment legality additionally checks nested projection work."""
    op = tile.op
    body = list(op.lift.body) if isinstance(op, Fold) and op.axis is None else []
    return apply_output_specs(body, tile.output_specs)


class UnbindableProjection(ValueError):
    """The projection's outputs do not partition by producing root, so the multi-root binding has
    no realization for this row — a legality fact about the OFFERED row, not a malformed tree.
    Typed so the materializer can decline the row (``RuleSkipped`` → the greedy blocklist retry
    moves to the next one) without masking genuinely malformed input, which stays a plain
    ``ValueError``."""


def projection_root(edge: Fold) -> Fold | None:
    """The reducing term a root projection's operand is ABOUT: the operand itself, or the one
    reducing operand of a zero-axis projection over it — an output sweep's epilogue, evaluated
    over the sweep coordinate. ``None`` when the projection reads several reduces or none."""
    if edge.axis is not None:
        return edge
    reducing = [operand for operand in edge.operands if operand.axis is not None]
    return reducing[0] if len(reducing) == 1 else None


def tiled_edges(operands, scheduled=None) -> tuple[Fold, ...]:
    """The operand edges of one projection whose :func:`projection_root` is a bilinear reduce —
    ONE edge per distinct root, the first that reaches it, and only roots ``scheduled`` accepts.

    Per ROOT, because a reduce its own epilogue reads back is reached twice through the operands
    that share it: the carrier itself, and the ``1/l`` projection over it. Counting those as two
    output-tiled roots asks the binder to give each its own output specification, and a twisted
    carrier's one output belongs to both."""
    out: dict[int, Fold] = {}
    for edge in operands:
        root = projection_root(edge)
        if root is None or root.as_contraction() is None or (scheduled is not None and not scheduled(root)):
            continue
        out.setdefault(id(root), edge)
    return tuple(out.values())


def _ownership(op: Fold, output_specs: tuple):
    """``op``'s lift, ``output_specs`` in the operands' spelling, and the reading :func:`output_regions` partitions
    by: the operands of ``op`` (by ``id``) that names read, through the lift's backward cone."""
    lift = op.applied
    spelled = dict(zip(op.lift.params, lift.params, strict=True))
    respelled = {name: Var(new) for name, new in spelled.items()}
    output_specs = tuple(
        replace(
            spec,
            write=spec.write.rewrite(lambda name: spelled.get(name, name)),
            when=None if spec.when is None else spec.when.substitute(respelled),
        )
        for spec in output_specs
    )
    by_name = {name: region for region in op.operands for name in region.exposes}

    def read(names) -> set[int]:
        cone = lift.body.backward_cone(names)
        return {id(by_name[name]) for name in (*cone.external_reads, *names) if name in by_name}

    return lift, output_specs, read


def output_regions(op: Fold, output_specs: tuple) -> tuple[tuple[Fold, Body, tuple], ...]:
    """Partition a projection by OUTPUT OWNERSHIP — ``(region, tail, stores)`` per operand of ``op``:
    the operand term, the root-body statements only that operand's outputs read, and those output
    specifications, all in the operands' spelling (the form every consumer emits).

    Each output specification's values must read exactly one region, the regions' backward cones over the
    root body must be disjoint, and together those cones must cover it. Refusals raise
    :class:`UnbindableProjection`.

    A region that no store's values read, read only for a store's coordinates or guard — a scatter's row, computed
    once per row above the cell that stores it — owns no output. It rides with the one region whose stores read it,
    and its entry holds no stores; a piece writing those stores is built over both. A row the stores of two owners
    read would be computed by both, so it refuses.

    This is the structural ownership rule alone, shared by kernel binding and by the rewrites that
    turn one multi-output ``TileOp`` into fresh pieces. :func:`projection_regions` composes it with
    the reducing-root resolution the kernel binder needs; the cut pass reads it bare, because a
    region peeled into its own KERNEL carries whatever root structure it likes (the NVFP4 encode's
    packed-code branch owns one output over six reducing roots — unbindable as one region of one
    kernel, ordinary as a kernel).
    """
    lift, output_specs, read = _ownership(op, output_specs)
    regions = op.operands
    members: dict[int, set] = {id(region): set() for region in regions}
    grouped: dict[int, list] = {id(region): [] for region in regions}
    readers: dict[int, set] = {id(region): set() for region in regions}

    for spec in output_specs:
        # A store reads its values, and whatever its coordinates and guard name (a scatter's row). Its values name its
        # owner; a store of values no region computes is owned by what its coordinates read.
        used = read(spec.reads)
        owners = read(spec.write.values) or used
        if len(owners) != 1:
            raise UnbindableProjection("an output-tiled root must own each output specification independently")
        owner = owners.pop()
        members[owner].update(lift.body.backward_cone(spec.reads).members)
        grouped[owner].append(spec)
        for other in used - {owner}:
            readers[other].add(owner)

    claimed: set = set().union(*members.values()) if members else set()
    if claimed != set(lift.body) or any(len(readers[id(region)]) != (0 if grouped[id(region)] else 1) for region in regions):
        raise UnbindableProjection("an output-tiled root forest must cover the complete projection")
    if any(members[id(left)] & members[id(right)] for i, left in enumerate(regions) for right in regions[i + 1 :]):
        raise UnbindableProjection("output-tiled root projections may not share tail statements")
    return tuple(
        (region, Body(stmt for stmt in lift.body if stmt in members[id(region)]), tuple(grouped[id(region)])) for region in regions
    )


def projection_regions(op: Fold, output_specs: tuple) -> tuple[tuple[Fold, Fold, Body, tuple], ...]:
    """Partition an independent projection by producing root — ``(root, region, tail, stores)`` per
    operand of ``op``: the reducing root (:func:`projection_root`), the operand term that carries
    it (the root itself, or its epilogue projection), the root-body statements only that operand's
    outputs read, and those output specifications.

    The ownership partition is :func:`output_regions`; this adds the binder's own requirement, that
    each region be ABOUT one reducing term, so ``_bind_roots`` has a node to bind and a split has a
    fold to slice. A region reading several reducing roots leaves the epilogue with no piece to hand
    it to, and a scatter's row owns no output to bind it around.
    """
    out = []
    for region, tail, stores in output_regions(op, output_specs):
        root = projection_root(region)
        if root is None or not stores:
            raise UnbindableProjection("an output-tiled root must own each output specification independently")
        out.append((root, region, tail, stores))
    return tuple(out)


def _coordinate(digits: tuple[Axis, ...]) -> Axis:
    """The one axis a tile takes over sweep axes that are the digits of one coordinate, the highest first."""
    return Axis(name="_".join(axis.name for axis in digits), extent=math.prod(axis.extent.as_static() for axis in digits))


def loaded_buffers(term):
    """Every ``Load`` the STORED tree reads — each lift body's loads, through the operand edges, a term several edges
    share once."""
    seen, pending = set(), [term]
    while pending:
        each = pending.pop()
        if id(each) not in seen:
            seen.add(id(each))
            yield from each.lift.body.loads
            pending.extend(reversed(each.operands))


def swept_projection(op: Fold, output_specs: tuple, root: Fold, axes: tuple) -> tuple[list[Statement], tuple] | None:
    """The cell of the region a contraction over the block's sweep is about, or ``None`` where it is no region's: the
    work of each projection between the region and ``root``, innermost first (its other operands lowered, then its
    step), the root-body statements its stores read, each store placed after its value with no sweep around it (the
    tile's cells are the sweep's), and those stores' specifications. A store of the region that reads no state of
    ``root`` is none of them, and a region that loads what it stores carries a state through it, which is no cell.

    The region is the operand of ``op`` a chain of zero-axis projections, one operand each, leads down to ``root``
    by. It must own each store that reads it (:func:`output_regions`' rule, for this region alone): the tile computes
    its values once a cell, where no other store reads them."""
    if not (isinstance(op, Fold) and op.axis is None):
        return None
    found = next(((region, chain) for region in op.operands if (chain := _projections_to(region, root)) is not None), None)
    if found is None:
        return None
    region, chain = found
    lift, specs, read = _ownership(op, output_specs)
    reading = [spec for spec in specs if id(region) in read(spec.reads)]
    stores = tuple(spec for spec in reading if read(spec.write.values) == {id(region)})
    if not stores or len(stores) != len(reading):
        return None
    epilogue = [
        stmt
        for level, via in reversed(chain)
        for stmt in (*(s for edge in level.operands if edge is not via for s in edge.lower(axes=axes)), *level.step())
    ]
    cell = Body((*epilogue, *lift.body))
    # A store that reads no state of ``root`` is no cell of its product: it stays on the sweep.
    stores = tuple(spec for spec in stores if cell.backward_cone(spec.write.values).external_reads & set(root.exposes))
    members = set().union(*(lift.body.backward_cone(spec.reads).members for spec in stores))
    if not stores or any(read(stmt.defines()) - {id(region)} for stmt in members):
        return None
    tail = [stmt for stmt in lift.body if stmt in members]
    # A store the cell loads again carries a state through it: that state's steps run inside the sweep, and the
    # tile, walked inside the steps, never sees them.
    if {spec.write.output for spec in stores} & {stmt.input for stmt in Body((*epilogue, *tail)).iter() if isinstance(stmt, Load)}:
        return None
    return list(apply_output_specs([*epilogue, *tail], tuple(replace(spec, sweep=()) for spec in stores))), stores


def _projections_to(node: Fold, root: Fold) -> list[tuple[Fold, Fold]] | None:
    """The zero-axis projections from ``node`` down to ``root``, each with the operand that leads on, or ``None``
    where no such chain reaches it."""
    chain: list[tuple[Fold, Fold]] = []
    while node is not root:
        if node.axis is not None:
            return None
        leading = [edge for edge in node.operands if edge is root or _projections_to(edge, root) is not None]
        if len(leading) != 1:
            return None
        chain.append((node, leading[0]))
        node = leading[0]
    return chain


def head(op):
    """The kernel's compute NODE — a :class:`~emmy.compiler.ir.pure.fold.Fold` at any role, bare or
    under its projection (zero-axis) fold — or ``None`` for a pure pointwise cell.

    The ONE accessor for "which node is this kernel about", replacing the hand-spelled
    ``op.operands[0] if op.axis is None and op.operands else op`` ternary at every reader. Every
    node-level fact the scheduler dispatches on — the views, the
    reduce ``Axis``, the operand edges — is a STORED param on what this returns."""
    node = op
    while isinstance(node, Fold) and node.axis is None and node.operands:
        node = root_operand(node.operands)
    return node if isinstance(node, Fold) and node.axis is not None else None


def kernel_roots(op) -> tuple[Fold, ...]:
    """The reduce nodes the kernel binder builds the kernel AROUND — the ones whose ``REDUCE``
    partition it realizes. The binder peels each zero-axis projection to one operand: the
    contraction root of a tiled edge (every such root at once for a multi-output kernel), else the
    operand :func:`root_operand` names; every other reduce in the tree lowers serially inside its
    reader, so a partition offered on it would price a kernel the binder never builds. This is that
    peel, read off the term alone, so the schedule projection offers the partition catalog only
    where it is realized."""
    node = op
    while isinstance(node, Fold) and node.axis is None and node.operands:
        tiled = tuple(projection_root(edge) for edge in tiled_edges(node.operands))
        if len(tiled) > 1:
            return tiled
        node = tiled[0] if tiled else root_operand(node.operands)
    return (node,) if isinstance(node, Fold) else ()


def root_operand(operands) -> Fold | None:
    """The operand of a projection its kernel is built around where none is tiled: the first that reduces, since one that
    only adds two loads has nothing to partition, else the first computed one. ``None`` where all are slabs. The offer
    (:func:`kernel_roots`) and the kernel binder both read it, so no partition is offered that is not built."""

    def reduces(term: Fold) -> bool:
        return term.axis is not None or any(reduces(edge) for edge in term.operands)

    computed = [edge for edge in operands if edge.as_slab() is None]
    return next((edge for edge in computed if reduces(edge)), next(iter(computed), None))


def refused_roots(op, output_specs: tuple) -> tuple[Fold, ...]:
    """The contraction roots a kernel's projection refuses to bind TOGETHER, or ``()`` when it
    binds every one of them.

    The binder builds a kernel around several output-tiled roots only where the projection
    partitions its outputs by root (:func:`projection_regions`). Where it does not, one root is the
    kernel's and every other reduce lowers serially inside the projection, so those contractions
    reach no tensor-core tier where they are. A single-root kernel has nothing shared: the question
    only arises from :func:`kernel_roots` holding two or more.

    It lives here rather than in the scheduler that reads it (``TileOp.shared_roots``, among which the
    classic compatibility refuses a second output-tiled root) because it is a fact about the term, read
    off the same two rules the binder itself applies. :func:`owns_outputs_it_cannot_bind` asks the
    neighbouring question the placement lane's full-projection cut is offered on; the two differ,
    and both are needed: a projection whose outputs do not partition at ALL still refuses roots
    here, while a single-root projection whose one region reads several reduces refuses nothing
    here and is exactly what that cut takes apart.
    """
    roots = kernel_roots(op)
    if len(roots) < 2:
        return ()
    try:
        projection_regions(op, tuple(output_specs))
    except UnbindableProjection:
        return roots
    return ()


def owns_outputs_it_cannot_bind(op, output_specs: tuple) -> bool:
    """Whether this projection partitions its outputs by OWNERSHIP but not by producing root.

    Two answers from the rules above. :func:`output_regions` must succeed — every output has one
    producing branch, the branches' cones are disjoint and cover the root body — so each of them
    could become a kernel writing that output. And :func:`projection_root` must fail on at least one
    of those regions: it reads several reduces or none, so the binder has no single node to build a
    kernel around and lowers every reduce but one serially inside the projection.

    That combination is what the placement lane's full-projection cut is offered on
    (``pipeline/passes/tile/_subroutine.full_projection_seams``): the ownership half says the
    pieces exist, the root half says the fused kernel cannot reach a tensor-core tier for more than
    one of its contractions. Where the outputs do not partition at all — one output over a whole
    tree, the ordinary fused kernel — there is no piece to hand anything to and the answer is
    ``False``.
    """
    try:
        regions = output_regions(op, tuple(output_specs))
    except UnbindableProjection:
        return False
    return any(projection_root(region) is None for region, _tail, stores in regions if stores)


def chain_members(root: Fold) -> tuple[Fold, ...]:
    """The reduce folds a kernel root's cones close over — reached from ``root`` through zero-axis
    operand edges and the axis-invariant (hoisted) reduce operands of members, deepest first, so a
    member another member's cone reads comes ahead of it. This is the CHAIN the binder emits in
    body order around one shared lane axis. A reduce read per step of another (the score inside
    the twist) lowers inside that reduce's loop and is no member.

    Whether a FILL takes the cone over is the schedule's answer, not the term's: the binder asks
    this only from its untiled arm, where no fill exists and the root's own statistic is a fold
    beside it, so the chain is read off the term alone. The pairing a fill DOES take over — an
    output-tiled root beside a partitioned member — is refused where the two choices meet
    (``classic.context``), not pre-empted here by a term-level guess at the tier."""
    out: list[Fold] = []
    if not isinstance(root, Fold) or root.axis is None:
        return ()

    def visit(node: Fold, hoisted_from: str | None) -> None:
        for edge in node.operands:
            if edge.as_slab() is not None:
                continue
            if edge.axis is None:
                visit(edge, hoisted_from)
            elif hoisted_from is None or hoisted_from not in edge.free_axes:
                visit(edge, edge.axis)
                if all(edge is not member for member in out):
                    out.append(edge)

    visit(root, root.axis)
    return tuple(out)


def chain_form(root: Fold) -> bool:
    """Whether a computed provider cone — a workspace row and its rsqrt — is hoisted ahead of this
    root's loop, beside its own fold. A prefix scan does not yet bind that provider chain.

    A MEMBER is not what decides that. A member that folds serially can be hoisted ahead of the
    root's loop; only a member the schedule PARTITIONS makes the root a cooperative chain, and
    that is a relation between two picks rather than a fact about the term (``classic.context``
    refuses that member beside a transposed root)."""
    if not isinstance(root, Fold) or root.axis is None:
        return False
    return any(
        edge.axis is None
        and root.axis not in edge.free_axes
        and any(not isinstance(stmt, Load) for stmt in edge.lift.body)  # a computed provider, not a slab or a constant read
        for edge in root.operands
    )


def cone_stat(cone, k_name: str, axes: tuple) -> Fold | None:
    """The per-row STATISTIC fold of a computed-A cone — the fold whose carried state the first reduce
    ``Loop`` of the cone's prologue folds. The prologue is every row-invariant edge, lowered in operand
    order (:func:`~emmy.compiler.ir.schedule.views.cone_seam`), and formation does not promise the
    statistic comes first: a fused norm→linear cone is two gmem reads and then the norm. An edge that
    varies with the contraction axis ``k_name`` is the cell's, reduce or not. ``None`` for a cone without
    a statistic — the caller's serial fallback."""
    if not isinstance(cone, Fold) or cone.axis is not None:
        return None
    for edge in cone.operands:
        if k_name in edge.free_axes:
            continue
        first = next((stmt for stmt in edge.lower(axes=axes) if isinstance(stmt, Loop) and stmt.is_reduce), None)
        if first is None:
            continue
        carried = {stmt.name for stmt in first.body if isinstance(stmt, Accum)}
        pending = [edge]
        while pending:
            term = pending.pop()
            if term.axis is not None and set(term.combine.results) <= carried:
                return term
            pending.extend(reversed(term.operands))
        return None
    return None


def carries_partition(tile) -> bool:
    """Whether this kernel's IR already records a realized cross-CTA split — the ``Window``
    receipt the split offer and the schedule walk's pin path read, KERNEL-scoped because that is
    the scope of the decision consumed: ``REDUCE`` is one pin and a bare one fans out to every
    kernel, so reading the receipt per axis would let the same pin split a piece again on a
    DIFFERENT reduce axis (a fused cone's per-row statistic fold — three kernels from one pinned
    split), and per-axis alone never terminates on its own axis (a pinned split re-applies to its
    own partial, halving K every sweep).

    The receipt sits on the sliced axis, and that axis is not always a NODE: a computed-A cone can
    keep its sliced contraction inside the lift as a plain ``Loop``, so a ``sites``-only scan
    misses it. Scan the loop bodies too; the receipt is in the IR either way. A walk split across the sequence keeps
    it on the loop of its steps, an axis of the kernel's table no node binds (on the serial axis, launched once a
    step)."""
    if any(axis.window is not None and axis.window.partition for axis in (*tile.place.serial, *tile.axes)):
        return True

    def loops(stmts):
        for s in stmts:
            if isinstance(s, Loop):
                yield s
                yield from loops(s.body)

    for site in sites(tile.op):
        node = site.node
        ax = tile.axis_of(node.axis) if getattr(node, "axis", None) is not None else None
        if ax is not None and ax.window is not None and ax.window.partition:
            return True
        bodies = [node.lift.body, *([node.lift.body] if getattr(node, "lift", None) is not None else [])]
        if any(lp.axis.window is not None and lp.axis.window.partition for b in bodies for lp in loops(b)):
            return True
    return False


def merges_partition(tile) -> bool:
    """Whether this kernel is a split's deferred finalize: its head fold walks the whole of a partition window's
    parent — the merge over every partition of a split that already happened, where a partial walks one block of
    the parent."""
    node = head(tile.op)
    if node is None or getattr(node, "axis", None) is None or node.range is not None:
        return False
    axis = tile.axis_of(node.axis)
    return axis.window is not None and axis.window.partition and axis.window.parent.extent == axis.extent


def reduce_plan(tile):
    """The tile's reduce partition (:class:`~emmy.compiler.ir.schedule.Reduce`), read from
    ``TileOp.schedule`` for the primary :class:`~emmy.compiler.ir.pure.fold.Fold` — when ``tile.op``
    is a ``Fold`` (bare, or wrapped via ``operands``), else ``None`` (a pure pointwise / scalar
    per-cell zero-axis ``Fold`` has no partition). An unscheduled fold reads the direct plan. The
    materializer's single accessor."""
    node = head(tile.op)
    if node is None:
        return None
    plan = sched_of(tile).get("REDUCE", node)
    return plan if plan is not None else Reduce()


# Kernel identity is the Loop IR a term lowers to (``TileOp.identity_key``); a term has no key of
# its own. The structural dump is NOT re-exported: it has no consumer outside ``_dump`` itself, so
# a shim here would serve nothing.

__all__ = [
    "Sched",
    "axis_names",
    "carries_partition",
    "cone_stat_dtypes",
    "edge_dtypes",
    "head",
    "chain_form",
    "chain_members",
    "kernel_roots",
    "output_regions",
    "projection_regions",
    "projection_tail",
    "reduce_plan",
    "sched_of",
    "tiled_edges",
]


def stmt_axis_names(stmts) -> set[str]:
    """Every loop induction variable bound anywhere in ``stmts`` (deep). A composed structural node
    sitting in the body needs no special case — it is a ``Statement``, so its children are reached through
    the same ``nested()`` walk as any block stmt's."""
    out: set[str] = set()
    for s in stmts:
        ax = getattr(s, "axis", None)
        if ax is not None and hasattr(ax, "name"):
            out.add(ax.name)
        for b in s.nested():
            out |= stmt_axis_names(b)
    return out
