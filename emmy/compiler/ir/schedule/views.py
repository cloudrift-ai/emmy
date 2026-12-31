"""Reusable views of the Fold nodes a schedule addresses."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from frozendict import frozendict

from emmy.compiler.ir.pure.fold import ContractionView, Fold
from emmy.compiler.ir.stmt import Body

type NodeId = int
type EdgeSite = tuple[NodeId, int]


@dataclass(frozen=True)
class ContractionFacts:
    """One contraction's schedule-independent structure.

    Every field is read off the Fold root alone: the effective ``k_axis`` (a derived singleton
    marker borrows its enclosing sweep's), the computed-A cone's ``seam``, the single nested
    ``producer`` its A edge contracts, and the ``need`` site whose fragment this one consumes.
    """

    k_axis: object
    seam: tuple | None = None
    producer: Fold | None = None
    need: NodeId | None = None


def contraction_facts(owner) -> frozendict[NodeId, ContractionFacts]:
    """Derive every contraction's :class:`ContractionFacts` from ``owner``'s term alone.

    ``owner`` is the kernel that indexes the sites — the :class:`~emmy.compiler.ir.tile.TileOp`,
    read through ``nodes`` / ``node_sites`` / ``views`` / ``node_at`` / ``node_id`` / ``parents`` /
    ``derived``, so this layer states the reading without importing the tile layer that owns it.

    The population is the sites ``TileOp.contracts`` offers a TILE site on: what an atom tier can
    fold WHOLE (:meth:`Fold.tiles_whole`) as one slab per tile. A twisted carrier folds a running
    maximum beside its bilinear channel, so no tier folds it and it holds no fragment; deriving facts
    for it anyway claimed a fragment ``need`` no plan satisfies and refused the score its OWN tile.
    A B slab that changes with the row it is contracted against folds whole and is still no tile (an
    mma B fragment is one ``B[k, n]`` for every row); read off ``tiles_whole`` alone, it took the
    tile catalog with no ``TILE`` key to spell it and emitted B's address with the unsplit row."""
    facts = {}
    for site in range(len(owner.sites)):
        if not owner.contracts(site):
            continue
        node = owner.sites[site].node
        computed = tuple(edge for edge in node.operands if edge.as_slab() is None)
        seam = cone_seam(computed[0], node.axis, owner.axes) if computed else None
        k_axis = owner.axis_of(node.axis)
        # The nested contraction this one consumes — sought over the operand edges, which is where
        # a term's children are. A role was a position into that same tuple, so naming one bought
        # nothing the walk does not already have.
        nested = _nested((edge for edge in node.operands if edge.as_slab() is None), k_axis.name, {})
        producer = nested[0] if len(nested) == 1 else None
        facts[site] = ContractionFacts(
            k_axis=k_axis,
            seam=seam,
            producer=producer,
            need=owner.node_id(producer) if producer is not None else None,
        )
    return frozendict(facts)


def _nested(terms: Iterable[Fold], k_name: str, found: dict[int, tuple[Fold, ...]]) -> tuple[Fold, ...]:
    """The terms among ``terms`` and under them that fold whole and read ``k_name``, in preorder, the first two: a caller
    asks for the only one. A term counts at every place it stands and is read once (``found``): a value that goes into
    many others stands at more places than can be walked."""
    out: tuple[Fold, ...] = ()
    for term in terms:
        if id(term) not in found:
            own = (term,) if term.tiles_whole() and k_name in term.free_axes else ()
            found[id(term)] = (*own, *_nested(term.operands, k_name, found))[:2]
        out = (*out, *found[id(term)])[:2]
    return out


__all__ = [
    "ContractionView",
    "ContractionFacts",
    "EdgeSite",
    "NodeId",
    "contraction_facts",
]


# ``cone_seam`` lives HERE, not on the term. "Is this edge row-invariant or does it vary with the
# contraction axis?" is a question about a term's relationship to an enclosing iteration space,
# which the term does not know — it knows the axis it reduces over and nothing more. It sat in
# ``ir/pure/fold`` only because the schedule layer needed it and ``ir/tile/ops`` could not be
# imported from here; the schedule layer is where it belonged all along.
def _chunk_block(edge: Fold, k_name: str, axes: tuple) -> int | None:
    """The K block a REDUCE edge is constant over — every ``k_name`` it reads sits under one
    block guard (:func:`~emmy.compiler.ir.schedule.packing.k_block_guard`) — or ``None``: a
    statistic over a K group, which one staged chunk inside that group evaluates once per row."""
    from emmy.compiler.ir.schedule.packing import k_block_guard  # noqa: PLC0415

    if edge.axis is None:
        return None
    blocks: set[int] = set()
    for stmt in Body(tuple(edge.lower(axes=axes))).iter():
        expressions = tuple(stmt.expressions())
        if k_name in stmt.deps() and not any(k_name in expression.free_vars() for expression in expressions):
            return None  # K read as a value, not as a coordinate
        for expression in expressions:
            naked, guards = k_block_guard(expression, k_name)
            if naked:
                return None
            blocks |= guards
    return next(iter(blocks)) if len(blocks) == 1 else None


def cone_seam(cone, k_name: str, axes: tuple = ()) -> tuple[tuple, tuple, tuple[str, ...], tuple]:
    """The computed-A cone's ``(prologue, cell, stats, chunk)`` — read off the NODE BOUNDARY, not by
    scanning stmts: the cone is a zero-axis term over ``<the per-cell normalize>`` with ``<the row-invariant
    prologue>, <any per-cell producer>…))``, and the prologue node IS the per-row statistic (its
    own zero-axis ``Fold`` over the stat ``Fold``) plus any row-invariant cone prefix, placed there
    when the cone was built, split at the K seam once.

    The split is the K SEAM, on the edges as on the stmts: an edge that never indexes the
    contraction axis ``k_name`` is row-invariant and belongs to the prologue; a k-VARYING producer
    edge (the attention score contraction the cone's ``exp(s − m)`` reads) is per-cell and splices
    into the cell ahead of its first use, like any operand edge. Every fused norm→linear cone
    carries the single row-invariant edge, so its seam reads exactly as it always did.

    ``stats`` are the prologue results the cell reads — the values bridged through the stat smem
    rows. Internal definitions are excluded: the prologue and cell may independently use the same
    local SSA name. A prologue whose results go unread is dropped (nothing to bridge). The ONE seam
    both sides read: the scheduler sizes the stat rows into the sync stage's smem budget, the
    materializer fills them (``sync_stat_fill``).

    Two cell edges may lower one traced fold twice — attention's output and its own row sum, read
    through the normalize and through a derived edge — and the cell keeps the first lowering only
    (:meth:`Body.coalesce`): the per-cell fill would otherwise declare that fold's states twice.

    ``chunk`` is the same bridge one level down, ``(prologue, stats, block)`` or ``()``: a reduce
    edge that varies with K only through one block guard — a per-row statistic over each K group,
    the shape a grouped activation scale spells — is constant inside every staged chunk the group
    holds, so the fill evaluates it once per row per chunk instead of once per cell. Which chunks a
    group holds is the stage's choice, so the resolver refuses a chunk that does not tile the
    block."""
    if not isinstance(cone, Fold):
        return (), (), (), ()
    if cone.axis is not None:
        # A reducing cone — a nested contraction no tile of its own covers — is per-cell work whole:
        # every cell runs its serial fold, so the cell is the cone's own lowering.
        return (), tuple(cone.lower(axes=axes)), (), ()
    if not cone.operands:
        return (), tuple(cone.lift.body), (), ()
    # Split by DECLARATION: an edge whose index space holds the reduction axis varies with it and
    # rides the cell; the rest are row-invariant and lower once into the prologue. Same reading as
    # ``Fold.lower``'s hoist, asked of the same property.
    varying = [k_name in edge.free_axes for edge in cone.operands]
    blocks = [_chunk_block(edge, k_name, axes) if varies else None for edge, varies in zip(cone.operands, varying, strict=True)]
    block = next((b for b in blocks if b is not None), None)
    chunked = [b is not None and b == block for b in blocks]
    # Row-invariant edges lower independently too, so two of them over one shared statistic each
    # carry its fold under the same accumulator names; the prologue keeps the first lowering, as the
    # cell does, or the stat fill would run that fold twice in one scope (two declarations of one
    # accumulator — the fused GDN norm→linear cone on a V100).
    pro = tuple(Body([s for e, k in zip(cone.operands, varying, strict=True) if not k for s in e.lower(axes=axes)]).coalesce())
    chunk_pro = tuple(Body([s for e, c in zip(cone.operands, chunked, strict=True) if c for s in e.lower(axes=axes)]).coalesce())
    cell = Body(
        [
            stmt
            for edge, varies, c in zip(cone.operands, varying, chunked, strict=True)
            if varies and not c
            for stmt in edge.lower(axes=axes)
        ]
        + list(cone.step())
    ).coalesce()
    chunk_results = {nm for edge, c in zip(cone.operands, chunked, strict=True) if c for nm in edge.exposes}
    cell_reads = Body(cell).ssa_uses - Body(cell).defined
    chunk_stats = tuple(sorted(chunk_results & cell_reads))
    chunk = (chunk_pro, chunk_stats, block) if chunk_stats else ()
    pro_results = {nm for edge, varies in zip(cone.operands, varying, strict=True) if not varies for nm in edge.exposes}
    stats = tuple(sorted(pro_results & (cell_reads | (Body(chunk_pro).ssa_uses - Body(chunk_pro).defined))))
    return (pro, cell, stats, chunk) if stats else ((), cell, (), chunk)
