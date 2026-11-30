"""Materialize a stored Fold edge as a kernel boundary.

The cut is structural: the child Fold keeps its algebra and becomes its own kernel, the parent
reads what it produced through ordinary ``Load`` edges. Both pieces are fresh unmapped ``TileOp``
objects. Pinned cuts consume placement on both pieces before the cut pass continues with cross-CTA
reduction splitting; unpinned cuts may expose smaller seams.

A seam has three realizations, and the seam itself decides which — one site stays ONE decision,
because at each seam one of them dominates the others outright and there is no trade for the
evidence to weigh:

- the WORKSPACE cut, the general case: the piece writes every state component to a fresh buffer.
- the STORAGE-FRONTIER cut (contraction-operand seams whose cone passes through a decode, see
  :func:`storage_frontier`): the buffer holds the raw storage bits, exact and narrower than the
  re-rounded result, and the consumer keeps the decode-plus-factors residue.
- the OUTPUT-OWNING cut (:func:`_output_owners`): where the seam's cone solely produces some of the
  kernel's OWN outputs, the piece writes those outputs and the sibling piece keeps the rest. The
  workspace would have held the output's exact bytes at the output's exact dtype, leaving the
  sibling nothing to do for them but copy, so this deletes a buffer and a copy. It also leaves both
  pieces single-output, which is what lets the shared-sweep promotion
  (:func:`~emmy.compiler.ir.tile.ir.promoted_sweep`) bind a sweep the fused kernel had to serialize.

Several seams can also be ONE decision. :func:`realize` takes a group, and :func:`full_projection_seams` names one
such group off the tree: on a projection that owns more outputs than the binder can bind, every contraction
occurrence beside every output-owning branch. That group has to be one decision — each of its seams alone leaves the
rest of the shape standing — which is also what makes the route recordable, since a measured row names a decision
rather than a sequence of them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations
from math import gcd, prod

import numpy as np

from emmy.compiler.dim import to_dim
from emmy.compiler.dtype import F32
from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.address import gmem_axis_step
from emmy.compiler.ir.axis import Axis, Dim
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import BinaryExpression, Expression, Interval, Literal, SimplifyCtx, Var, affine_form
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.pure.fold import (
    Fold,
)
from emmy.compiler.ir.pure.lam import Lambda
from emmy.compiler.ir.schedule.packing import match_packed_pair_node
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Assign, Body, Carry, Let, Load, Loop, Write
from emmy.compiler.ir.tile import OutputSpec, Placement, TileOp
from emmy.compiler.ir.tile.ops import (
    UnbindableProjection,
    edge_dtypes,
    output_regions,
    owns_outputs_it_cannot_bind,
)
from emmy.compiler.ir.tile.path import family_sites, sites, spell
from emmy.compiler.pipeline import Match
from emmy.compiler.pipeline.knob import consume_kernel_row
from emmy.compiler.pipeline.passes.loop.fusion._region import build_merged_region, live_outputs_of, wrap_multi_output_fragment
from emmy.compiler.pipeline.passes.tile._row import io_shapes, lift_kernel, lift_nest, reformed
from emmy.compiler.pipeline.passes.tile._split import add_output_piece, output_root
from emmy.compiler.pipeline.passes.tile._twist import rewrite_twisted, two_pass
from emmy.compiler.structural import digest
from emmy.compiler.tensor import Tensor


@dataclass(frozen=True)
class CutSite:
    """All stored occurrences of one canonically shared child Fold. ``dtypes`` is the workspace's
    per-component materialization, decided at offer time so the realization stores exactly what
    was offered. ``frontier`` (contraction-operand seams only) moves the cut to the cone's storage
    waypoint — see :class:`Frontier`."""

    node: Fold
    spelling: str
    axes: tuple
    dtypes: tuple
    frontier: Frontier | None = None
    #: Duplicate cones this seam ALSO stands for — alpha-equivalent up to their captured axis
    #: names: each sibling is ``(node, ((rep axis name, sibling axis name), …), channels)`` — the
    #: positional capture correspondence the clustering proved, and for each component the sibling
    #: exposes the position of the representative's component that is the same value (a lone
    #: contraction beside the twin that folds it with another). One placement decision
    #: materializes the value once; the realization replaces every sibling with workspace loads
    #: spelled through its own axes. Object sharing is the degenerate case (identity, with the
    #: identity correspondence).
    siblings: tuple = ()
    #: Copies with a different output-axis layout. Each channel names its representative
    #: component and the complete correspondence from that component's workspace axes.
    #: ``(node, ((component, ((axis, address), ...)), ...))``.
    indexed_siblings: tuple = ()
    #: The siblings' own spellings: a row or a pin that names any occurrence of the value names
    #: this one decision, and the arm that cuts it spells every one of them.
    aliases: tuple[str, ...] = ()
    #: Copies another term computes INLINE, inside its own lift rather than through an operand edge:
    #: ``(host, name, pairs, channel)`` — the term whose lift defines ``name`` as the same value, the
    #: capture correspondence as for :attr:`siblings`, and the representative's component it equals
    #: (:func:`_inline_copies`). The realization replaces that definition with a workspace read.
    inline_siblings: tuple = ()
    #: ``(tail, stores)`` when this seam's cone solely produces some of the kernel's OWN output
    #: specifications — those stores and the projection statements only they read — else ``None``.
    #: A seam with ``owned`` realizes as the output-owning cut (module docstring) and writes no
    #: workspace, so its ``dtypes`` are empty.
    owned: tuple | None = None
    #: A CONTRACTION seam (:func:`_group_contractions`): every channel, across the kernel, that computes one
    #: contraction — one input cone, one weight, one reduction — with the indices its readers address it at (its
    #: free operand indices) replaced by placeholders (``_p<n>``). The workspace lives in the contraction's own
    #: coordinates, and each channel reads it at its own address.
    contraction: tuple[ContractionGroup, ...] = ()


@dataclass(frozen=True)
class ContractionGroup:
    """One contraction's channels and its coordinate space.

    ``members`` holds ``(node, position, expressions, ranges)`` per channel: the seam node, the exposed component that is
    this contraction, the expression it reads each free operand index at, in placeholder order, and each expression's
    range as ``(lo, extent)``. ``space`` is the union of those ranges per placeholder, as ``(lo, extent)``."""

    members: tuple
    space: tuple
    dtype: object


@dataclass(frozen=True)
class Frontier:
    """A contraction-operand cone's STORAGE waypoint: a decode (the ``ElementwiseImpl.decodes``
    trait) of a value the cone itself computes. The seam materializes there instead of at the
    cone's result — the workspace holds the raw storage bits (exact, the element the graph's own
    quantize produced), the producer piece computes ``producer`` (the encode prefix), and the
    consumer keeps ``residue`` (the decode plus the factor chain), which the normalize-time
    decode hoist then absorbs into a raw storage-dtype load with the factors on the accumulator
    epilogue — the same ``sum_k a*(s*w) = s*sum_k a*w`` reassociation as the materialized case."""

    name: str  # the encoded value the workspace holds
    producer: Fold  # the encode prefix, retaining the operand edges it reads
    residue: tuple  # the decode + factor stmts the consumer keeps
    dtype: object  # the storage DataType the decode op names


def storage_frontier(node: Fold) -> Frontier | None:
    """``node``'s storage frontier, or ``None`` when it has none the cut can separate.

    The shape is semantic, not an op list: exactly one decode of a value DEFINED by the cone's own
    body (a decode of a materialized load was already absorbed by normalization). The residue
    reads the stored bits and recomputes any pure values shared with the encode, such as its scale.
    Each side keeps its operand edges, so a computed scale can contain a reduction and can be cut
    separately in the same placement decision."""
    if not isinstance(node, Fold) or node.axis is not None or len(node.lift.results) != 1:
        return None
    lift = node.applied
    body = lift.body
    if any(not isinstance(stmt, (Load, Assign, Let)) for stmt in body):
        return None
    computed = {name for stmt in body if isinstance(stmt, Assign) for name in stmt.defines()}
    # A decode of a value the body computes: a node whose operand is a computed name, or a computation of its own.
    decodes = [
        (stmt, node)
        for stmt in body
        if isinstance(stmt, Assign)
        for node in stmt.value.subterms()
        if node.operation is not None
        and node.operation.decodes is not None
        and len(node.operands) == 1
        and isinstance(node.operands[0], Var)
        and node.operands[0].name in computed
    ]
    if len(decodes) != 1:
        return None
    (decode, decoding), frontier = decodes[0], decodes[0][1].operands[0].name
    prefix = tuple(body.backward_cone((frontier,)).members)
    remaining = Body(stmt for stmt in body if frontier not in stmt.defines())
    residue = tuple(remaining.backward_cone(lift.results).members)
    if decode not in residue:
        return None
    result = get_dtype(decoding.operation.decodes)

    operands = tuple(edge for edge in node.operands if set(edge.exposes) & Body(prefix).ssa_uses)
    params = tuple(name for edge in operands for name in edge.exposes)
    producer = Fold(operands=operands, lift=Lambda.closing(params, Body(prefix), (frontier,)))
    return Frontier(name=frontier, producer=producer, residue=residue, dtype=result)


def _external_reads(node: Fold) -> frozenset[str]:
    """Everything ``node`` needs supplied from outside — read off its DECLARATION.

    Was: lower the term and walk the result for free names. That asked a term to re-derive what it
    already states, re-lowered on every call, and returned a superset (names the term binds
    internally, which every caller here discards). :attr:`Fold.free_axes` is the declaration —
    the term's own axes unioned with its operands', asked of the term rather than derived here. A
    term is closed: its values arrive through its operand edges, so its coordinates are all it
    takes from outside."""
    return node.free_axes


def _closed_at(node: Fold, axes: tuple) -> bool:
    """Whether ``node`` has no capture other than the axes (by name) in scope at its incoming edge."""
    return _external_reads(node) <= set(axes)


def _workspace_dtypes(node: Fold, table: dict[int, tuple], readers: dict[str, object] | None = None) -> tuple | None:
    """The cut workspace's per-component dtypes, or ``None`` when they cannot be determined.
    Reduction carrier precision is a Kernel IR policy — every Fold state is f32 until lowering
    stamps the concrete Accum/Init pair; a zero-axis value has no carrier and is inferred from its
    typed pure program instead, including a contraction operand. A later output conversion cannot
    change the precision of that earlier value. A reducing component every reader only converts to one
    narrower dtype (``readers``, :func:`_narrowed_reads`) stores that dtype: the conversion happens
    once in the piece instead of in every reader, the value is the same, and a 16-bit workspace is
    one a warp atom's copy transports can stage. A seam whose dtypes stay undetermined is not offered: the
    offer and the realization must agree, and a raise past the offer would kill the compile."""
    names = node.exposes
    dtypes = tuple((readers or {}).get(name, F32) for name in names) if node.axis is not None else table.get(id(node), ())
    if len(dtypes) != len(names) or any(dtype is None for dtype in dtypes):
        return None
    return dtypes


def _narrowed_reads(tile: TileOp) -> dict[str, object]:
    """Each stored value whose every read is a conversion to one narrower dtype, mapped to that dtype.
    A reduce's result is an f32 accumulator; the rounding its source program performed reads it back
    through such a conversion (``loop/lowering/090_spell_store_rounding``)."""
    casts: dict[str, set] = {}
    for site in sites(tile.op):
        for stmt in site.node.lift.body.iter():
            narrowing = isinstance(stmt, Assign) and isinstance(stmt.value, Var) and stmt.dtype is not None
            for name in Body((stmt,)).ssa_uses:
                casts.setdefault(name, set()).add(stmt.dtype if narrowing and stmt.dtype.nbytes < 4 else None)
    for store in tile.output_specs:
        for name in store.write.values:
            casts.setdefault(name, set()).add(None)
    return {name: dtype for name, found in casts.items() if len(found) == 1 and (dtype := next(iter(found))) is not None}


def _dtype_table(tile: TileOp) -> dict[int, tuple]:
    """Each stored edge's inferred result dtypes, keyed by edge identity.

    One edge, one answer: a term is CLOSED, so its values arrive through its own operand edges and
    it types the same wherever it occurs. The occurrence-agreement filter this used to apply — one
    shared cone under two scopes having two answers — cannot arise once no term captures."""
    cache: dict[int, tuple] = {}
    edge_dtypes(tile.op, tile.inputs, cache)
    return dict(cache)


def _output_owners(tile: TileOp) -> dict[int, tuple]:
    """Root operands that independently own outputs, keyed by operand identity.

    Every output must read exactly one operand, and the operands' body cones must be disjoint and
    cover the projection. This is the reversible cut for a fused multi-output producer, including
    when its two pieces would use the same grid.
    """
    op = tile.op
    if len(tile.output_specs) < 2 or not isinstance(op, Fold) or op.axis is not None or len(op.operands) < 2:
        return {}
    try:
        regions = output_regions(op, tile.output_specs)
    except UnbindableProjection:
        return {}
    return {id(region): (tail, stores) for region, tail, stores in regions if stores}


def seam_token(parent: TileOp, spelling: str) -> str:
    """The token the workspace buffers a cut of ``parent`` at the seam ``spelling`` writes carry,
    ``<root>__place_<token>_<i>``: the parent's structural identity and the seam's canonical ``PLACE`` key,
    digested — the keys of a seam set joined by ``+`` for the producers one decision fuses — so the workspaces of
    two cuts in one graph never share a buffer name."""
    return digest(parent.identity_key(structural=False) or "", spelling)[:10]


def cuttable_seams(tile: TileOp) -> tuple[CutSite, ...]:
    """Every semantically closed stored Fold edge a cut can hand its own kernel, grouped only by
    object sharing. A contraction's operand edges are seams too — cutting one materializes the cone
    feeding the operand into its own kernel and the contraction reads it back as an ordinary load —
    except on a block-scaled packed pair, whose operand cones are not seams at all. A seam is offered only where
    the cone is closed at the axes of every occurrence; a term is closed by construction, so that
    check names a malformed tree rather than a capture to resolve.

    Workspace dtypes must be determined for the seam to be offered — the offer and the realization
    must agree, and a raise past the offer would kill the compile. An OUTPUT-OWNING seam
    (:func:`_output_owners`) writes no workspace, so it carries none and that condition does not
    apply to it."""
    all_sites = sites(tile.op)
    owners = _output_owners(tile)
    # Storage frontiers belong to pointwise contraction operands, not reducing carriers.
    consumers = {
        id(edge): site.node
        for site in all_sites
        if site.node.as_contraction() is not None
        for edge in site.node.operands
        if isinstance(edge, Fold) and edge.as_slab() is None and edge.axis is None
    }
    held = (*tile.place.serial, *tile.place.free)
    outer = tuple(axis.name for axis in (*held, *(axis for store in tile.output_specs for axis in store.sweep)))
    occurrence_axes: dict[int, list[tuple]] = {}
    for site in all_sites[1:]:
        occurrence_axes.setdefault(id(site.node), []).append((*outer, *site.scope))
    dtype_table: dict[int, tuple] = {}
    if isinstance(tile.op, Fold):
        dtype_table = _dtype_table(tile)
    narrowed = _narrowed_reads(tile)
    taken = _kept_components(tile)
    stored = _stored_values(tile)
    states = {spec.write.name for spec in tile.states}
    out: list[CutSite] = []
    seen: set[int] = set()
    for site in family_sites("PLACE", all_sites):
        node = site.node
        scopes = occurrence_axes.get(id(node), ())
        if not isinstance(node, Fold) or id(node) in seen or not scopes:
            continue
        if states & _buffer_reads(node):
            # The cone reads a carried state: it runs inside the step, after the step before it. Its own kernel
            # would run every step before the first of this one.
            continue
        if not all(_closed_at(node, scope) for scope in scopes):
            continue
        if node.observe is not None:
            # An observed fold's per-step results exist only inside its stream — a cut would
            # separate the scan from its streamed boundary store, which no piece can then spell.
            continue
        if not taken.get(id(node), node.exposes):
            # No reader takes any component: lowering drops the edge outright, so a workspace
            # here would be written and never read.
            continue
        if node.scalar() or (not node.operands and node.base is None and all(isinstance(stmt, Load) for stmt in node.lift.body)):
            # Storing scalars or copying gmem reads into another workspace removes no per-cell computation.
            continue
        consumer = consumers.get(id(node))
        if consumer is not None and match_packed_pair_node(consumer, tile.inputs) is not None:
            # An operand cone of a BLOCK-SCALED packed pair reaches gmem already: its codes and
            # its block scale are loads, and the cone only decodes them. Materializing it stores
            # the decoded values instead, so the consumer holds neither the codes nor the
            # per-block scale the cell multiplies — the reading is gone for every occurrence the
            # seam covers, and no piece can put it back. Nothing is hoisted either way, so this
            # is not a placement trade. The contraction's OWN seam stays offered, and that is the
            # cut that gives the piece the output-axis pair a fragment needs.
            continue
        # A frontier REPLACES the decoded-value realization at this seam rather than joining the
        # offer: the raw bits dominate the decoded-value workspace on both precision (exact vs
        # re-rounded) and footprint (storage width vs store width), so there is no trade for the
        # evidence to decide — one site stays one decision.
        owned = owners.get(id(node))
        if owned is None and _strands_a_store(tile.op, node, stored):
            # The piece takes the cone's interior with it, and the consumer reads back only what
            # the cone exposes: a boundary store of a value only that interior defines would name
            # a value the consumer no longer defines.
            continue
        frontier = storage_frontier(node) if consumer is not None and owned is None else None
        if owned is not None:
            dtypes = ()  # the piece writes the kernel's own outputs; there is no workspace to type
        else:
            dtypes = (frontier.dtype,) if frontier is not None else _workspace_dtypes(node, dtype_table, narrowed)
            if dtypes is None:
                continue
        seen.add(id(node))
        # Keep the term's read coordinates and unit axes that supply its matrix geometry.
        axes = tuple(
            axis
            for name in dict.fromkeys(name for scope in scopes for name in scope)
            for axis in (tile.axis_of(name),)
            if name in node.free_axes or axis.extent == 1
        )
        out.append(
            CutSite(
                node=node,
                spelling=spell(tile.op, "PLACE", node, all_sites=all_sites),
                axes=axes,
                dtypes=dtypes,
                frontier=frontier,
                owned=owned,
            )
        )
    grouped, rest = _group_contractions(out, tile.axes)
    clustered = _cluster_remainder_copies(_cluster_value_seams(rest, tile.axes), tile.axes)
    clustered = _cluster_reindexed_contractions(clustered, tile.axes)
    return (*grouped, *_inline_copies(tile, clustered, all_sites, outer))


def _hoisted_reduces(tile: TileOp) -> set[int]:
    """The reduce nodes evaluated ONCE ahead of the output sweep of the branch that holds them,
    keyed by identity — a branch's ROW STATISTIC, as opposed to a fold each cell of the sweep
    performs for itself.

    This is :func:`~emmy.compiler.ir.tile.ir.promoted_sweep`'s refusal read from the other side.
    That rule will not bind a sweep past a reduce invariant in it, because each cell would then
    recompute the whole statistic; so a piece holding one stays at a single grid axis however much
    else is cut away from it. Naming them here is what lets the cut hand them their own kernels
    instead, after which the piece reads one stored value and its sweep binds.
    """
    hoisted: set[int] = set()
    for region, _tail, stores in output_regions(tile.op, tile.output_specs):
        sweep = set.intersection(*({axis.name for axis in store.sweep} for store in stores)) if stores else set()
        if not sweep:
            continue
        hoisted.update(
            id(site.node)
            for site in sites(region)
            if isinstance(site.node, Fold) and site.node.axis is not None and not sweep <= site.node.free_axes
        )
    return hoisted


def full_projection_seams(tile: TileOp, seams) -> tuple[CutSite, ...]:
    """The seams of the FULL-PROJECTION cut — every contraction occurrence of this kernel, every
    reduce hoisted ahead of an output sweep, and every output-owning branch — or ``()`` where the
    kernel has no such cut to offer.

    Offered on a projection that owns more outputs than it can bind
    (:func:`~emmy.compiler.ir.tile.ops.owns_outputs_it_cannot_bind`). Such a kernel builds around
    one reduce and lowers every other serially inside the projection, so all but one of its
    contractions reach no tensor-core tier where they are — and its stores ride different axes, so
    the fused grid promotes none of them and even that one root has no ``(m, n)`` pair to tile.
    The cut answers both at once: each contraction becomes the sole root of its own kernel, and each
    owned output becomes a pointwise-or-small-reduce kernel over the sweep its store rides.

    It is ONE decision, not a sequence. Each seam alone leaves the rest of the shape standing, the
    pieces a partial cut mints respell what is left, and the evidence a route is recorded as names a
    decision rather than a sequence of them.

    The seams are the ones :func:`cuttable_seams` already offers; nothing new becomes cuttable. A
    contraction it does not offer stays where it is — the piece around it is no worse than the fused
    kernel was — so this takes what is on the ballot rather than declining the whole cut. A reduce
    each cell of a sweep performs for itself stays too: a block maximum over sixteen stored values is
    the small-reduce half of the target shape, and cutting it would buy a launch and a workspace for
    nothing.
    """
    if not owns_outputs_it_cannot_bind(tile.op, tile.output_specs):
        return ()
    hoisted = _hoisted_reduces(tile)
    chosen = tuple(seam for seam in seams if seam.owned is not None or seam.node.as_contraction() is not None or id(seam.node) in hoisted)
    return chosen if len(chosen) > 1 else ()


#: Joins the two site paths of a JOINED key, ``PLACE@<workspace seam>+<output-owning seam>``.
JOIN = "+"


def joined_spelling(producer: CutSite, region: CutSite) -> str:
    """The one key a join of ``producer`` (a workspace seam) and ``region`` (an output-owning seam) is spelled by."""
    return f"{producer.spelling}{JOIN}{region.spelling.partition('@')[2]}"


def joined_halves(key: str) -> tuple[str, ...]:
    """The keys of a joined key's sites, in order; ``(key,)`` for any other key."""
    family, at, suffix = key.partition("@")
    return tuple(f"{family}@{part}" for part in suffix.split(JOIN)) if at and JOIN in suffix else (key,)


def _occurrences(seam: CutSite) -> set[int]:
    """Every node one seam's decision stands for, keyed by identity."""
    return {
        id(seam.node),
        *(id(sibling) for sibling, *_ in seam.siblings),
        *(id(sibling) for sibling, _ in seam.indexed_siblings),
        *(id(member) for group in seam.contraction for member, *_ in group.members),
    }


def join_pairs(seams) -> tuple[tuple[CutSite, CutSite], ...]:
    """The ``(workspace seam, output-owning seam)`` pairs a joined cut may hand one piece: the two cones share a value
    another seam stands for (a reduce both compute), and neither contains the other. Joined, that value is computed
    by one kernel, and :func:`lift_kernel` re-spells the two regions in the coordinates their shared reads agree
    on. In the GDN decode recurrence the recurrence output's producer and the new state's region share the
    correction the state update subtracts, and both read the state. A cone the splicer cannot take (:func:`two_pass`)
    has no pair."""
    within = {
        id(seam): {
            id(site.node)
            for node in (seam.node, *(sibling for sibling, *_ in seam.siblings), *(sibling for sibling, _ in seam.indexed_siblings))
            for site in sites(node)
        }
        for seam in seams
    }
    occurrences = {id(seam): _occurrences(seam) for seam in seams}
    spliced = [seam for seam in seams if "@" in seam.spelling and two_pass(seam.node) is not None]
    producers = [seam for seam in spliced if seam.owned is None and seam.frontier is None]
    regions = [seam for seam in spliced if seam.owned is not None]
    return tuple(
        (producer, region)
        for producer in producers
        for region in regions
        if not occurrences[id(producer)] & within[id(region)]
        and not occurrences[id(region)] & within[id(producer)]
        and any(
            occurrences[id(other)] & within[id(producer)] and occurrences[id(other)] & within[id(region)]
            for other in seams
            if other is not producer and other is not region and other.owned is None
        )
    )


def _coordinate_reads(body: Body, names: tuple[str, ...]) -> dict[str, Expression]:
    """For each coordinate the cone reads through ONE expression of that coordinate alone, other
    than the coordinate itself, that expression — the index a rotate-half read computes its column
    by. A coordinate read two ways, or plainly, reads no expression."""

    found: dict[str, set] = {name: set() for name in names}

    def visit(expression) -> None:
        own = expression.free_vars()
        if len(own) == 1 and (name := next(iter(own))) in found:
            found[name].add(expression)
            return
        for child in expression.children():
            visit(child)

    for stmt in body.iter():
        for expression in stmt.expressions():
            visit(expression)
    return {name: next(iter(expressions)) for name, expressions in found.items() if len(expressions) == 1 and expressions != {Var(name)}}


class _AbstractingSigma(Sigma):
    """Replaces each coordinate's read expression by the bare coordinate — the cone as a function of
    the value its index computes. The mapping names the coordinates so a binder still shadows them."""

    def after(self, expression):
        return expression.rebuild(lambda term: next((Var(name) for name, read in self._reads.items() if term == read), term))


def _value_forms(seam: CutSite, axes: tuple) -> tuple[tuple, dict[str, Expression], dict[str, Expression], dict]:
    """What each component of a seam's cone computes, spelled so two copies of one value key
    alike: the cone lowered over its captured axes renamed by position, cut to the component,
    under the exact statement identity (SSA names, commutative order and buffer declaration order
    do not reach it) beside the buffers that fill its roles. A copy under another scope binds the
    same coordinates by other names — the o_proj result feeds a norm's statistic inside a reduce
    and the residual add at the kernel's own free axis — and its lambda params may sit in another
    order, which :meth:`Fold.canonical` reads positionally; neither is a different value. Per
    component, because a value folded beside another in one twin (the k and v projections over
    one input) is the same value as the lone contraction that feeds its norm's statistic.

    A coordinate the cone reads only through one expression of it is abstracted to the bare
    coordinate, and the expression returned in the seam's own names: RoPE's rotate-half reads the q
    projection at three columns of one head dim, which are one value read at three addresses.

    Compared over the cells its workspace stores (:func:`_stored_cells`), as the realization forms its piece: a
    statistic read at ``i // 2560`` of a flattened 10240-wide axis and at its own 4-wide stream axis is one value.
    Returned beside the forms and the expressions: the address each strided coordinate's cell is stored at, and the
    stored axes."""
    from emmy.compiler.ir.stmt import canonicalize_identity  # noqa: PLC0415 — identity imports the tile IR

    scoped = tuple(axis.name for axis in seam.axes if axis.name in seam.node.free_axes)
    names = {name: f"_s{position}" for position, name in enumerate(scoped)}
    stored, strides, index = _workspace_layout(seam.node, _workspace_axes(seam, seam.node))
    # Substituted, not renamed: a loop inside the cone may bind a captured name again (the o_proj
    # copy under the post-attention statistic reuses its reduce axis inside the V projection's
    # norm), and that loop keeps its own variable.
    captured = Sigma({name: Var(spelled) for name, spelled in names.items()})
    cells = _stored_cells(seam.node, stored, strides)
    body = Body(tuple(stmt.rewrite(lambda name: name, captured) for stmt in cells.lower(bound=frozenset(scoped), axes=axes)))
    reads = _coordinate_reads(body, tuple(names.values()))
    if reads:
        sigma = _AbstractingSigma({name: Var(name) for name in reads})
        object.__setattr__(sigma, "_reads", reads)
        body = Body(tuple(stmt.rewrite(lambda name: name, sigma) for stmt in body))
    forms = []
    for exposed in seam.node.exposes:
        identity = canonicalize_identity(body.pruned((exposed,)))
        forms.append((identity.key, identity.arguments))
    own = {spelled: Var(name) for name, spelled in names.items()}
    at = {axis.name: address for axis, address in zip(stored, index, strict=True) if axis.name in strides and axis.name in names}
    expressions = {name: reads[spelled].substitute(own) for name, spelled in names.items() if spelled in reads}
    return tuple(forms), expressions, at, {axis.name: axis for axis in stored}


def _cluster_value_seams(seams: list[CutSite], axes: tuple) -> tuple[CutSite, ...]:
    """Fold duplicate cones — alpha-equivalent up to captured axis names — into ONE seam per value.

    Object sharing groups occurrences of one stored node; a traced graph can also hold several
    ALPHA-EQUIVALENT copies of the same computation captured under different axis names —
    attention's normalized K cone appears once per score contraction, and a fused decoder half
    reads its o_proj result under the post-attention statistic's reduce, under the pre-FFN
    statistic's and at the residual add. Those copies are one VALUE: the cluster's first seam
    becomes the decision for all of them, carrying each duplicate as a sibling with its
    positional capture correspondence (:class:`CutSite`), so one cut materializes the value once
    and every occurrence reads the workspace. Membership is :func:`_value_forms` inclusion; a member
    joins only when its paired axes agree on stored extent and window and its workspace dtypes
    match — otherwise it stays its own seam. An output-owning
    seam writes the kernel's outputs and a frontier seam its raw storage bits; neither is a
    workspace another occurrence could read, so they cluster with nothing."""
    eligible = [index for index, seam in enumerate(seams) if seam.frontier is None and seam.owned is None]
    if len(eligible) < 2:
        return tuple(seams)
    values = {index: _value_forms(seams[index], axes) for index in eligible}
    forms = {index: values[index][0] for index in eligible}
    descendants = {index: {id(site.node) for site in sites(seams[index].node)[1:]} for index in eligible}
    drop: set[int] = set()
    merged: dict[int, CutSite] = {}
    # The representative exposes the most: a twin stands for the lone contractions that equal its
    # channels, never the other way round. Among equals it reads its coordinates plainly, so a copy
    # read through an index expression reads its workspace at that expression.
    for rep_index in sorted(eligible, key=lambda index: (-len(forms[index]), len(values[index][1]) + len(values[index][2]))):
        if rep_index in drop:
            continue
        rep = seams[rep_index]
        siblings = []
        aliases = []
        for member_index in eligible:
            if member_index == rep_index or member_index in drop or member_index in merged:
                continue
            member = seams[member_index]
            # A multi-result cone may expose a value it also consumes below another result.
            # Replacing that descendant by the cone's workspace would make the producer cyclic.
            if id(member.node) in descendants[rep_index] or id(rep.node) in descendants[member_index]:
                continue
            if not all(form in forms[rep_index] for form in forms[member_index]):
                continue
            channels = tuple(forms[rep_index].index(form) for form in forms[member_index])
            if tuple(member.dtypes) != tuple(rep.dtypes[channel] for channel in channels):
                continue
            pairs = _capture_pairs(rep, values[rep_index], member, values[member_index])
            if pairs is None:
                continue
            siblings.append((member.node, pairs, channels))
            aliases.append(member.spelling)
            drop.add(member_index)
        if siblings:
            merged[rep_index] = replace(rep, siblings=tuple(siblings), aliases=tuple(aliases))
    return tuple(merged.get(index, seam) for index, seam in enumerate(seams) if index not in drop)


def _cluster_remainder_copies(seams: tuple[CutSite, ...], axes: tuple) -> tuple[CutSite, ...]:
    """Fold a copy that reads one coordinate's remainder into the seam that reads that remainder as a coordinate of
    its own.

    A norm over each head of a flat (head, head-dim) width reads its operand twice: the statistic under its own
    reduce over the head dim, at ``(i / c, j)``, and the normalized value at the kernel's free axis, at
    ``(i / c, i % c)``. Those are one value, and :func:`_cluster_value_seams` keeps them apart because they capture
    different coordinates. The seam that captures ``j`` is the representative: with ``j`` spelled ``i % c`` its
    :func:`_value_forms` are the copy's, so the copy reads the representative's workspace at that address. The copy's
    own duplicates follow it, each through its capture correspondence."""
    eligible = [index for index, seam in enumerate(seams) if seam.frontier is None and seam.owned is None]
    params = {index: tuple(axis for axis in seams[index].axes if axis.name in seams[index].node.free_axes) for index in eligible}
    descendants = {index: {id(site.node) for site in sites(seams[index].node)[1:]} for index in eligible}
    values: dict[int, tuple] = {}
    dropped: set[int] = set()
    updated: dict[int, CutSite] = {}
    for rep_index in eligible:
        for member_index in eligible:
            if rep_index in dropped:
                break
            rep, member = updated.get(rep_index, seams[rep_index]), seams[member_index]
            if (
                member_index in (rep_index, *dropped, *updated)
                or len(params[rep_index]) != len(params[member_index]) + 1
                or tuple(rep.dtypes) != tuple(member.dtypes)
                or id(member.node) in descendants[rep_index]
                or id(rep.node) in descendants[member_index]
            ):
                continue
            for low in params[rep_index]:
                rest = tuple(axis for axis in params[rep_index] if axis is not low)
                factor = low.extent.as_static() if low.extent.is_static and low.window is None else 0
                flat = next(
                    (
                        (own, copy)
                        for own, copy in zip(rest, params[member_index], strict=True)
                        if factor > 1 and ("%", factor) in _divmods(member.node, copy.name)
                    ),
                    None,
                )
                if flat is None:
                    continue
                remainder = BinaryExpression("%", Var(flat[0].name), Literal(factor, "int"))
                node = _substitute_and_fold(rep.node, low.name, Sigma({low.name: remainder}), SimplifyCtx.empty())
                view = replace(rep, node=node, axes=tuple(axis for axis in rep.axes if axis is not low))
                if member_index not in values:
                    values[member_index] = _value_forms(member, axes)
                own = _value_forms(view, axes)
                pairs = _capture_pairs(view, own, member, values[member_index]) if own[0] == values[member_index][0] else None
                if pairs is None:
                    continue
                pairs += ((low.name, remainder.substitute({flat[0].name: Var(flat[1].name)})),)
                through = tuple(
                    (sibling, tuple((name, read.substitute(dict(correspondence))) for name, read in pairs), channels)
                    for sibling, correspondence, channels in member.siblings
                )
                channels = tuple(range(len(member.node.exposes)))
                updated[rep_index] = replace(
                    rep,
                    siblings=(*rep.siblings, (member.node, pairs, channels), *through),
                    aliases=(*rep.aliases, member.spelling, *member.aliases),
                )
                dropped.add(member_index)
                break
    return tuple(updated.get(index, seam) for index, seam in enumerate(seams) if index not in dropped)


def _coarser_quotient(term: Expression, row: Expression) -> int | None:
    """The ``B`` for which ``term`` is ``row / B``, when the row is a coordinate's quotient ``x / d`` and the term the
    same coordinate's coarser one ``x / (B·d)``: floor division composes over the non-negative coordinates a kernel
    indexes. A GQA head reads its key head at ``h / 3`` beside the value head ``h``; flattened, the row ``i / 128`` sits
    beside ``i / 384``."""
    if not (
        isinstance(term, BinaryExpression) and isinstance(row, BinaryExpression) and term.op == row.op == "/" and term.left == row.left
    ):
        return None
    coarse, fine = term.right, row.right
    if not all(isinstance(lit, Literal) and isinstance(lit.value, int) and lit.value > 0 for lit in (coarse, fine)):
        return None
    return coarse.value // fine.value if coarse.value % fine.value == 0 and coarse.value > fine.value else None


class _AbstractingRow(Sigma):
    """Read one logical output coordinate through a captured expression.

    The row is found by value, not by spelling: an index affine in the row's coordinates with
    coefficients a multiple ``c`` of the row's own reads as ``c·_row`` plus what remains. A value
    head-major in a wider buffer reads its row ``16·b + l`` inside ``128·h + 16·b + l``, which holds
    no subterm equal to the row."""

    def after(self, expression):
        return self._abstract(expression)

    def _abstract(self, term: Expression) -> Expression:
        row = self._row
        names = row.free_vars()
        if term == row or not term.free_vars() & names:
            return Var("_row") if term == row else term
        if (coarser := _coarser_quotient(term, row)) is not None:
            return BinaryExpression("/", Var("_row"), Literal(coarser, "int"))
        own, base = affine_form(term, names), affine_form(row, names)
        if own is not None and base is not None and own[1].keys() == base[1].keys():
            ratios = {coeff // base[1][name] for name, coeff in own[1].items() if coeff % base[1][name] == 0}
            if len(ratios) == 1 and all(coeff % base[1][name] == 0 for name, coeff in own[1].items()):
                (scale,) = ratios
                rest = BinaryExpression("-", own[0], BinaryExpression("*", Literal(scale, "int"), base[0]))
                return _affine_sum(BinaryExpression("+", BinaryExpression("*", Literal(scale, "int"), Var("_row")), rest))
        children = term.children()
        abstracted = tuple(self._abstract(child) for child in children)
        return term if abstracted == children else term.with_children(abstracted)


def _affine_sum(expression: Expression) -> Expression:
    """``expression`` spelled as its terms in name order and one constant, so equal values spell alike; an expression
    that is not affine in its names keeps its simplified spelling. The constant keeps its kind: a value's float offset
    is no integer, and two channels differing only in it are two channels."""
    names = expression.free_vars()
    form = affine_form(expression, names)
    if form is None:
        return expression.simplify(SimplifyCtx.empty())
    terms = [
        Var(name) if coeff == 1 else BinaryExpression("*", Literal(coeff, "int"), Var(name)) for name, coeff in sorted(form[1].items())
    ]
    constant = form[0].eval({})
    if constant or not terms:
        terms.append(Literal(constant, "int" if type(constant) is int else "float"))
    total = terms[0]
    for term in terms[1:]:
        total = BinaryExpression("+", total, term)
    return total


def _read_through(found: tuple, own: dict) -> tuple:
    """A representative's ``(channel, address)`` read respelled in a copy's own captures ``own``."""
    channel, mapping = found
    return channel, tuple((axis, read.substitute(own)) for axis, read in mapping)


def _row_form(seam: CutSite, name: str, row: Expression, common: tuple[str, ...], axes: tuple) -> tuple | None:
    """Exact identity of a contraction channel as a function of one output address."""
    from emmy.compiler.ir.stmt import canonicalize_identity  # noqa: PLC0415 — tile IR import

    node = _channels(seam.node, (name,)) if len(seam.node.exposes) > 1 else seam.node
    scoped = tuple(axis.name for axis in seam.axes if axis.name in node.free_axes)
    captured = Sigma({axis: Var(f"_s{i}") for i, axis in enumerate(common)})
    body = Body(tuple(stmt.rewrite(lambda value: value, captured) for stmt in node.lower(bound=frozenset(scoped), axes=axes)))
    sigma = _AbstractingRow()
    object.__setattr__(sigma, "_row", row)
    body = Body(tuple(stmt.rewrite(lambda value: value, sigma) for stmt in body))
    if any(row.free_vars() & expression.free_vars() for stmt in body.iter() for expression in stmt.expressions()):
        return None
    identity = canonicalize_identity(body.pruned((name,)))
    return identity.key, identity.arguments


def _row_candidates(seam: CutSite, name: str, axes: tuple) -> tuple[Expression, ...]:
    """Captured output addresses actually read by a contraction channel."""
    node = _channels(seam.node, (name,)) if len(seam.node.exposes) > 1 else seam.node
    scoped = frozenset(axis.name for axis in seam.axes if axis.name in node.free_axes)
    body = Body(tuple(node.lower(bound=scoped, axes=axes)))
    return tuple(
        dict.fromkeys(
            expression
            for stmt in body.iter()
            if isinstance(stmt, Load)
            for expression in stmt.index
            if expression.free_vars() and expression.free_vars() <= scoped
        )
    )


def _row_layout(seam: CutSite, name: str, axes: tuple) -> tuple[tuple[Expression, tuple, int], ...]:
    """Bijective flat row coordinates offered by a representative's workspace.

    A plain axis or a row-major pair covers each row exactly once. A row that
    repeats (for example ``(block / 8) * 16 + lane``) cannot be the producer:
    its workspace would do the same contraction eight times.
    """
    found = []
    for row in _row_candidates(seam, name, axes):
        if isinstance(row, Var):
            match = next((axis for axis in seam.axes if axis.name == row.name and axis.extent.is_static), None)
            if match is not None and match.extent.as_static() > 1:
                found.append((row, (match,), match.extent.as_static()))
            continue
        if not isinstance(row, BinaryExpression) or row.op != "+":
            continue
        for high, low in ((row.left, row.right), (row.right, row.left)):
            if not isinstance(low, Var) or not isinstance(high, BinaryExpression) or high.op != "*":
                continue
            for factor, upper in ((high.left, high.right), (high.right, high.left)):
                if not isinstance(factor, Literal) or factor.dtype != "int" or not isinstance(upper, Var):
                    continue
                hi = next((axis for axis in seam.axes if axis.name == upper.name and axis.extent.is_static), None)
                lo = next((axis for axis in seam.axes if axis.name == low.name and axis.extent.is_static), None)
                if hi is not None and lo is not None and hi != lo and lo.extent.as_static() == factor.value:
                    found.append((row, (hi, lo), hi.extent.as_static() * lo.extent.as_static()))
    return tuple(found)


def _cluster_reindexed_contractions(seams: tuple[CutSite, ...], axes: tuple) -> tuple[CutSite, ...]:
    """Share a flat contraction across block and packed-pair views of its output coordinate.

    Each channel has the same statement identity after abstracting its output address. Interval
    analysis proves that every address reads inside the representative's workspace. A packed
    pair supplies two channels at distinct addresses of that one workspace.
    """
    eligible = [
        i for i, seam in enumerate(seams) if seam.frontier is None and seam.owned is None and seam.node.as_contraction() is not None
    ]
    if len(eligible) < 2:
        return seams
    descendants = {i: {id(site.node) for site in sites(seams[i].node)[1:]} for i in eligible}
    dropped: set[int] = set()
    updated: dict[int, CutSite] = {}
    # A representative that stores no row as a block goes first: block and pair views read a flat workspace at
    # their address, while a flat reader is a plain copy no block workspace takes.
    blocked = {i: any(len(row_axes) > 1 for _, row_axes, _ in _row_layout(seams[i], seams[i].node.exposes[0], axes)) for i in eligible}
    for rep_index in sorted(eligible, key=lambda i: blocked[i]):
        rep = updated.get(rep_index, seams[rep_index])
        if rep_index in dropped or rep.indexed_siblings:
            continue
        for rep_row, row_axes, row_extent in _row_layout(rep, rep.node.exposes[0], axes):
            other = tuple(axis for axis in rep.axes if axis not in row_axes)
            rep_forms = {}
            for channel, name in enumerate(rep.node.exposes):
                if rep_row in _row_candidates(rep, name, axes):
                    form = _row_form(rep, name, rep_row, tuple(axis.name for axis in other), axes)
                    if form is not None:
                        rep_forms.setdefault((form, rep.dtypes[channel]), channel)
            if not rep_forms:
                continue
            additions = []
            aliases = []
            for member_index in eligible:
                if member_index == rep_index or member_index in dropped:
                    continue
                member = updated.get(member_index, seams[member_index])
                if id(member.node) in descendants[rep_index] or id(rep.node) in descendants[member_index]:
                    continue
                channels = []
                for position, name in enumerate(member.node.exposes):
                    found = None
                    for row in _row_candidates(member, name, axes):
                        # A plain coordinate is an ordinary captured-axis copy. The value
                        # clustering above handles matching captures; reordering captures is
                        # outside this pass's computed-address correspondence.
                        if isinstance(row, Var):
                            continue
                        row_names = row.free_vars()
                        common = tuple(axis for axis in member.axes if axis.name not in row_names)
                        if (
                            not row_names
                            or len(common) != len(other)
                            or any(a.extent != b.extent or a.window != b.window for a, b in zip(other, common, strict=True))
                            or not all(axis.extent.is_static for axis in member.axes if axis.name in row_names)
                        ):
                            continue
                        ctx = SimplifyCtx(
                            ranges={axis.name: Interval(0, axis.extent.as_static() - 1) for axis in member.axes if axis.name in row_names}
                        )
                        bounds = row.range(ctx)
                        if bounds is None or bounds.lo < 0 or bounds.hi >= row_extent:
                            continue
                        form = _row_form(member, name, row, tuple(axis.name for axis in common), axes)
                        channel = rep_forms.get((form, member.dtypes[position]))
                        if channel is not None:
                            mapping = tuple((axis.name, Var(copy.name)) for axis, copy in zip(other, common, strict=True))
                            if len(row_axes) == 1:
                                mapping += ((row_axes[0].name, row),)
                            else:
                                high, low = row_axes
                                stride = Literal(low.extent.as_static(), "int")
                                mapping += (
                                    (high.name, BinaryExpression("/", row, stride)),
                                    (low.name, BinaryExpression("%", row, stride)),
                                )
                            found = (channel, mapping)
                            break
                    if found is None:
                        break
                    channels.append(found)
                if len(channels) == len(member.node.exposes):
                    additions.append((member.node, tuple(channels)))
                    # The member's own copies read the workspace through the member's address, spelled in their
                    # captures: a value copy at its capture correspondence, an indexed one at its own address.
                    additions.extend(
                        (sibling, tuple(_read_through(channels[position], dict(pairs)) for position in positions))
                        for sibling, pairs, positions in member.siblings
                    )
                    additions.extend(
                        (sibling, tuple(_read_through(channels[position], dict(address)) for position, address in reads))
                        for sibling, reads in member.indexed_siblings
                    )
                    aliases.extend((member.spelling, *member.aliases))
                    dropped.add(member_index)
            if additions:
                rep = replace(rep, indexed_siblings=(*rep.indexed_siblings, *additions), aliases=(*rep.aliases, *aliases))
                updated[rep_index] = rep
                break
    return tuple(updated.get(i, seam) for i, seam in enumerate(seams) if i not in dropped)


_PLACEHOLDER = "_p"


def _signature(stmt) -> tuple:
    """What a statement computes, ignoring the names it reads: a cheap key two definitions of one value share."""
    value = stmt.value if isinstance(stmt, Assign) else None
    return (type(stmt).__name__, str(value.rename(dict.fromkeys(value.free_vars(), "_"))) if value is not None else None)


def _inline_cone(host: Fold, name: str) -> Fold | None:
    """The value ``name`` that ``host``'s lift defines, as a term of its own: the statements it reads through and the
    operand edges they bind. ``None`` when the cone holds anything but loads and straight-line statements."""
    members = tuple(host.lift.body.backward_cone((name,)).members)
    if any(not isinstance(stmt, (Load, Assign, Let)) for stmt in members):
        return None
    used = Body(members).ssa_uses
    params = host.lift.params[1 if host.base is not None else 0 :]
    edges: list[Fold] = []
    bound: list[str] = []
    for edge in host.operands:
        slots, params = params[: len(edge.exposes)], params[len(edge.exposes) :]
        kept = tuple(position for position, slot in enumerate(slots) if slot in used)
        if not kept:
            continue
        # An edge exposing values beside the one the copy reads (a statistic computed with the decay) contributes
        # only that one: the rest is no part of the value.
        names = tuple(edge.exposes[position] for position in kept)
        narrowed = _channels(edge, names) if len(kept) < len(slots) else edge
        if narrowed.exposes != names:
            narrowed, kept = edge, tuple(range(len(slots)))
        edges.append(narrowed)
        bound.extend(slots[position] for position in kept)
    return Fold(operands=tuple(edges), lift=Lambda.closing(tuple(bound), Body(members), (name,)))


def _inline_copies(tile: TileOp, seams: tuple[CutSite, ...], all_sites, outer: tuple[str, ...]) -> tuple[CutSite, ...]:
    """Each value seam with the copies of its value that other terms compute inline (:attr:`CutSite.inline_siblings`).

    A loop that computes a value beside what it feeds lifts as ONE term, so there the value has no edge of its own. In
    the GDN decode recurrence the projection that stores the new state computes the normalized key once per state
    element inside its own lift, while the correction's reduce reads the same key through an operand edge, which is a
    seam. The copy is found by value, as :func:`_cluster_value_seams` finds a duplicate edge: the statements the
    host's lift computes the value through, with the operand edges they bind, form a term whose :func:`_value_forms`
    equal one component of the seam's, at aligned coordinates. Cutting the seam then computes the value once, and
    the host reads it back in place of those statements. Only a zero-axis value has such copies: a reduce always lifts
    as a term of its own."""
    reps = [
        index
        for index, seam in enumerate(seams)
        if seam.owned is None and seam.frontier is None and not seam.contraction and seam.node.axis is None
    ]
    wanted: dict[tuple, list[tuple[int, int]]] = {}
    for index in reps:
        node = seams[index].node
        defining = {name: stmt for stmt in node.applied.body for name in stmt.defines()}
        for position, name in enumerate(node.exposes):
            if name in defining:
                alone = _channels(node, (name,)) if len(node.exposes) > 1 else node
                wanted.setdefault((_signature(defining[name]), frozenset(_buffer_reads(alone))), []).append((index, position))
    if not wanted:
        return seams
    signatures = {signature for signature, _ in wanted}
    values: dict[int, tuple] = {}
    within = {index: {id(site.node) for site in sites(seams[index].node)} for index in reps}
    found: dict[int, list] = {}
    for site in all_sites:
        host = site.node
        if not isinstance(host, Fold):
            continue
        scope = tuple(dict.fromkeys((*outer, *site.scope, *((host.axis,) if host.axis is not None else ()))))
        for stmt in host.lift.body:
            if not isinstance(stmt, Assign) or _signature(stmt) not in signatures or stmt.name in host.lift.results:
                continue
            cone = _inline_cone(host, stmt.name)
            if cone is None or not cone.free_axes <= set(scope):
                continue
            candidates = wanted.get((_signature(stmt), frozenset(_buffer_reads(cone))), ())
            if not candidates:
                continue
            axes = tuple(axis for name in scope for axis in (tile.axis_of(name),) if name in cone.free_axes or _unit(axis))
            (dtype,) = edge_dtypes(cone, tile.inputs)
            copy = CutSite(node=cone, spelling="", axes=axes, dtypes=(dtype,))
            inner = {id(site.node) for site in sites(cone)}
            for index, position in candidates:
                seam = seams[index]
                if id(host) in within[index] or id(seam.node) in inner or seam.dtypes[position] != dtype:
                    continue
                if index not in values:
                    values[index] = _value_forms(seam, tile.axes)
                own = _value_forms(copy, tile.axes)
                if own[0][0] != values[index][0][position]:
                    continue
                pairs = _capture_pairs(seam, values[index], copy, own)
                if pairs is None:
                    continue
                found.setdefault(index, []).append((host, stmt.name, pairs, position))
                break
    return tuple(replace(seam, inline_siblings=tuple(found[index])) if index in found else seam for index, seam in enumerate(seams))


def _capture_pairs(rep: CutSite, rep_values: tuple, member: CutSite, member_values: tuple) -> tuple | None:
    """``((rep axis, address), …)``: where a copy of ``rep``'s value reads ``rep``'s workspace along each captured
    coordinate, paired by position; ``None`` when the two capture different shapes or no address holds the copy.
    ``rep_values`` and ``member_values`` are their :func:`_value_forms`."""
    rep_params = tuple(axis.name for axis in rep.axes if axis.name in rep.node.free_axes)
    member_params = tuple(axis.name for axis in member.axes if axis.name in member.node.free_axes)
    if len(member_params) != len(rep_params) or any(
        (a := rep_values[3][rn]).extent != (b := member_values[3][mn]).extent or a.window != b.window
        for rn, mn in zip(rep_params, member_params, strict=True)
    ):
        return None
    pairs = tuple((rn, _read_at(rn, mn, rep_values, member_values)) for rn, mn in zip(rep_params, member_params, strict=True))
    return None if any(read is None for _, read in pairs) else pairs


def _abstracted(body: Body, captured: frozenset[str], table: dict, by_name: dict) -> Body | None:
    """``body`` with every load index component that reads only captured coordinates replaced by its placeholder
    — the contraction's free operand indices — or ``None`` when a captured coordinate is read anywhere else: inside
    an index that also reads the reduction, or by a statement that computes with it. A loop inside the cone that
    binds a captured name again (in Qwen3.8 attention, the o_proj copy under a row statistic reuses that statistic's
    reduce axis inside a projection's norm) keeps its own variable. A component that is a function of others reads
    through their placeholders (:func:`_through`): an FP8 block scale read at ``n / 128`` beside the weight at ``n``,
    or at the head ``h``
    beside the weight read head-major at ``128*h + d`` over ``d < 128``. Its own placeholder would make the two
    independent coordinates of the space, and the producer would sweep their product. ``by_name`` holds the
    captured coordinates' axes."""

    def visit(stmt, scope, step):
        if isinstance(stmt, Load):
            return stmt.replace(index=tuple(step(e) if e.free_vars() and e.free_vars() <= scope else e for e in stmt.index))
        inner = scope - {stmt.axis.name} if isinstance(stmt, Loop) else scope
        nested = stmt.nested()
        return stmt.with_bodies(tuple(Body(tuple(visit(child, inner, step) for child in body)) for body in nested)) if nested else stmt

    found = []
    for stmt in body:
        visit(stmt, captured, lambda expression: found.append(expression) or expression)
    found = list(dict.fromkeys(found))
    # The finest components come first: the given ones, then those reading more coordinates, then the one-to-one
    # addresses, then those holding no other as a subterm. Each later one reads through the earlier ones when it can.
    finest = sorted(
        found,
        key=lambda e: (
            e not in table,
            -len(e.free_vars()),
            not _digits(e, Var(_PLACEHOLDER), by_name),
            any(o != e and o in e.subterms() for o in found),
        ),
    )
    kept: list = []
    for expression in finest:
        stand_ins = {other: Var(f"{_PLACEHOLDER}{n}") for n, other in enumerate(kept)}
        if expression in table or _through(expression, stand_ins, captured, by_name) is None:
            kept.append(expression)
    derived = set(found) - set(kept)
    for expression in (e for e in found if e not in derived):
        table.setdefault(expression, Var(f"{_PLACEHOLDER}{len(table)}"))

    def step(expression):
        spelled = _through(expression, table, captured, by_name) if expression in derived else None
        if spelled is not None:
            return spelled
        return table.setdefault(expression, Var(f"{_PLACEHOLDER}{len(table)}"))

    out = Body(tuple(visit(stmt, captured, step) for stmt in body))
    return None if _reads_free(out, captured) else out


def _through(expression: Expression, placeholders: dict, captured: frozenset[str], by_name: dict) -> Expression | None:
    """``expression`` read through ``placeholders`` (component -> placeholder), or ``None`` when it still reads a captured
    coordinate. A component's quotient (:func:`_quotient`) reads as its placeholder divided: the head ``h`` of a row
    ``128*h + d`` over ``d < 128`` is ``_p / 128``, whichever view of the row reads it. Otherwise each subterm that
    is a component becomes its placeholder, and each coordinate left over becomes its digit of a component's
    placeholder (:func:`_digits`)."""
    for component, placeholder in placeholders.items():
        if (divisor := _quotient(expression, component, by_name)) is not None:
            return BinaryExpression("/", placeholder, Literal(divisor, "int"))
    spelled = expression.rebuild(lambda term: placeholders.get(term, term))
    digits: dict[str, Expression] = {}
    for component, placeholder in placeholders.items():
        for name, digit in _digits(component, placeholder, by_name).items():
            digits.setdefault(name, digit)
    spelled = spelled.rebuild(lambda term: digits.get(term.name, term) if isinstance(term, Var) and term.name in captured else term)
    return None if spelled.free_vars() & captured else spelled


def _quotient(expression: Expression, component: Expression, by_name: dict) -> int | None:
    """The ``B`` for which ``expression`` is ``component / B`` at every point of the component's static coordinates, or
    ``None``: a block scale read at ``4*h + d / 128 + 2`` beside the weight row ``512*h + d + 256`` (``d < 256``) is
    that row divided by 128. The candidate ``B`` is the smallest row at which ``expression`` passes its lowest value, over
    ``expression`` there; it is checked at every point."""
    names = sorted(component.free_vars())
    if not names or not expression.free_vars() <= set(names) or any(not by_name[name].extent.is_static for name in names):
        return None
    extents = [by_name[name].extent.as_static() for name in names]
    if prod(extents) > 1 << 20:
        return None
    grid = dict(zip(names, (axis.ravel() for axis in np.indices(extents)), strict=True))
    fine, coarse = (np.broadcast_to(np.asarray(e.eval(grid), dtype=np.int64), (prod(extents),)) for e in (component, expression))
    low = int(coarse.min())
    if fine.min() < 0 or low < 0 or not (coarse > low).any():
        return None
    first = np.flatnonzero(coarse > low)[np.argmin(fine[coarse > low])]
    divisor = int(fine[first]) // int(coarse[first])
    return divisor if divisor > 1 and np.array_equal(coarse, fine // divisor) else None


def _reads_free(body: Body, names: frozenset[str]) -> bool:
    """Whether a statement of ``body`` reads one of ``names`` outside every loop of ``body`` that binds it again."""
    for stmt in body:
        if set().union(*(expression.free_vars() for expression in stmt.expressions())) & names:
            return True
        inner = names - {stmt.axis.name} if isinstance(stmt, Loop) else names
        if inner and any(_reads_free(nested, inner) for nested in stmt.nested()):
            return True
    return False


def _bounds(expression: Expression, ctx: SimplifyCtx) -> Interval | None:
    """``expression``'s integer range: interval analysis, else the exact range over a small static domain (a guarded or
    padded coordinate, which interval analysis does not bound)."""
    bounds = expression.range(ctx)
    return bounds if bounds is not None else expression.exact_range(ctx, 1 << 20)


def _contraction_forms(seam: CutSite, axes: tuple) -> dict[int, tuple] | None:
    """Per exposed component, ``(key, expressions, ranges)``: the contraction with its free operand indices replaced by
    placeholders, the expression this channel reads each one at, and that expression's range. ``None`` when the seam is not a
    pure contraction or a channel does not separate into a contraction over placeholders."""
    node = seam.node
    if (
        seam.owned is not None
        or seam.frontier is not None
        or node.as_contraction() is None
        or node.twist is not None
        or node.observe is not None
        or {index for index, _ in node.bilinear_channels()} != set(range(len(node.exposes)))
    ):
        return None

    captured = frozenset(axis.name for axis in seam.axes if axis.name in node.free_axes)
    by_name = {axis.name: axis for axis in seam.axes}
    static = {name: Interval(0, axis.extent.as_static() - 1) for name, axis in by_name.items() if axis.extent.is_static}
    ctx = SimplifyCtx(ranges=static)
    out = {}
    for position, name in enumerate(node.exposes):
        channel = _channels(node, (name,)) if len(node.exposes) > 1 else node
        table: dict = {}
        body = _abstracted(Body(tuple(channel.lower(bound=captured, axes=axes))).pruned((name,)), captured, table, by_name)
        if body is None:
            return None
        expressions = tuple(table)
        ranges = []
        for expression in expressions:
            if expression.free_vars() <= set(static):
                bounds = _bounds(expression, ctx)
                if bounds is None:
                    return None
                ranges.append((bounds.lo, bounds.hi - bounds.lo + 1))
            elif isinstance(expression, Var):
                ranges.append((0, by_name[expression.name].extent))  # a symbolic coordinate read plainly
            else:
                return None
        identity, slots = _canonical_slots(body, len(expressions))
        symbolic = tuple(extent for _, (_, extent) in sorted(zip(slots, ranges, strict=True)) if not isinstance(extent, int))
        out[position] = ((identity.key, identity.arguments, symbolic), expressions, tuple(ranges), slots)
    return out


def _canonical_slots(body: Body, placeholders: int) -> tuple[object, tuple[int, ...]]:
    """The identity of ``body`` under the numbering of its placeholders that does not depend on the order the
    lowered body reads its operands in — of every numbering, the one whose body digests smallest — and that
    numbering, as the slot each placeholder takes. :func:`_abstracted` numbers placeholders by first appearance,
    and the same contraction reads its weight first under a block amax and its activation first elsewhere, which
    made the two occurrences two groups, each recomputing the contraction. Past four placeholders the numbering
    stays as found."""
    from emmy.compiler.ir.stmt import canonicalize_identity  # noqa: PLC0415 — identity imports the tile IR

    found = tuple(range(placeholders))
    best = (canonicalize_identity(body), found)
    if 1 < placeholders <= 4:
        for slots in permutations(found):
            if slots == found:
                continue
            renamed = _reindexed(body, {f"{_PLACEHOLDER}{i}": Var(f"{_PLACEHOLDER}{slot}") for i, slot in enumerate(slots)})
            candidate = canonicalize_identity(renamed)
            if (candidate.key, candidate.arguments) < (best[0].key, best[0].arguments):
                best = (candidate, slots)
    return best


def _group_contractions(seams: list[CutSite], axes: tuple) -> tuple[tuple[CutSite, ...], list[CutSite]]:
    """ONE seam per contraction: every channel that computes the same contraction — the same input cone, weight and
    reduction once its free operand indices are abstracted — shares one workspace laid out in the contraction's own
    coordinates over the union of the addresses its channels read. The producer is the contraction itself, swept
    over that space; each channel reads the workspace at its own address. Returns the contraction seams and the
    seams this does not apply to."""
    forms = {}
    rest = []
    for index, seam in enumerate(seams):
        found = _contraction_forms(seam, axes)
        if found is None:
            rest.append(seam)
        else:
            forms[index] = found
    groups: dict[tuple, list] = {}
    for index, found in forms.items():
        for position, (key, expressions, ranges, slots) in found.items():
            groups.setdefault(key, []).append((index, position, expressions, ranges, slots))
    built = []
    for members in groups.values():
        # The workspace is laid out in the nest order of the first member's loops: its coordinates by the scope position
        # of the innermost axis each reads, the one the consumer varies fastest last, so that consumer reads the rows
        # it stores contiguously; two at one depth keep their digest-min slot order. Every other member reads it
        # through the slots its own placeholders share with the first's. Not the order the lowered body names the
        # operands in: that is the normal form's statement order, which a spelling change moves.
        first_index, _, first_expressions, _, first_slots = members[0]
        scope = {axis.name: position for position, axis in enumerate(seams[first_index].axes)}
        depth = [max(scope[name] for name in expression.free_vars()) for expression in first_expressions]
        first = tuple(sorted(first_slots, key=lambda slot: (depth[first_slots.index(slot)], slot)))
        members = [
            (index, position, tuple(expressions[slots.index(slot)] for slot in first), tuple(ranges[slots.index(slot)] for slot in first))
            for index, position, expressions, ranges, slots in members
        ]
        dtypes = {seams[index].dtypes[position] for index, position, *_ in members}
        space = []
        for slot in range(len(members[0][2])):
            spans = [ranges[slot] for *_, ranges in members]
            if not isinstance(spans[0][1], int):
                space.append(spans[0])
                continue
            lo = min(lo for lo, _ in spans)
            hi = max(lo + extent - 1 for lo, extent in spans)
            space.append((lo, hi - lo + 1))
        group = ContractionGroup(
            members=tuple((seams[index].node, position, expressions, ranges) for index, position, expressions, ranges in members),
            space=tuple(space),
            dtype=next(iter(dtypes)) if len(dtypes) == 1 else F32,
        )
        built.append((group, [index for index, *_ in members]))
    # Contractions whose channels share a seam node are one decision: the node is replaced by reads of all of them.
    parent = list(range(len(built)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    owner: dict[int, int] = {}
    for number, (_, indices) in enumerate(built):
        for index in indices:
            if index in owner:
                parent[find(number)] = find(owner[index])
            else:
                owner[index] = number
    components: dict[int, list[int]] = {}
    for number in range(len(built)):
        components.setdefault(find(number), []).append(number)
    out = []
    for numbers in components.values():
        indices = list(dict.fromkeys(index for number in numbers for index in built[number][1]))
        indices.sort()
        anchor = seams[indices[0]]
        out.append(
            CutSite(
                node=anchor.node,
                spelling=anchor.spelling,
                axes=(),
                dtypes=tuple(built[number][0].dtype for number in numbers),
                aliases=tuple(seams[index].spelling for index in indices[1:]),
                contraction=tuple(built[number][0] for number in numbers),
            )
        )
    return tuple(out), rest


def _read_at(rn: str, mn: str, rep: tuple, member: tuple) -> Expression | None:
    """The address a clustered copy reads the representative's workspace at along ``rn``, or ``None``;
    ``rep`` and ``member`` are their :func:`_value_forms`.

    The copy's value sits in the cell its own workspace would store it at. Both read the coordinate
    plainly, or through one expression with the same values: that cell. The representative reads it
    plainly and the copy through an expression whose values lie on the representative's axis: that
    expression at the cell. The representative's workspace holds the cell there when it stores the
    axis plainly, and at the copy's own coordinate when both store it alike. Anything else is not
    the same value at one address."""
    (_, rep_reads, rep_at, rep_axes), (_, member_reads, member_at, member_axes) = rep, member
    cell, read, own = member_at.get(mn, Var(mn)), member_reads.get(mn), member_axes.get(mn)
    span = range(own.extent.as_static()) if read is not None and own.extent.is_static else None
    if rn in rep_reads:
        want = rep_reads[rn].substitute({rn: Var(mn)})
        if read != want and (span is None or any(read.eval({mn: value}) != want.eval({mn: value}) for value in span)):
            return None
    elif read is not None:
        extent = rep_axes[rn].extent
        if span is None or not extent.is_static:
            return None
        values = {read.eval({mn: value}) for value in span}
        if min(values) < 0 or max(values) >= extent.as_static():
            return None
        cell = read.substitute({mn: cell})
    if rn not in rep_at:
        return cell
    return Var(mn) if rep_at[rn].substitute({rn: Var(mn)}) == cell else None


def _channel_copies(seam: CutSite, axes: tuple) -> dict[int, tuple[int, dict[str, Expression]]]:
    """The components of ONE seam that are another component read at other coordinates, as
    ``{position: (position read, {axis: address})}``. Lifting folds every contraction over one input
    into one twin, so RoPE's rotate-half copies of a projection become channels beside the plain one,
    and each channel reads the weight again. Compared one component at a time, a copy is the plain
    channel's value at the address its index expression computes (:func:`_read_at`), so the workspace
    stores the plain channel and the copy reads it there."""
    node = seam.node
    if len(node.exposes) < 2 or node.twist is not None or node.observe is not None or seam.frontier is not None or seam.owned is not None:
        return {}  # a twisted or observed state is one whole: its components depend on each other
    scoped = tuple(axis.name for axis in seam.axes if axis.name in seam.node.free_axes)
    forms = [_value_forms(replace(seam, node=seam.node.exposing((name,))), axes) for name in seam.node.exposes]
    # Within one value the channel reading the fewest coordinates through an expression holds it.
    reps = {}
    for position, ((form,), _reads, *_) in sorted(enumerate(forms), key=lambda item: len(item[1][1])):
        reps.setdefault(form, position)
    copies: dict[int, tuple[int, dict[str, Expression]]] = {}
    for position, ((form,), *_) in enumerate(forms):
        rep = reps[form]
        if rep == position or seam.dtypes[rep] != seam.dtypes[position]:
            continue
        mapping = {name: _read_at(name, name, forms[rep], forms[position]) for name in scoped}
        if all(read is not None for read in mapping.values()):
            copies[position] = (rep, mapping)
    return copies


def _channels(node: Fold, names: tuple[str, ...]) -> Fold:
    """``node`` computing only the components ``names``, every operand it no longer reads dropped."""
    return node.exposing(names).pruned(names)


def _unchanged(pieces: tuple, members) -> bool:
    return len(pieces) == len(members) and all(piece is member for piece, member in zip(pieces, members, strict=True))


@dataclass(frozen=True)
class _InlineReads:
    """A term's lift statements that become workspace reads: ``((name, load), …)``, each value the lift defines
    replaced by the load that reads it back (:attr:`CutSite.inline_siblings`). Unlike a replaced edge the term
    stays, and the cut's other replacements still apply inside it. ``stored`` names the values the kernel's boundary
    stores read, which a lift keeps beside its results."""

    reads: tuple
    stored: frozenset


def _merged_replacement(held, new):
    """One target's replacement when two seams name it: a whole replaced edge wins over reads inside its lift,
    which no longer exists; inline reads of two values in one lift add up; of two whole replacements the later
    stands."""
    if isinstance(held, _InlineReads) and isinstance(new, _InlineReads) and held is not new:
        return _InlineReads((*held.reads, *new.reads), held.stored | new.stored)
    return held if isinstance(new, _InlineReads) and isinstance(held, tuple) else new


def _read_inline(node: Fold, inline: _InlineReads) -> tuple[Fold, dict[str, str]]:
    """``node`` with each inline copy's definition replaced by its workspace read under the copy's own name, and the
    statements and operand edges only that copy read dropped; beside it, the tag each read carries, which
    :func:`_follow_reads` puts on the read and on what the lift derives from it."""
    loads = dict(inline.reads)
    body = Body(
        tuple(
            loads[defined[0]].replace(names=defined) if len(defined := tuple(stmt.defines())) == 1 and defined[0] in loads else stmt
            for stmt in node.lift.body
        )
    )
    defined = {name for stmt in body for name in stmt.defines()}
    members = tuple(body.backward_cone((*node.lift.results, *(inline.stored & defined))).members)
    used = Body(members).ssa_uses | set(node.lift.results)
    lead = 1 if node.base is not None else 0
    params = node.lift.params[lead:]
    operands: list[Fold] = []
    bound: list[str] = []
    for edge in node.operands:
        slots, params = params[: len(edge.exposes)], params[len(edge.exposes) :]
        if set(slots) & used:
            operands.append(edge)
            bound.extend(slots)
    lift = Lambda.closing((*node.lift.params[:lead], *bound), Body(members), node.lift.results)
    return node.replace(operands=tuple(operands), lift=lift), {name: load.name.removeprefix(name) for name, load in loads.items()}


def _replace_member(member, targets: dict[int, tuple], renamed: dict[str, str]):
    if isinstance(targets.get(id(member)), tuple):
        # A storage-frontier residue retains operand edges. Apply nested cuts there too, just
        # as in the encode producer, so both sides reuse a separately materialized scale.
        return tuple(_replace_fold(piece, targets, renamed) if isinstance(piece, Fold) else piece for piece in targets[id(member)])
    if isinstance(member, Fold):
        return (_replace_fold(member, targets, renamed),)
    nested = member.nested()
    if not nested:
        return (member,)
    bodies = []
    changed = False
    for body in nested:
        replaced = tuple(piece for child in body for piece in _replace_member(child, targets, renamed))
        changed = changed or not _unchanged(replaced, body)
        bodies.append(Body(replaced))
    return (member.with_bodies(tuple(bodies)) if changed else member,)


def _follow_reads(before: Fold, after: Fold, renamed: dict[str, str], lift_reads: dict[str, str] | None = None) -> Fold:
    """``after`` with every value its statements DERIVE from a re-spelled read re-spelled the same way.

    :func:`_read_name` tags a workspace read because the value can still be computed in place
    beside it. The same holds one step on: a statement over that read is a different statement from
    the one still computed in place — ``v = in0__ws… + b`` beside ``v = in0 + b`` — and a lowered
    scope binds a name once, so under one name the pair is the same SSA fault (a name defined
    twice). Each such definition takes the tags of the reads it depends on; a statement that
    reads no workspace keeps its name and still shares with its in-place copy. The term's readers
    follow through :attr:`~emmy.compiler.ir.pure.fold.Fold.applied`, which is what walks the rename
    up the tree, one rebuilt term at a time. It stops at a reduce: a carried state keeps its name,
    because a twisted carrier's tile offer reads it. ``renamed`` collects what was minted, for the
    boundary stores. ``lift_reads`` tags the workspace reads the lift itself holds (:func:`_read_inline`).
    """
    was = {param: edge.exposes[slot] for param, edge, slot in before.bindings}
    tags = {param: now.removeprefix(was[param]) for param, edge, slot in after.bindings if (now := edge.exposes[slot]) != was[param]}
    tags.update(lift_reads or {})
    for stmt in after.lift.body:
        read = sorted({tags[name] for name in Body((stmt,)).ssa_uses if name in tags})
        tags.update((name, "".join(read)) for name in stmt.defines() if read)
    names = {name: f"{name}{tag}" for name, tag in tags.items() if name not in was}
    renamed.update(names)
    return after.replace(lift=after.lift.rename(names)) if names else after


def _replace_fold(node: Fold, targets: dict[int, tuple], renamed: dict[str, str]) -> Fold:
    """Replace every stored occurrence of the target Folds in ONE walk — ``targets`` maps
    ``id(node)`` to its replacement stmts. One walk, because the rebuild copies every node on the
    way down: a second walk's target objects no longer exist in the first walk's output, so
    sequential replacement silently loses every decision after the first. IDENTITY-PRESERVING off
    the replacement spine: a subtree holding no target returns the SAME object, so untouched
    Lambdas are not reconstructed (construction normalization over a large fused body is where a
    copying walk turns quadratic) and shared-node grouping keeps its identities.

    An operand's replacement is POSITIONAL — one entry per component the edge exposed — and
    ``None`` there means the reader takes that component no more (:func:`_kept_components`). The
    param it bound goes with it: params past the iteration var bind the operands' components in
    order, so a dropped entry that left its param behind would turn a value into a free coordinate
    the kernel can hand no extent."""
    inline = targets.get(id(node))
    node, lift_reads = _read_inline(node, inline) if isinstance(inline, _InlineReads) else (node, {})
    operands: list = []
    bound: list[bool] = []
    for edge in node.operands:
        pieces = _replace_member(edge, targets, renamed)
        components = len(edge.exposes) if isinstance(edge, Fold) else 0
        if any(piece is None for piece in pieces):
            bound.extend(piece is not None for piece in pieces)
            pieces = tuple(piece for piece in pieces if piece is not None)
        else:
            bound.extend([True] * components)
        operands.extend(pieces)
    operands = tuple(operands)
    body = tuple(piece for stmt in node.lift.body for piece in _replace_member(stmt, targets, renamed))
    if _unchanged(operands, node.operands) and _unchanged(body, node.lift.body) and not lift_reads:
        return node
    lift = node.lift.replace(body=Body(body))
    if not all(bound):
        lead = 1 if node.base is not None else 0
        params = node.lift.params
        head, slots, tail = params[:lead], params[lead : lead + len(bound)], params[lead + len(bound) :]
        lift = lift.replace(params=(*head, *(name for name, keep in zip(slots, bound, strict=True) if keep), *tail))
    return _follow_reads(node, node.replace(operands=operands, lift=lift), renamed, lift_reads)


def _without_identity_casts(node: Fold, dtypes: dict[str, object]) -> Fold:
    """``node`` with each projection that only converts one workspace read to the dtype that workspace
    already stores replaced by the read itself, under the projection's name. A reader's rounding
    becomes such a copy once the workspace stores the rounded dtype (:func:`_narrowed_reads`), and
    left in place it keeps the edge a computed cone: the chunk tier streams V only from a slab."""
    targets: dict[int, tuple] = {}
    for site in sites(node)[1:]:
        proj = site.node
        if not isinstance(proj, Fold) or proj.axis is not None or len(proj.operands) != 1 or len(proj.lift.body) != 1:
            continue
        (stmt,) = proj.lift.body
        slab = proj.operands[0].as_slab() if isinstance(proj.operands[0], Fold) else None
        if slab is None or not isinstance(stmt, Assign) or not isinstance(stmt.value, Var) or (stmt.value.name,) != proj.lift.params[:1]:
            continue
        if dtypes.get(slab.load.input) == stmt.dtype:
            targets[id(proj)] = (Fold.slab(slab.load.replace(names=(stmt.name,))),)
    return _replace_fold(node, targets, {}) if targets else node


def _defined_values(root: Fold, skip: int | None = None) -> set[str]:
    """Every value a term of ``root``'s tree exposes or defines, leaving out the subtree at ``skip``."""
    out: set[str] = set()
    pending, seen = [root], set()
    while pending:
        node = pending.pop()
        if id(node) in seen or id(node) == skip:
            continue
        seen.add(id(node))
        out |= set(node.exposes) | node.step().defined
        pending.extend(node.operands)
    return out


def _strands_a_store(root: Fold, node: Fold, stored: set[str]) -> bool:
    """Whether a boundary store writes a value that only ``node``'s interior defines."""
    inside = stored & (_defined_values(node) - set(node.exposes))
    return bool(inside - _defined_values(root, skip=id(node))) if inside else False


def _stored_values(tile: TileOp) -> set[str]:
    """The values the kernel's boundary stores read — what they write, and what their coordinates and guards
    name — spelled the way the tree's terms name them: ``Fold.lower`` re-spells a store naming a bound param
    as the operand result it binds."""
    if not isinstance(tile.op, Fold):
        return set()
    spelled = dict(zip(tile.op.lift.params, tile.op.applied.params, strict=True))
    return {spelled.get(name, name) for store in tile.output_specs for name in store.reads}


def _kept_components(tile: TileOp) -> dict[int, tuple[str, ...]]:
    """Per stored edge, the result components its READERS take — what :meth:`Fold.lower` places.

    A term may carry more components than any one reader wants: six channels folded into one
    reduce, each occurrence read for a single accumulator. A cut that materialized all six would
    write five workspaces nothing loads back, and the backend's liveness plan refuses a scratch
    buffer with no consuming launch. A boundary store keeps the component it writes; an interior
    store keeps its defining subtree without making every enclosing result a workspace output.
    """
    if not isinstance(tile.op, Fold):
        return {}
    # Compare in the stores' applied spelling, or a store of an operand's own result reads as a
    # name no edge exposes.
    return tile.op.read_components(frozenset(_stored_values(tile)))


def _unit(axis) -> bool:
    return axis.extent.is_static and axis.extent.as_static() == 1


def _workspace_axes(seam: CutSite, produced: Fold) -> tuple:
    """The seam axes the PRODUCED piece actually sweeps — its workspace dimensions. ``produced``
    is the seam node, or the frontier prefix when the seam materializes at a storage waypoint.

    Static unit axes consume no additional storage, but retain the producer's schedule geometry.
    Dropping one lets a later split axis take its place as a contraction fragment axis even though
    operand indices still read it as the outer partition coordinate."""
    read = _external_reads(produced)
    return tuple(axis for axis in seam.axes if axis.name in read or _unit(axis))


def _weight_ordered(axes: tuple, produced: Fold, inputs) -> tuple:
    """``axes`` with those the weight of the contraction under ``produced`` owns, read straight from global memory,
    in that weight's layout order, largest stride first; the other axes keep their places. A weight strided along its
    reduction axis puts the contraction's tile column on the axis it is unit-stride along (``Sched._derive_mn``), so
    the workspace its fragments write runs that axis fastest: a projection viewed and transposed downstream otherwise
    writes its column strided. A weight unit-stride along its reduction axis leaves the column to the workspace, which
    keeps the parent's order."""
    pending = [produced]
    while pending:
        node = pending.pop()
        pending.extend(node.operands)
        view = node.as_contraction()
        weight = node.bilinear_channels()[0][1].as_slab() if view is not None else None
        if weight is None:
            continue
        reduction = gmem_axis_step(weight.load, view.axis, inputs)
        if reduction is None or abs(reduction[0]) == 1:
            return axes
        steps = {axis.name: gmem_axis_step(weight.load, axis.name, inputs) for axis in axes if axis.name in view.right_axes}
        if len(steps) < 2 or any(step is None or step[1] for step in steps.values()):
            return axes
        owned = iter(sorted((axis for axis in axes if axis.name in steps), key=lambda axis: -abs(steps[axis.name][0])))
        return tuple(next(owned) if axis.name in steps else axis for axis in axes)
    return axes


def _workspace_strides(produced: Fold, axes: tuple) -> dict[str, tuple[int, int]]:
    """``{coordinate: (d, c)}`` for each coordinate the stored terms read only as ``i // d`` and ``i % c``.

    Such a value holds one stored cell per ``(i // d, i % c)``: ``c`` of every ``d`` cells, at
    ``(i // d) * c + i % c``. With no remainder (``c = 1``) that is one cell per group of ``d``
    (GQA's k read at the head ``h // 2``); with one it is a fused (head, head-dim) channel whose
    head is divided again (GQA's v read at ``(i // 128 // 2) * 128 + i % 128``), stored once per
    kv head instead of once per q head. Different divisors share their greatest common divisor,
    which the remainder must divide; a direct read, or a coordinate a statement computes with,
    keeps the full extent. Read the stored terms, including coordinate predicates."""
    out: dict[str, tuple[int, int]] = {}
    for axis in axes:
        name = axis.name
        reads: set[tuple[str, int]] = set()
        plain = False
        pending = [produced]
        while pending:
            term = pending.pop()
            pending.extend(term.operands)
            if name not in term.free_axes:
                continue
            plain = plain or term.observe is not None or name in term.lift.results
            for stmt in term.lift.body.iter():
                plain = plain or (not isinstance(stmt, Load) and name in stmt.deps())
                for expression in stmt.expressions():
                    reads.update(_divmod_reads(expression, name))
        divisors = [value for op, value in reads if op == "/"]
        remainders = {value for op, value in reads if op == "%"}
        if plain or ("", 1) in reads or not divisors or len(remainders) > 1:
            continue
        d, c = gcd(*divisors), next(iter(remainders), 1)
        if d <= c or d % c or (c > 1 and not (axis.extent.is_static and axis.extent.as_static() % d == 0)):
            continue
        out[name] = (d, c)
    return out


def _workspace_layout(produced: Fold, axes: tuple) -> tuple[tuple, dict[str, tuple[int, int]], tuple]:
    """The workspace ``produced`` writes over ``axes``: each axis at the extent it keeps under its
    :func:`_workspace_strides` ``(d, c)``, those strides, and where each coordinate's value is stored:
    ``(i // d) * c + i % c``."""
    strides = _workspace_strides(produced, axes)
    stored, index = list(axes), [Var(axis.name) for axis in axes]
    for position, axis in enumerate(axes):
        if (stride := strides.get(axis.name)) is not None:
            (d, c), i = stride, Var(axis.name)
            stored[position] = replace(axis, extent=axis.extent.ceil_div(d) if c == 1 else Dim(axis.extent.as_static() // d * c))
            index[position] = i / d if c == 1 else (i / d) * c + BinaryExpression("%", i, Literal(c, "int"))
    return tuple(stored), strides, tuple(index)


def _stored_cells(produced: Fold, axes: tuple, strides: dict[str, tuple[int, int]]) -> Fold:
    """``produced`` swept over the cells its workspace stores: coordinate ``j`` is the original ``(j // c) * d + j % c``,
    folded under ``j``'s range so ``i // d`` and ``i % c`` read back as ``j // c`` and ``j % c``."""
    for axis in axes:
        if (stride := strides.get(axis.name)) is None:
            continue
        d, c = stride
        if c == 1:
            produced = produced.rewrite(lambda name: name, Sigma({axis.name: Var(axis.name) * d}))
            continue
        folding = Sigma(
            {axis.name: (Var(axis.name) / c) * d + BinaryExpression("%", Var(axis.name), Literal(c, "int"))},
            SimplifyCtx(ranges={axis.name: Interval(0, axis.extent.as_static() - 1)}),
        )
        produced = produced.rewrite(lambda name: name, folding)
    return produced


def _divisor(expression, name: str) -> int | None:
    """What ``expression`` divides the bare coordinate ``name`` by through positive integer divisions, or ``None``."""
    if expression == Var(name):
        return 1
    if not (isinstance(expression, BinaryExpression) and expression.op in ("/", "//") and isinstance(expression.right, Literal)):
        return None
    if expression.right.dtype != "int" or expression.right.value <= 0 or (inner := _divisor(expression.left, name)) is None:
        return None
    return inner * int(expression.right.value)


def _substitute_and_fold(produced: Fold, name: str, sigma: Sigma, ctx: SimplifyCtx) -> Fold:
    """``produced`` with the coordinate ``name`` substituted and every index folded against ``ctx``.

    Applied per STATEMENT, not to the term: a free coordinate is a lift PARAM, so a σ handed the
    term is dropped as shadowed exactly where it has work to do. Each lift is re-closed instead —
    the substituted name leaves the param list and :meth:`Lambda.closing` appends the two the body
    now reads, as TRAILING params, which is where a coordinate already sat and is what keeps the
    operand correspondence in the prefix untouched. A fold over an axis of the same name binds that
    name for itself and its operands, so it is left whole. The fold is the point: the whole gain is that
    ``i / c`` and ``i % c`` collapse to the bare split coordinates."""
    if produced.axis == name:
        return produced
    folding = Sigma(dict(sigma.mapping), ctx)
    operands = tuple(_substitute_and_fold(edge, name, sigma, ctx) for edge in produced.operands)
    body = Body(stmt.rewrite(lambda n: n, folding) for stmt in produced.lift.body)
    lift = Lambda.closing(tuple(p for p in produced.lift.params if p != name), body, produced.lift.results)
    return produced.replace(operands=operands, lift=lift)


def _divmod_in_edge(edge: Fold, name: str, factor: int) -> tuple[bool, bool]:
    """``(the edge reads name / factor, the edge reads name's low part)`` anywhere under it.

    A division by a multiple of ``factor`` reads the high part too: ``i // (factor * g)`` is the
    high part divided again, as GQA's k reads the head. The low part is ``name % factor`` or
    ``name`` itself: a plain read depends on both halves, as a workspace indexed by the fused
    name does when a cut materialized one operand at it."""
    div = low = False
    pending = [edge]
    while pending:
        term = pending.pop()
        pending.extend(term.operands)
        for stmt in term.lift.body.iter():
            for expression in stmt.expressions():
                for op, value in _divmod_reads(expression, name):
                    high = op == "/" and value % factor == 0
                    div = div or high
                    low = low or not high
    return div, low


def _divmod_reads(expression, name: str) -> list[tuple[str, int]]:
    """How ``expression`` reads the coordinate ``name``: ``("/", d)`` per outermost chain of integer
    divisions (``(i // a) // b`` reads ``i // (a * b)``), ``("%", m)`` per remainder, ``("", 1)``
    per bare use."""
    parts = tuple(expression.subterms())
    chains = {
        id(part): divisor
        for part in parts
        if isinstance(part, BinaryExpression) and (divisor := _divisor(part, name)) is not None and divisor > 1
    }
    inner = {id(part.left) for part in parts if id(part) in chains}
    reads = [("/", divisor) for key, divisor in chains.items() if key not in inner]
    reads += [
        ("%", int(part.right.value))
        for part in parts
        if isinstance(part, BinaryExpression)
        and part.op == "%"
        and part.left == Var(name)
        and isinstance(part.right, Literal)
        and part.right.dtype == "int"
        and isinstance(part.right.value, int)
        and part.right.value > 1
    ]
    uses = sum(isinstance(part, Var) and part.name == name for part in parts)
    return reads + [("", 1)] * (uses - len(reads))


def _divmods(produced: Fold, name: str) -> set[tuple[str, int]]:
    """How the terms under ``produced`` read the coordinate ``name`` (:func:`_divmod_reads`)."""
    reads: set[tuple[str, int]] = set()
    pending = [produced]
    while pending:
        term = pending.pop()
        pending.extend(term.operands)
        if name in term.free_axes:
            for stmt in term.lift.body.iter():
                for expression in stmt.expressions():
                    reads.update(_divmod_reads(expression, name))
    return reads


def _straddles_a_contraction(produced: Fold, name: str, factor: int) -> bool:
    """Whether the pair straddles ONE contraction's operands — the div feeding a DIFFERENT edge
    from the mod.

    That straddle IS the pathology, and nothing weaker is. It says the contraction's A operand is
    indexed by ``name / factor`` while its B operand contracts into ``name % factor``, so A depends
    on the axis B reduces over and the term is not a matmul the warp tier can tile. A coordinate
    that merely happens to carry a divmod somewhere — a flat index a reduce walks, a strided read —
    is an ordinary coordinate, and splitting it only re-spells a kernel that was already scheduled.
    """
    pending = [produced]
    while pending:
        term = pending.pop()
        pending.extend(term.operands)
        if term.axis is None or len(term.free_axes) < 2:
            # TWO free axes or nothing: the pathology presupposes the contraction already HAS an m
            # and an n and that the fused pair is one of them, so splitting only un-entangles what
            # the tier could otherwise tile. A contraction with ONE free axis is a different shape
            # — splitting INVENTS its second dimension — and the DeepSeek V4 post block measured
            # what that costs: its piece stopped completing a single iteration in 90 s.
            continue
        divs = {position for position, edge in enumerate(term.operands) if _divmod_in_edge(edge, name, factor)[0]}
        mods = {position for position, edge in enumerate(term.operands) if _divmod_in_edge(edge, name, factor)[1]}
        if divs and mods and (divs - mods or mods - divs):
            return True
    return False


def _fused_pair_factor(produced: Fold, axes: tuple) -> tuple[str, int] | None:
    """A grid coordinate read as ``i / c`` beside ``i % c`` or ``i`` itself is TWO coordinates
    wearing one name — ``(the axis, c)``, or ``None``. The plain read is a workspace a cut stored
    at the fused index: the other operand of the same contraction still reads ``i / c``.

    Attention's (head, head-dim) pair arrives fused: the projection downstream reshapes the
    attention output to one flat width, and a cut inherits that spelling. While the pair stays
    fused the contraction's A operand is indexed by ``i / c`` — it DEPENDS on the axis the B
    operand contracts into — which is not a matmul, so the warp tier never offers a tile and the
    piece falls to a per-cell reduce that walks the whole reduction once per ``c``. Splitting the
    name restores the batched matmul the tier already schedules elsewhere.

    Distinct from :func:`_workspace_strides`, which claims a coordinate used only as ``i // d``
    and rightly declines this one: a remainder beside the division is not a narrower workspace,
    it is a second axis."""
    for axis in axes:
        name = axis.name
        if not axis.extent.is_static:
            continue
        extent = axis.extent.as_static()
        reads = _divmods(produced, name)
        divisors = {value for op, value in reads if op == "/"}
        remainders = {value for op, value in reads if op == "%"}
        # The pair's factor is the finest division; a coarser one that it divides reads the high
        # part again (GQA's k at ``head // group``), which the split folds to ``hi // group``.
        factor = min(divisors, default=0)
        if divisors and all(value % factor == 0 for value in divisors) and remainders <= {factor} and (remainders or ("", 1) in reads):
            if 1 < factor < extent and extent % factor == 0 and _straddles_a_contraction(produced, name, factor):
                return name, factor
    return None


def _split_fused_pair(produced: Fold, axes: tuple, index: tuple) -> tuple[Fold, tuple, tuple, tuple]:
    """``(tree, grid axes, write index, minted axes)`` with one fused pair split back into two.

    The substitution ``i -> hi * c + lo`` is an exact change of iteration variables, so the tree
    keeps its meaning whatever the detector decided; what changes is that the operands' ``i / c``
    and ``i % c`` fold to the bare coordinates the contraction wants. The WRITE keeps the fused
    index and the workspace its shape, so the sibling that reads it back needs no adjustment —
    only the grid is two-dimensional where it was one."""
    found = _fused_pair_factor(produced, axes)
    if found is None:
        return produced, axes, index, ()
    name, factor = found
    axis = next(a for a in axes if a.name == name)
    extent = axis.extent.as_static()
    taken = {a.name for a in axes} | set(produced.free_axes)
    hi, lo = (f"{name}_{suffix}" for suffix in ("hi", "lo"))
    while hi in taken or lo in taken:
        hi, lo = f"{hi}_", f"{lo}_"
    fused = BinaryExpression("+", BinaryExpression("*", Var(hi), Literal(factor, "int")), Var(lo))
    ranges = {hi: Interval(0, extent // factor - 1), lo: Interval(0, factor - 1)}
    produced = _substitute_and_fold(produced, name, Sigma({name: fused}), SimplifyCtx(ranges=ranges))
    minted = (Axis(name=hi, extent=Dim(extent // factor)), Axis(name=lo, extent=Dim(factor)))
    grid = tuple(part for a in axes for part in (minted if a.name == name else (a,)))
    return produced, grid, tuple(expression.substitute({name: fused}) for expression in index), minted


def _buffer_reads(node: Fold) -> set[str]:
    """The gmem buffers ``node``'s STORED tree reads — every lift body's loads, through the operand
    edges (a slab's body is its one load). Read off the tree, never by lowering it."""
    out = {load.input for load in node.lift.body.loads}
    for edge in node.operands:
        out |= _buffer_reads(edge)
    return out


def _piece_inputs(root: Node, fold: Fold, first: tuple[str, ...] = (), stores: tuple = ()) -> list[str]:
    """A piece's graph inputs: its workspaces, then every buffer of ``root``'s the piece reads — and the buffer a
    state among its ``stores`` starts from.

    The read set is the STORED tree's (:func:`_buffer_reads`), walked through the operand edges a
    body cannot reach. A walk that stopped at the stored body named fewer inputs than the kernel
    went on to read; the workspace producers then had no consumer edge, were pruned as orphans,
    and the launch asked for a buffer nothing had allocated."""
    reads = _buffer_reads(fold) | {store.write.seed for store in stores if isinstance(store.write, Carry)}
    return [*first, *(name for name in root.inputs if name in reads)]


def _input_fragment(match: Match, root: Node) -> Graph:
    fragment = Graph()
    for name in root.inputs:
        fragment.add_node(op=InputOp(), inputs=[], output=match.graph.buffer(name), node_id=name)
    return fragment


#: The temporary every piece of a placement cut travels under while the fragment is spliced in.
#: One suffix per rewrite (``_split`` mints ``__split``), so a fragment's names say which decision
#: minted them.
_PLACED = "__placed"


def output_map(root: Node) -> dict[str, str]:
    """Stable temporary output names used by every cut sibling of ``root``."""
    return {name: f"{name}{_PLACED}" for name in root.buffer_names()}


def _in_source_order(stores: tuple, order: list[str]) -> tuple:
    """``stores`` in the kernel's own output-specification order. The ownership partition groups by
    region; ``apply_output_specs`` reads consecutive same-path stores as one sweep nest, so the
    pieces must keep the order the kernel spelled rather than the order the partition returned."""
    return tuple(sorted(stores, key=lambda store: order.index(store.write.output)))


def _region_term(regions: tuple, body, stores: tuple) -> Fold:
    """A zero-axis term over ``regions`` and the projection statements they own, exposing what the
    ``stores`` that stay with it read: the values they are written from, and the values among their
    coordinates and guards (a scatter's row) that the regions or the body define. The results are named
    rather than derived from the body's last definition: a piece may own several stores, and one
    that owns a store read straight off a region has no body at all."""
    bound = tuple(name for region in regions for name in region.exposes)
    body = Body.coerce(body)
    defined = {*bound, *(name for stmt in body for name in stmt.defines())}
    values = tuple(dict.fromkeys(value for store in stores for value in store.write.values))
    results = (*values, *(name for store in stores for name in store.reads if name in defined and name not in values))
    return Fold(operands=regions, lift=Lambda.closing(bound, body, tuple(dict.fromkeys(results))))


def _over(regions: tuple, owners: set[int], stores: tuple) -> tuple:
    """The operand terms a piece writing ``stores`` is built over, in the kernel's operand order: the regions at the
    positions ``owners``, and each region those stores read only for a coordinate or a guard (a scatter's row), which
    owns no output and rides with them (:func:`~emmy.compiler.ir.tile.ops.output_regions`)."""
    reads = {name for store in stores for name in store.reads}
    return tuple(
        region for index, (region, _, owned) in enumerate(regions) if index in owners or (not owned and reads & set(region.exposes))
    )


def _region_piece(tile: TileOp, regions: tuple, tail, stores: tuple, split_consumed: bool, spelling: str, shapes: dict):
    """One output-owning piece: the regions' term, the outputs they produce, and the PARENT's free
    axes. The placement is deliberately the parent's and not the seam's own axes — the piece is a
    kernel writing the kernel's own outputs, so its grid is settled by the same shared-sweep
    promotion that settles any single-output kernel's, applied now that the sibling's stores are no
    longer in the intersection."""
    piece = TileOp(
        op=_region_term(regions, tail, stores),
        place=Placement(free=tuple(tile.place.free)),
        axes=tile.axes,
        output_specs=stores,
        split_consumed=split_consumed,
    )
    return replace(reformed(piece, shapes), knobs=consume_kernel_row(piece.knobs))


def _read_name(name: str, token: str, ordinal: int | None = None) -> str:
    """The SSA name a workspace read binds: the cone's own result name, tagged with the seam whose
    workspace it now comes from (and, for a clustered duplicate, its ordinal in the cluster).

    A lowered body reads PRODUCER names throughout — a consumer's params are spelled as the result
    names of the edge they bind (:attr:`~emmy.compiler.ir.pure.fold.Fold.applied`) — so an edge's
    result name is what the emitted kernel declares, and the cone's own name is NOT unique among
    what one kernel binds. The value a cut materializes can still be computed in place beside the
    read: a structurally equal cone the replacement did not reach (replacement follows object
    sharing), or a second seam exposing that same value. Under one name those are two declarations
    at two different addresses, which is an SSA fault (a name defined twice in one scope). Reads of ONE
    workspace at one address keep one name, so the emitted body
    still binds each value once. What a reader derives from the read carries the tag on
    (:func:`_follow_reads`).
    """
    return f"{name}__ws{token}" if ordinal is None else f"{name}__ws{token}s{ordinal}"


def _indexed_read(seam: CutSite, own: str, channel: int, correspondence: tuple, held: dict, indexes: dict, token: str, ordinal: int):
    """One indexed sibling's read, or no edge when its component has no reader."""
    if channel not in held:
        return None
    mapping = dict(correspondence)
    mapping.update({axis.name: Literal(0, "int") for axis in seam.axes if _unit(axis) and axis.name not in mapping})
    return Fold.slab(
        Load(
            names=(_read_name(own, token, ordinal),),
            input=held[channel],
            index=tuple(expression.substitute(mapping) for expression in indexes[channel]),
        )
    )


def _producer_order(pieces) -> list:
    """Topologically order cut producers by the workspaces their stored Fold reads.

    Containment can make one produced piece read another even when the corresponding seams have
    no provider requirement. Dependency COUNT is not an order: two pieces may each read one
    workspace while one of those workspaces is produced by the other piece.
    """
    workspaces = {buffer for *_, buffers in pieces for buffer in buffers}
    remaining = list(pieces)
    ordered = []
    available: set[str] = set()
    while remaining:
        ready = [piece for piece in remaining if _buffer_reads(piece[1]) & workspaces <= available]
        assert ready, "strict Fold containment makes the cut-workspace dependency graph acyclic"
        ordered.extend(ready)
        available.update(buffer for *_, buffers in ready for buffer in buffers)
        remaining = [piece for piece in remaining if not any(piece is chosen for chosen in ready)]
    return ordered


def _fuse_sibling_producers(fragment: Graph, spelled: dict[str, str], parent: TileOp) -> None:
    """Fuse independent workspace producers through the ordinary Loop IR splicer.

    The consumer is outside each region: its workspace reads are the cuts this decision took.
    Producers with different workspace dependencies stay apart for the same reason. The fused
    producer returns to Tile IR without a schedule, so an output-owning cut can separate it.
    ``spelled`` is each workspace buffer's seam; the fused producer is the piece of the seam set its
    members produced, and carries that set's token.

    A producer nothing reads is dropped first. A chosen seam goes unread when another chosen seam's piece computes it
    in place (a cone under one occurrence of a contraction whose piece is built from another); fused into a piece
    something reads, it was a buffer no launch reads, which the backend refuses as dead scratch.
    """
    fragment.remove_orphans()
    workspace = set(spelled)
    by_dependencies: dict[frozenset[str], set[str]] = {}
    for buffer in spelled:
        if (node := fragment.producer(buffer)) is None:
            continue  # dropped above
        if any(tensor.dtype.logical_elems > 1 for tensor in node.outputs):
            continue  # the Loop splicer cannot remove a packed tensor's storage relation
        if two_pass(node.op.op) is None:
            continue  # no Loop IR of independent reductions to splice
        by_dependencies.setdefault(frozenset(set(node.inputs) & workspace), set()).add(node.id)
    for members in by_dependencies.values():
        if len(members) < 2:
            continue
        _splice_pieces(fragment, members, spelled, parent, "+".join(sorted({spelled[nid] for nid in members})))


def _splice_pieces(fragment: Graph, members: set[str], spelled: dict[str, str], parent: TileOp, seams: str) -> None:
    """Replace the piece nodes ``members`` with ONE piece: their Loop IR spliced by the fusion splicer and lifted as a
    kernel, named by the token of ``seams``, the decision that joined them. The splicer rebuilds each reduction on its
    own, so a twisted fold is spliced in its two-pass form and fused again in the piece."""
    loop_graph = fragment.copy()
    for nid in members:
        tile = loop_graph.nodes[nid].op
        loop_graph.nodes[nid].op = LoopOp(body=replace(tile, op=two_pass(tile.op)).loop_body)
    live = live_outputs_of(loop_graph, members)
    merged = build_merged_region(loop_graph, members, live)
    if merged is None:
        raise ValueError(f"fusion cannot splice cut pieces: {sorted(members)}")
    # Re-cut pieces retain the parent's input ABI, independent of sibling traversal order.
    inputs = (*spelled, *parent.inputs)
    merged = replace(merged, inputs={name: merged.inputs[name] for name in inputs if name in merged.inputs})
    replacement, output_map = wrap_multi_output_fragment(fragment, merged, live)
    merged_node = next(node for node in replacement.nodes.values() if isinstance(node.op, LoopOp))
    fused = lift_kernel(merged_node.op)
    merged_node.op = replace(
        fused,
        op=rewrite_twisted(fused.op, fused.axes),
        split_consumed=any(fragment.nodes[nid].op.split_consumed for nid in members),
    )
    fragment.splice(replacement, consumed=members, output=output_map)


def _join_pieces(fragment: Graph, joins: tuple, spelled: dict[str, str], parent: TileOp) -> None:
    """Splice each joined pair's pieces into one: the node that writes the workspace seam's buffers (a fused sibling
    producer, if the seam's piece joined one) and the output-owning seam's piece."""
    for producer, region in joins:
        workspace = next(buffer for buffer, spelling in spelled.items() if spelling == producer.spelling)
        if (node := fragment.producer(workspace)) is None:
            continue  # nothing read the workspace and its piece was dropped: the region's piece stands alone
        _, stores = region.owned
        members = {node.id, fragment.producer(f"{stores[0].write.output}{_PLACED}").id}
        _splice_pieces(fragment, members, spelled, parent, joined_spelling(producer, region))


#: The node hint a cut leaves on every kernel it mints. A graph fact, like op provenance: each such kernel is a new
#: kernel, which reads only the pins that name it, and the schedule pass reads it as one piece of a cut kernel set.
PIECE = "cut.piece"


def realize(match: Match, root: Node, seams, *, joins: tuple = ()) -> Graph:
    """Build the cut fragment for ``seams`` — one piece per seam plus the ONE sibling piece that
    reads what they produced. A single seam is the two-kernel cut; several seams are one COMPOSED
    placement decision (a pinned compile consumes every scoped PLACE pin that resolves on this
    kernel at once, and the knob row records every spelling).

    A frontier seam cuts at the cone's storage waypoint: the piece computes the encode prefix, the
    workspace holds the raw bits, and the sibling keeps the decode + factor residue as its operand
    cone (which normalization then binds as a raw storage-dtype load with the factors hoisted onto
    the accumulator epilogue). An OUTPUT-OWNING seam writes the kernel's own outputs instead of a
    workspace, and the sibling keeps the rest; the two kinds compose, because a workspace cut nested
    under an output-owning region is applied to that region's term like any other consumer's.

    ``joins`` pairs a workspace seam with an output-owning seam, both among ``seams``: the two pieces are spliced into
    one (:func:`join_pairs`), which writes the workspace and the outputs.

    Every piece leaves its placement open, so it can expose and decide smaller seams. A placement
    cut never erases an earlier cross-CTA decision: every piece inherits the parent's explicit or
    sliced-axis split receipt.

    Every kernel the cut leaves is a new kernel and carries the :data:`PIECE` hint."""
    tile: TileOp = root.op
    split_consumed = tile.split_taken
    owning = tuple(seam for seam in seams if seam.owned is not None)
    contractions = tuple(group for seam in seams for group in seam.contraction)
    # The contractions of one seam are one decision and one producer, named by the seam like any cut piece.
    seam_of = {id(group): seam for seam in seams for group in seam.contraction}
    seams = tuple(seam for seam in seams if seam.owned is None and not seam.contraction)
    pieces = []
    # What each replaced cone's result is called once the consumer reads it back, and what every
    # value derived from such a read is called after it (:func:`_follow_reads`) — the renames this
    # pass mints, collected as they are minted. A term's readers follow them for free (a
    # consumer's params are spelled as the result names of the edge they bind), but the kernel's
    # boundary stores are NOT part of the term: ``TileOp.output_specs`` names the stored value as
    # a plain string, so a store of a renamed value has to be re-spelled here or it names a value
    # the consumer no longer defines.
    read_names: dict[str, str] = {}
    taken = _kept_components(tile)
    stored_values = _stored_values(tile)
    for seam in seams:
        child = seam.node
        front = seam.frontier
        # A workspace holds the components the consumer READS. The piece still folds every
        # channel — a reduce carries its accumulators together — but a component no reader takes
        # is not stored, so no launch is left loading a buffer nothing wrote for it.
        # One workspace serves the representative AND every clustered sibling, so a component any
        # occurrence reads is kept for all of them.
        shared = set(taken.get(id(child), set(child.exposes)))
        for sibling, _, channels in seam.siblings:
            read = taken.get(id(sibling), set(sibling.exposes))
            shared.update(child.exposes[channel] for position, channel in enumerate(channels) if sibling.exposes[position] in read)
        for sibling, addresses in seam.indexed_siblings:
            read = taken.get(id(sibling), set(sibling.exposes))
            shared.update(child.exposes[channel] for own, (channel, _) in zip(sibling.exposes, addresses, strict=True) if own in read)
        shared.update(child.exposes[channel] for *_, channel in seam.inline_siblings)
        # A channel that is another channel read elsewhere stores nothing of its own: it reads that one.
        copies = _channel_copies(seam, tile.axes) if front is None else {}
        shared = {child.exposes[copies.get(position, (position,))[0]] for position, name in enumerate(child.exposes) if name in shared}
        # ONE workspace per DISTINCT component, not one per position. A carrier seats a component
        # once per reader, so a value two readers share is exposed at SEVERAL positions naming the
        # one accumulator (flash's numerator, read straight and again through its normalizing
        # wrapper). Fused lowering collapses those onto that one SSA value; a workspace keyed by
        # position instead declares the accumulator's storage once per position and emits a
        # redeclaration no compiler accepts. The first position owns the buffer and the rest read it.
        owner = {name: position for position, name in reversed(list(enumerate(child.exposes))) if name in shared}
        slots = tuple(owner.get(name) == position for position, name in enumerate(child.exposes))
        wanted = tuple(name for position, name in enumerate(child.exposes) if slots[position])
        token = seam_token(tile, seam.spelling)
        # One piece per stride: a channel that reads a coordinate only as ``i // d`` where another reads
        # it plainly (GQA's k beside q) is computed and stored once per group of ``d`` cells by its own
        # piece, instead of ``d`` times beside the other channel. Channels over different axes stay
        # one piece: they share the reads a twin folds them over. The ordinal names the component a
        # workspace holds, so a narrowed seam keeps the spelling of the components it did keep.
        if front is not None:
            groups = [((front.name,), front.producer, seam.dtypes, (0,))]
        else:
            kept = tuple(position for position in range(len(child.exposes)) if slots[position])
            by_shape: dict[tuple, list[int]] = {}
            for position in kept:
                alone = _channels(child, (child.exposes[position],)) if len(kept) > 1 else child
                axes = _workspace_axes(seam, alone)
                by_shape.setdefault((axes, frozenset(_workspace_strides(alone, axes).items())), []).append(position)
            if len({axes for axes, _ in by_shape}) > 1:
                by_shape = {None: list(kept)}
            groups = []
            for positions in by_shape.values():
                names = tuple(child.exposes[position] for position in positions)
                produced = child if len(by_shape) == 1 else _channels(child, names)
                groups.append((names, produced, tuple(seam.dtypes[position] for position in positions), tuple(positions)))
        held: dict[int, str] = {}
        indexes: dict[int, tuple] = {}
        for names, produced, dtypes, ordinals in groups:
            axes, strides, index = _workspace_layout(produced, _weight_ordered(_workspace_axes(seam, produced), produced, tile.inputs))
            buffers = tuple(f"{root.id}__place_{token}_{i}" for i in ordinals)
            for name, buffer in zip(names, buffers, strict=True) if front is None else ():
                held.update({position: buffer for position, own in enumerate(child.exposes) if own == name})
                indexes.update({position: index for position, own in enumerate(child.exposes) if own == name})
            pieces.append((replace(seam, dtypes=dtypes), produced, axes, strides, names, buffers))

        # SLABS, not bare Loads: these replace an operand edge, and an operand is a term. The
        # workspace read declares the seam axes it indexes, exactly as any other gmem read does.
        # Positional over what the edge exposed, ``None`` where the reader took nothing. A
        # frontier's workspace is the one raw waypoint, which the block below spells instead.
        # A channel that copies another is read from that channel's buffer at the address it computes.
        for position, (rep, mapping) in copies.items():
            if rep in held:
                held[position] = held[rep]
                indexes[position] = tuple(expression.substitute(mapping) for expression in indexes[rep])
        loads: tuple = tuple(
            Fold.slab(Load(names=(_read_name(name, token),), input=held[position], index=indexes[position])) if position in held else None
            for position, name in enumerate(child.exposes)
        )
        if front is not None:
            # The raw storage read at the frontier's dtype stays INLINE under its decode residue —
            # the storage-decode cone the operand readers recognize (a raw ``b8`` fill), not a
            # projection over a slab. The residue is a lambda over that read, so tagging what it
            # EXPOSES renames its defining statements in lockstep and leaves the read's own
            # internal spelling alone.
            raw = Load(names=(names[0],), input=buffers[0], index=index, dtype=front.dtype)
            operands = tuple(edge for edge in child.operands if set(edge.exposes) & Body(front.residue).ssa_uses)
            params = tuple(name for edge in operands for name in edge.exposes)
            residue = Lambda.closing(params, Body((raw, *front.residue)), child.applied.results)
            loads = (Fold(operands=operands, lift=residue.rename({name: _read_name(name, token) for name in residue.results})),)
        # The names the consumer reads this workspace back under. A frontier seam's workspace holds
        # the raw storage waypoint, so its piece is named after the FRONTIER while the consumer
        # still exposes the cone's decoded results — the rename is over those.
        read_names.update({name: _read_name(name, token) for name in (wanted if front is None else child.lift.results)})
        read_names.update({child.exposes[position]: _read_name(child.exposes[position], token) for position in copies})
        replacements = {id(child): loads}
        for ordinal, (sibling, pairs, channels) in enumerate(seam.siblings):
            # A clustered duplicate reads the SAME workspace, spelled through its own captured
            # axes via the correspondence the clustering proved — and under its own read names,
            # since it reads that workspace at a DIFFERENT address than the representative. It
            # reads the component that is its value: a lone contraction reads one channel of the
            # twin it equals.
            mapping = dict(pairs)
            mapping.update({axis.name: Literal(0, "int") for axis in seam.axes if _unit(axis) and axis.name not in mapping})
            replacements[id(sibling)] = tuple(
                Fold.slab(
                    Load(
                        names=(_read_name(own, token, ordinal),),
                        input=held[channel],
                        index=tuple(expression.substitute(mapping) for expression in indexes[channel]),
                    )
                )
                if channel in held
                else None
                for own, channel in zip(sibling.exposes, channels, strict=True)
            )
            # The representative wins a shared name: a boundary store of a value both occurrences
            # expose reads the term's own, and only the representative sits on the term's path.
            for name, channel in zip(sibling.exposes, channels, strict=True):
                if channel in held:
                    read_names.setdefault(name, _read_name(name, token, ordinal))
        for ordinal, (sibling, addresses) in enumerate(seam.indexed_siblings, start=len(seam.siblings)):
            # Each channel reads its matching component at its own proven row address.
            loads = []
            for own, (channel, correspondence) in zip(sibling.exposes, addresses, strict=True):
                load = _indexed_read(seam, own, channel, correspondence, held, indexes, token, ordinal)
                loads.append(load)
                if load is not None:
                    read_names.setdefault(own, _read_name(own, token, ordinal))
            replacements[id(sibling)] = tuple(loads)
        start = len(seam.siblings) + len(seam.indexed_siblings)
        for ordinal, (host, name, pairs, channel) in enumerate(seam.inline_siblings, start=start):
            # A copy inside another term's lift reads the workspace in place of the statements that computed it.
            load = _indexed_read(seam, name, channel, pairs, held, indexes, token, ordinal)
            if load is not None:
                reads = replacements.get(id(host), _InlineReads((), frozenset(stored_values)))
                replacements[id(host)] = _InlineReads((*reads.reads, (name, load.as_slab().load)), reads.stored)
        pieces[len(pieces) - len(groups) :] = [(*piece, replacements) for piece in pieces[len(pieces) - len(groups) :]]

    # Every replacement applies to the consumer AND to every OTHER seam's produced piece: a
    # composed decision may cut a cone nested inside another seam's value (attention's statistics
    # cone contains the score dots whose operand cones are cut beside it), and that producer must
    # read the workspace like any other consumer. Containment is strict, so order is free.
    everything: dict[int, object] = {}
    for replacements in {id(piece[-1]): piece[-1] for piece in pieces}.values():
        for target, loads in replacements.items():
            everything[target] = _merged_replacement(everything.get(target), loads)
    contraction_pieces = _contraction_reads(tile, root, contractions, seam_of, taken, read_names)
    channel_reads: dict[int, dict[int, Fold]] = {}
    for *_, reads in contraction_pieces:
        for target, positions in reads.items():
            channel_reads.setdefault(target, {}).update(positions)
    members = {id(member): member for group in contractions for member, *_ in group.members}
    for target, positions in channel_reads.items():
        node = members[target]
        everything[target] = tuple(
            positions[position]
            if position in positions
            else ((_channels(node, (name,)) if len(node.exposes) > 1 else node) if name in taken.get(target, node.exposes) else None)
            for position, name in enumerate(node.exposes)
        )
    parent_fold = _replace_fold(tile.op, everything, read_names)
    stored = {buffer: dtype for seam, *_, buffers, _ in pieces for buffer, dtype in zip(buffers, seam.dtypes, strict=False)}
    stored.update((buffer, group.dtype) for group, buffer, _ in contraction_pieces)
    parent_fold = _without_identity_casts(parent_fold, stored)
    # A store reads a value the replaced root binds or defines. A name the cut re-spelled in one region can still be
    # exposed unchanged by another region that computes the same name in place; a store of that region keeps it.
    visible = {*parent_fold.lift.params, *parent_fold.applied.params, *parent_fold.exposes, *parent_fold.step().definitions}
    respelled = {old: new for old, new in read_names.items() if new in visible or old not in visible}
    specs = tuple(
        # The seam renames what a store writes AND what its coordinates and guard name (a scatter's row).
        replace(
            store,
            write=store.write.rewrite(lambda name: respelled.get(name, name)),
            when=None if store.when is None else store.when.substitute({old: Var(new) for old, new in respelled.items()}),
        )
        for store in tile.output_specs
    )
    produced_pieces = []
    for seam, produced, axes, strides, names, buffers, replacements in pieces:
        others = {target: loads for target, loads in everything.items() if target not in replacements}
        # A piece that reads another seam's workspace re-spells what it derives from it too, and
        # its own stores name those values.
        derived: dict[str, str] = {}
        produced = _without_identity_casts(_replace_fold(produced, others, derived) if others else produced, stored)
        produced = _stored_cells(produced, axes, strides)
        index = tuple(Var(axis.name) for axis in axes)
        produced_pieces.append((seam, produced, axes, index, tuple(derived.get(name, name) for name in names), buffers))

    fragment = _input_fragment(match, root)
    spelled = {buffer: seam.spelling for seam, *_, buffers in produced_pieces for buffer in buffers}
    # each workspace's seam
    spelled.update((buffer, seam_of[id(group)].spelling) for group, buffer, _ in contraction_pieces)
    all_buffers = list(spelled)
    # Every buffer a piece reads or writes: the kernel's own, and each workspace at the shape its reader reads it at.
    shapes = io_shapes(tile)
    shapes.update((buffer, tuple(axis.extent for axis in axes)) for _, _, axes, *_, buffers in produced_pieces for buffer in buffers)
    shapes.update((buffer, tuple(to_dim(extent) for _, extent in group.space)) for group, buffer, _ in contraction_pieces)
    batches: dict[tuple, list] = {}
    for piece in contraction_pieces:
        batches.setdefault(id(seam_of[id(piece[0])]), []).append(piece)
    producers = [
        (
            _contraction_producer(
                tile,
                seam_of[id(batch[0][0])],
                batch,
                {tensor: load for tensor, load in everything.items() if not any(tensor in reads for *_, reads in batch)},
                shapes,
            ),
            batch,
        )
        for batch in batches.values()
    ]
    producers = [
        (
            replace(producer, split_consumed=split_consumed, knobs=consume_kernel_row(producer.knobs)),
            batch,
        )
        for producer, batch in producers
    ]
    # A producer reading another seam's workspace must follow the node that writes it. Strict
    # containment makes this dependency graph acyclic, including chains whose members have the
    # same number of direct workspace reads.
    entries = []
    for seam, produced, axes, index, names, buffers in _producer_order(produced_pieces):
        # The workspace keeps the shape the sibling already reads it back at, so the split below
        # moves the GRID and nothing else.
        shape = tuple(axis.extent for axis in axes)
        produced, grid, index, minted = _split_fused_pair(produced, axes, index)
        producer = TileOp(
            op=produced,
            # The workspace axes are the store's SWEEP, and the one rank rule
            # (``promoted_sweep``, applied by ``TileOp.__post_init__``) binds the ones binding
            # replicates nothing over. A free axis per workspace dimension instead bound the sweep a
            # row statistic is invariant in, so the piece re-folded it once per output CELL: a
            # materialized q/k RoPE cone launched one cooperative block per element.
            place=Placement(free=()),
            axes=(
                *(next((axis for axis in grid if axis.name == original.name), original) for original in tile.axes),
                *minted,
            ),
            output_specs=tuple(
                OutputSpec(Write(output=buffer, index=index, values=(name,)), sweep=grid)
                for name, buffer in zip(names, buffers, strict=True)
            ),
            split_consumed=split_consumed,
        )
        producer = replace(reformed(producer, shapes), knobs=consume_kernel_row(producer.knobs))
        workspace_tensors = tuple(Tensor(name=buffer, shape=shape, dtype=dtype) for buffer, dtype in zip(buffers, seam.dtypes, strict=True))
        entries.append((producer, produced, workspace_tensors))

    entries += [
        (producer, producer.op, tuple(Tensor(name=buffer, shape=shapes[buffer], dtype=group.dtype) for group, buffer, _ in batch))
        for producer, batch in producers
    ]
    # One producer may read another's workspace (a contraction inside a cone that is itself cut, a statistic inside
    # a contraction's input), so they join the fragment in dependency order.
    added: set[str] = set()
    while entries:
        ready = [entry for entry in entries if _buffer_reads(entry[1]) & set(all_buffers) <= added]
        assert ready, "cut producers depend on each other in a cycle"
        for producer, produced, tensors in ready:
            reads = _buffer_reads(produced)
            # A producer binds only the parent buffers its re-formed tree (the kernel the cut rebuilds for the
            # piece) reads, as a consumer does: a channel the piece does not store is dropped with its weight, and
            # an unread weight bound as an input would count as a reader with no layout fork and force its folded
            # layout against the layout another program chose.
            kept = _buffer_reads(producer.op)
            fragment.add_node(
                op=producer,
                inputs=[
                    name
                    for name in _piece_inputs(root, produced, tuple(buffer for buffer in all_buffers if buffer in reads))
                    if name in all_buffers or name in kept
                ],
                outputs=tensors,
                node_id=tensors[0].name,
            )
            added.update(tensor.name for tensor in tensors)
        entries = [entry for entry in entries if not any(entry is chosen for chosen in ready)]

    # A bare reduction carries NO output specification — its grid-cell store is materializer glue —
    # so the sibling's ports are read off the graph node, not off the stores.
    consumer_fold, consumer_stores = parent_fold, specs
    consumer_outputs = set(root.buffer_names())
    if owning:
        chosen = {index: seam for index, edge in enumerate(tile.op.operands) for seam in owning if seam.node is edge}
        # The ownership partition, re-derived over the REPLACED root: a workspace cut composed with
        # these swapped a cone for a slab under one of the regions, and the piece has to carry that
        # swap. With no such seam the replacement is the identity and this is the same call the
        # offer made, so the two agree by construction; a composed one replaces operand edges and
        # leaves the root body alone, which is what the partition reads. Either way it is positional
        # over the operands, so the regions line up with the seams that chose them.
        regions = output_regions(parent_fold, specs)
        order = [store.write.output for store in specs]
        for index, seam in chosen.items():
            _, tail, stores = regions[index]
            stores = _in_source_order(stores, order)
            piece = _region_piece(tile, _over(regions, {index}, stores), tail, stores, split_consumed, seam.spelling, shapes)
            reads = _buffer_reads(piece.op)
            add_output_piece(
                fragment,
                output_root(root, {store.write.output for store in stores}),
                piece,
                _piece_inputs(root, piece.op, tuple(buffer for buffer in all_buffers if buffer in reads)),
                suffix=_PLACED,
            )
        kept = {index for index, (_, _, stores) in enumerate(regions) if index not in chosen and stores}
        consumer_stores = _in_source_order(tuple(store for index in kept for store in regions[index][2]), order)
        # A composed decision may hand every output away; then there is no sibling piece to emit.
        if not consumer_stores:
            _fuse_sibling_producers(fragment, spelled, tile)
            _join_pieces(fragment, joins, spelled, tile)
            return _marked(fragment)
        consumer_outputs = {store.write.output for store in consumer_stores}
        consumer_fold = _region_term(
            _over(regions, kept, consumer_stores),
            Body(tuple(stmt for index in sorted(kept) for stmt in regions[index][1])),
            consumer_stores,
        )

    consumer = TileOp(
        op=consumer_fold,
        place=tile.place,
        axes=tile.axes,
        # ``specs`` already reads each stored value under the name the cut left it;
        # ``add_output_piece`` re-spells the BUFFER each write targets.
        output_specs=consumer_stores,
        split_consumed=split_consumed,
    )
    consumer = replace(reformed(consumer, shapes), knobs=consume_kernel_row(consumer.knobs))
    # Inputs off the re-formed tree (the kernel the cut rebuilds for the piece): re-forming can drop a read — a weight's
    # or a workspace's — and a buffer bound but not read counts as a reader with no layout fork, which forces its
    # folded layout against the layout another program chose.
    reads = _buffer_reads(consumer.op)
    add_output_piece(
        fragment,
        output_root(root, consumer_outputs),
        consumer,
        _piece_inputs(root, consumer.op, tuple(buffer for buffer in all_buffers if buffer in reads), consumer.output_specs),
        suffix=_PLACED,
    )
    _fuse_sibling_producers(fragment, spelled, tile)
    _join_pieces(fragment, joins, spelled, tile)
    return _marked(fragment)


def hands_the_kernel_back(match: Match, root: Node, seam: CutSite) -> bool:
    """Whether cutting ``seam`` alone leaves one piece the kernel itself. That is so where the cone computes every
    value the kernel stores and its workspace is typed and laid out as the kernel's own outputs: what is left only
    copies the workspace out. A piece an output-owning cut made stands this way, its root handing one cone's
    results to the stores. Such a cut is no decision: its price is the kernel's own plus a copy, and a stored
    decision whose piece is its parent prices itself without end. A cone whose workspace differs from the outputs
    (an FP32 accumulator stored ahead of a BF16 output) makes another kernel, and that cut is one."""
    tile: TileOp = root.op
    coordinates = {axis.name for axis in tile.axes}
    if seam.owned is not None or not _stored_values(tile) - coordinates <= set(seam.node.exposes):
        return False
    whole = tile.with_io(match.graph, root).identity_key(structural=False, with_io=True)
    fragment = realize(match, root, (seam,))
    pieces = [node.op.with_io(fragment, node) for node in fragment.nodes.values() if isinstance(node.op, TileOp)]
    return any(piece.identity_key(structural=False, with_io=True) == whole for piece in pieces)


def _marked(fragment: Graph) -> Graph:
    """``fragment`` with every kernel it holds marked a piece of a cut (:data:`PIECE`)."""
    for node in fragment.nodes.values():
        if isinstance(node.op, TileOp):
            node.hints.set(PIECE, True)
    return fragment


def _reindexed(body: Body, mapping: dict) -> Body:
    """``body`` with ``mapping`` substituted into every load index, except under a loop that binds the name again."""

    def visit(stmt, scope):
        if isinstance(stmt, Load):
            return stmt.replace(index=tuple(expression.substitute(scope) for expression in stmt.index))
        inner = {name: expression for name, expression in scope.items() if name != stmt.axis.name} if isinstance(stmt, Loop) else scope
        nested = stmt.nested()
        return stmt.with_bodies(tuple(Body(tuple(visit(child, inner) for child in body)) for body in nested)) if nested else stmt

    return Body(tuple(visit(stmt, mapping) for stmt in body))


def _contraction_reads(tile: TileOp, root: Node, groups, seam_of: dict, taken: dict, read_names: dict) -> list[tuple]:
    """Per contraction, ``(group, buffer, {node id: {position: workspace read}})``: every channel of the contraction
    reads the workspace at its own address, offset by the space's lower bound. The contractions of one seam
    (``seam_of``) share its seam token (:func:`seam_token`) and are numbered in their node's channel order: a nest's
    stores are ordered by buffer, so the producer keeps the channel order of the seam node it comes from."""
    batches: dict[int, list] = {}
    for group in sorted(groups, key=lambda group: group.members[0][1]):
        batches.setdefault(id(seam_of[id(group)]), []).append(group)
    out = []
    for group, number in ((group, number) for batch in batches.values() for number, group in enumerate(batch)):
        token = seam_token(tile, seam_of[id(group)].spelling)
        buffer = f"{root.id}__place_{token}_{number}"
        reads: dict[int, dict[int, Fold]] = {}
        for ordinal, (member, position, expressions, _) in enumerate(group.members):
            own = member.exposes[position]
            if own not in taken.get(id(member), member.exposes):
                continue
            index = tuple(
                expression if lo == 0 else BinaryExpression("+", expression, Literal(-lo, "int"))
                for expression, (lo, _) in zip(expressions, group.space, strict=True)
            )
            name = _read_name(own, token, ordinal)
            reads.setdefault(id(member), {})[position] = Fold.slab(Load(names=(name,), input=buffer, index=index))
            read_names.setdefault(own, name)
        out.append((group, buffer, reads))
    return out


def _contraction_producer(tile: TileOp, seam: CutSite, batch: list, others: dict, shapes: dict) -> TileOp:
    """The contractions of one seam (``batch``, ``(group, buffer, reads)`` each) swept over their spaces, each written
    to its buffer, one nest per space: built from each contraction with its free operand indices replaced by
    placeholders, so no channel's layout is copied."""
    by_space: dict[tuple, list] = {}
    for group, buffer, _ in batch:
        by_space.setdefault(group.space, []).append(_contraction_body(tile, group, buffer, others, shapes))
    nests = []
    for space, parts in by_space.items():
        nest = (*(stmt for body, _ in parts for stmt in body), *(write for _, write in parts))
        for slot in reversed(range(len(space))):
            nest = (Loop(axis=Axis(f"{_PLACEHOLDER}{slot}", space[slot][1]), body=Body(nest)),)
        nests.extend(nest)
    nest = tuple(nests)
    # The nest is stored as the piece's ``source``, as a re-formed piece's is: it is the body a kernel row stores.
    return replace(lift_nest(Body(nest), shapes), source=LoopOp(body=Body(nest)))


def _digits(expression: Expression, placeholder: Var, by_name: dict) -> dict[str, Expression]:
    """Each coordinate of an address ``expression`` read back from the ``placeholder`` that stands for it, or nothing when
    the address is not one-to-one. The address is affine with a literal offset, and each coefficient divides the next
    larger one with a quotient no smaller than its coordinate's extent: a mixed radix over the coordinates' extents
    (``var``, ``var + c``, ``4*a + b + 8`` over ``b < 4``), or one with gaps (``512*h + d`` over ``d < 256``, the first
    half of each head). A coordinate is its digit, ``(placeholder - offset) / coefficient``, taken modulo the quotient
    of the next coefficient by its own below the top one."""
    form = affine_form(expression, frozenset(by_name))
    if form is None or not form[1] or not isinstance(offset := form[0].simplify(SimplifyCtx.empty()), Literal):
        return {}
    coefficients = form[1]
    *lower, top = sorted(coefficients, key=coefficients.get)
    radix = {}
    for name, above in zip(lower, (*lower, top)[1:], strict=True):
        quotient, rest = divmod(coefficients[above], coefficients[name])
        if coefficients[name] <= 0 or rest or not by_name[name].extent.is_static or quotient < by_name[name].extent.as_static():
            return {}
        radix[name] = quotient
    flat = placeholder if offset.value == 0 else BinaryExpression("+", placeholder, Literal(-offset.value, "int"))

    def digit(name):
        return flat if coefficients[name] == 1 else BinaryExpression("/", flat, Literal(coefficients[name], "int"))

    return {**{name: BinaryExpression("%", digit(name), Literal(radix[name], "int")) for name in lower}, top: digit(top)}


def _preimage(expression: Expression, placeholder: Var, span: tuple, by_name: dict, *, shared: bool = False) -> dict[str, Expression]:
    """The one coordinate of an address ``expression`` read back from the ``placeholder`` that stands for it as a point
    that reads each address of ``span``, or nothing: ``x`` for a token read clamped, ``(x < 4) ? x : 0``. The point
    sits at one offset from the address throughout: the first coordinate value that reads it, or with ``shared`` the
    smallest offset at which a coordinate value reads every address, as a clamp reads its first address at several
    points (``(x + 2 < 4) ? 0 : x - 2`` reads 0 at x = 0, 1, 2 and 1 at x = 3: no first point fits, offset 2 does)."""
    names = tuple(expression.free_vars())
    lo, extent = span
    if len(names) != 1 or not isinstance(extent, int) or not by_name[names[0]].extent.is_static:
        return {}
    (name,) = names
    size = by_name[name].extent.as_static()
    values = np.broadcast_to(np.asarray(expression.eval({name: np.arange(size)}), dtype=np.int64), (size,))
    points: dict[int, list[int]] = {}
    for point, value in enumerate(values.tolist()):
        points.setdefault(value, []).append(point)
    reads = [points.get(address, [])[: None if shared else 1] for address in range(lo, lo + extent)]
    offsets = set.intersection(*({point - address for point in at} for address, at in zip(range(lo, lo + extent), reads, strict=True)))
    if not offsets:
        return {}
    offset = min(offsets)
    return {name: placeholder if offset == 0 else BinaryExpression("+", placeholder, Literal(offset, "int"))}


def _contraction_body(tile: TileOp, group: ContractionGroup, buffer: str, others: dict, shapes: dict) -> tuple[Body, Write]:
    """One contraction's body over its placeholders, and the write of its value to ``buffer``."""
    # A nested cut is read at the member's own coordinates, so a member whose channel holds one must cover the whole
    # space; there each coordinate reads back as its digit of the placeholder (:func:`_digits`).
    by_name = {axis.name: axis for axis in tile.axes}
    by_input = set(shapes) - {buffer}
    by_input = {name for name in by_input if "__place_" not in name}
    candidates = sorted(group.members, key=lambda entry: tuple(entry[3]) != tuple(group.space))
    body = None
    # A shared preimage offset is tried only once no channel builds from first points, so a space that builds from
    # them keeps the body it has always had.
    for (member, position, expressions, ranges), shared in ((entry, shared) for shared in (False, True) for entry in candidates):
        name = member.exposes[position]
        channel = _channels(member, (name,)) if len(member.exposes) > 1 else member
        replaced = _replace_fold(channel, others, {}) if others else channel
        captured = frozenset(axis for axis in replaced.free_axes if axis in by_name)
        table = dict(zip(expressions, (Var(f"{_PLACEHOLDER}{slot}") for slot in range(len(expressions))), strict=True))
        inverse = {}
        preimages = {}
        for (expression, placeholder), span in zip(table.items(), ranges, strict=True):
            inverse.update(_digits(expression, placeholder, by_name))
            preimages.update(_preimage(expression, placeholder, span, by_name, shared=shared))
        lowered = Body(tuple(replaced.lower(bound=captured, axes=tile.axes))).pruned((name,))
        # A captured unit axis reads at 0 wherever a nested cut left it in an index.
        inverse.update({axis: Literal(0, "int") for axis in captured if axis not in inverse and _unit(by_name[axis])})
        body = None
        for attempt_body in (lowered, _reindexed(lowered, inverse)):
            attempt = dict(table)
            found = _abstracted(attempt_body, captured, attempt, by_name)
            # A coordinate the channel reads bare beside its addresses (a nested cut's statistic read at the token,
            # where the contraction reads the token clamped) reads at a point that has the placeholders' addresses:
            # the channel depends on its coordinates only through its addresses, so any such point gives its value.
            extra = {
                placeholder.name: expression.substitute(preimages) for expression, placeholder in attempt.items() if expression not in table
            }
            if found is None or any(expression.free_vars() & captured for expression in extra.values()):
                continue
            found = _reindexed(found, extra) if extra else found
            # A nested cut's workspace holds only this channel's own addresses: a placeholder that indexes one must
            # range over no more than the channel does.
            nested = {
                var
                for stmt in found.iter()
                if isinstance(stmt, Load) and stmt.input not in by_input
                for expression in stmt.index
                for var in expression.free_vars()
            }
            if any(f"{_PLACEHOLDER}{slot}" in nested and ranges[slot] != group.space[slot] for slot in range(len(expressions))):
                continue
            body = found
            break
        if body is not None:
            break
        body = None
    if body is None:
        raise ValueError(f"contraction {group.members[0][0].exposes[group.members[0][1]]}: no channel builds the space {group.space}")
    shift = {
        f"{_PLACEHOLDER}{slot}": BinaryExpression("+", Var(f"{_PLACEHOLDER}{slot}"), Literal(lo, "int"))
        for slot, (lo, _) in enumerate(group.space)
        if lo
    }
    if shift:
        body = _reindexed(body, shift)
    return body, Write(output=buffer, index=tuple(Var(f"{_PLACEHOLDER}{slot}") for slot in range(len(expressions))), values=(name,))


__all__ = [
    "CutSite",
    "Frontier",
    "cuttable_seams",
    "full_projection_seams",
    "hands_the_kernel_back",
    "join_pairs",
    "joined_halves",
    "joined_spelling",
    "output_map",
    "realize",
    "seam_token",
    "storage_frontier",
]
