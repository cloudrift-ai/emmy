"""The prior featurizers — every knob-dict → feature-vector encoding, in one file.

:func:`knob_features` is the single featurizer over a whole knob dict (the ``D_*`` engineered
geometry / occupancy family, the ``MMA_*`` atom expansion, the ``S_*`` / ``H_*`` pass-throughs);
:func:`tile_signature` is the schema-agnostic structural identity used to join golden file rows
against enumerated candidates; :data:`ROUTING_FEATURES` and :func:`is_dynamic_row` are the routing stamp's
spelling and its one reader. Lives in the same package as :mod:`.space` so the whole search space
(dimensions × values × encoding) is analyzable in one place; the ``Knob`` descriptor / registry /
env plumbing stays in :mod:`~emmy.compiler.pipeline.knob`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from sys import float_info
from types import MappingProxyType
from typing import TYPE_CHECKING

from emmy.compiler.ir.stmt import Accum, Assign, Body, Cond, Loop
from emmy.compiler.pipeline.knob import _SITE_FAMILIES, KnobType, axis_of, family_of, family_value, get
from emmy.compiler.wire import kernel_tile

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import Op

#: The feature families a knob row never holds: ``S_*`` describes the kernel's body (:func:`stamps`), ``H_*`` the
#: card and regime (``Context.features``). Both are computed where a row is featurized.
STRUCT_PREFIX = "S_"
CTX_PREFIX = "H_"

# Version of the knob vocabulary + feature encoding this module reads. Rows recorded under a
# different version featurize to garbage (the 2026-07 tile-IR rebuild replaced ``BM/BN/FM/FN/…``
# with the ``TILE``/``STAGE``/``REDUCE`` codecs; a pre-rebuild reservoir scored by this featurizer
# collapses to constant predictions — worse than random). Every persisted training artifact (the
# prior checkpoint's reservoir, the autotune DB's ``node`` rows) is stamped with this version, and
# readers drop rows from another version. Version 1 is the retired pre-rebuild vocabulary (old
# artifacts carry no stamp and default to it). Version 2 is the retired blind encoding of the
# codec vocabulary: the warp ``Tile.bk`` never reached the features, ``_free_slots`` sorted
# the warp grid wide-is-n (transposed siblings collapsed; ``tile_m``/``tile_n`` mislabelled),
# warp rows dropped the split-K finalize letter, and the ``STAGE`` group-granularity / ``REDUCE``
# ``coop-t`` letters were unfeaturized — same raw knobs, different emitted VALUES, so artifacts fit
# on v2 are semantically stale.
# Bump on any incompatible knob-spelling or feature-encoding change.
#
# Version 4 is the exact-site classic schedule vocabulary. It retires the tree-path keys and the
# old ``STAGE`` tokens, so mutable v3 rows must age out rather than silently featurize under a new
# meaning.
#
# Version 5 computes the ``S_*`` stamps from the kernel's own derived body (:func:`stamps`) where version 4
# read the ones stamped off the loop body the kernel was formed from, and computes warp eligibility for
# every schedule row of a tile kernel.
#
# Version 6 adds ``D_wave_fill``, how full the last wave of CTAs is.
#
# Version 7 adds ``S_n_load_reduce_inner``, how many loads stream along a reduction axis in memory order.
#
# Version 8 preserves bound coordinate maps in reduction value numbers and canonicalizes free-axis role expressions
# independently of the current nest. The same stored Loop IR can now retain distinct accumulators and derive another
# loop structure, so its structural stamps change while the feature names stay the same; earlier datasets and weights
# must be rebuilt.
# Version 9 reads declared Let dtypes on operand edges. Existing stored kernels with typed literal bindings can
# thereby gain a tensor-core schedule and change S_warp_eligible without changing their exact kernel identity.
# Version 10 admits either physical matvec orientation. A missing right axis can now gain a unit matrix
# coordinate, changing schedule eligibility without changing the stored computation or exact identity.
# Version 11 is the Affine normal form: every sum, difference, negation and product with a literal in a stored body
# is one ``Affine`` statement, counted here as its binary spelling. Earlier datasets and weights must be rebuilt.
# Version 12 lets a 1-byte scalar A pair with a 16-bit B through the converting shared-memory fill. Stored kernels
# that read such an A (an FP8 weight against an f16 activation) can thereby gain a tensor-core schedule and change
# S_warp_eligible without changing their exact kernel identity.
# Version 13 is the one-scalar-definition normal form: an ``Assign`` holds one operation (a sum in affine form one node),
# an ``Accum`` sums a name or a literal, and the pointwise work is the operation nodes of every ``Assign`` and ``Accum``
# value. Earlier datasets and weights must be rebuilt.
# Version 14 drops ``H_opt``: ptxas assembles every kernel, so there is no compiler opt level to feature. Earlier
# datasets and weights must be rebuilt.
# Version 15 adds ``S_ext_varying_trips``, a kernel's work with each statement run only as often as its value changes.
# Version 16 reads a kernel that holds a recurrence with the recurrence stored in place. Its identity keeps the step
# in a subroutine, so every stamp read the step as one call: no load, no reduction, one statement of work per cell.
# Earlier datasets and weights must be rebuilt.
# Version 17 lets the f16 cell take a product of two FP8 operands on a card that multiplies no bytes, and the Volta fill
# convert a stored FP8 operand. Stored V100 kernels can thereby gain a tensor-core schedule and change S_warp_eligible
# without changing their exact kernel identity. Earlier datasets and weights must be rebuilt.
# Version 18 counts a symbolic loop at the size the kernel is compiled for, in every ``S_ext_*`` feature. Before, one
# kernel at 512 tokens and at 131,072 had one feature row. And it counts a loop over a range at the steps it takes: a
# split's partial, whose blocks each walk their share of the sum, had the work of a whole sum per block. Earlier
# datasets and weights must be rebuilt.
# Version 19 reads the blocks, the threads and the split of a schedule row off the kernel's launch. Before, every node of
# the kernel that carries a schedule counted its own and the counts were added up, no side was rounded up to whole
# blocks, and a block of scalar cells counted as one cell. The threads that share a loop the block runs had no column.
# Five columns that were 0 on every row are gone. And it counts in ``S_ext_trips`` what the cells of the grid run: a value
# that the cells of a row share in the body, such as the row's norm, counted once a row, where each cell computes it.
# Earlier datasets and weights must be rebuilt.
FEATURIZER_VERSION = 19

# The features that name a candidate's regime rather than describe it — the ``S_ext_n_symbolic_axis`` stamp a
# masked-tile (symbolic-axis) kernel carries. The stamp VOCABULARY belongs here with the rest of the feature
# spelling, so a dataset can read it without importing a model; the model splits on it like any column.
ROUTING_FEATURES = ("S_ext_n_symbolic_axis",)


def is_dynamic_row(feats: dict) -> bool:
    """Whether a featurized row carries the symbolic-axis (masked-tile) routing stamp — the ONE reading of it.

    What the stamp SELECTS is the reader's business: the model splits on the column, and ``ShapeKey.is_dyn``
    records it as part of a shape's identity. Both ask this one question, because a second spelling of "is the stamp set" would be
    a second chance to disagree about which regime a pool belongs to."""
    return any(feats.get(name, 0.0) > 0 for name in ROUTING_FEATURES)


#: Bits per element a packed-pair (NVFP4) weight occupies where it is staged in its stored form —
#: two 4-bit e2m1 codes per byte. Named here because it is what ``MMA_b_store_bits`` reports, not a
#: property of any codec on the row.
PACKED_PAIR_STORE_BITS = 4


def _row_values(knobs: dict) -> tuple:
    """This row's pooled ``(WORK, TILE, STAGE, REDUCE)`` values. Exact classic sites take
    precedence; a bare value is the schema-agnostic analytical form used by feature evaluation.
    A per-node featurizer loops exact keys itself. Each value resolves against the one ``WORK``
    inventory, exactly as the scheduler materializes a row: per key, never as a fixed-arity tuple.

    A featurizer only ever sees a realized complete row. A family with no site in that problem is
    absent; an applicable direct choice is present with the empty spelling."""

    def val(family: str) -> str:
        v = family_value(knobs, family)
        if v is None:
            v = knobs.get(family)
        return "" if v is None else str(v)

    return str(knobs.get("WORK") or ""), val("TILE"), val("STAGE"), val("REDUCE")


def _tile_plan(knobs: dict):
    """The row's resolved :class:`Tile`, or ``None`` for the per-cell / untiled forms and for a
    row that does not resolve — a geometry featurizer degrades to "no tile geometry" rather than
    failing a whole fit on one unreadable row. ``f1`` names a parallel unit-register thread tile;
    empty ``TILE`` names only the per-cell tier."""
    work, tile, _stage, reduce = _row_values(knobs)
    return _resolved_tile(work, tile, reduce)


@lru_cache(maxsize=4096)
def _resolved_tile(work: str, tile: str, reduce: str):
    """:func:`_tile_plan`'s parse, memoized on the SPELLING TUPLE — the value vocabulary is tiny
    (dozens of distinct spellings) beside the row count (~100k per pool), and one row's
    featurization reaches this parse through several independent features, so the memo removes
    the dominant per-row cost of a scoring or fit pass. Safe to share the returned plan: every
    schedule value type is frozen and placement binds by COPY (``Tile.at`` is a replace)."""
    from emmy.compiler.ir.schedule import Reduce, Work, resolve_site_tile  # noqa: PLC0415

    try:
        inv = Work.parse(work)
        plan = resolve_site_tile(tile, inv, Reduce.parse(reduce, inv).coop)
    except ValueError:
        return None
    return plan if plan.is_tiled else None


def mma_atom(knobs: dict) -> str | None:
    """The concrete tensor-core atom-kind name carried by ``knobs``, or ``None`` for the scalar
    tier (no warp fragment).

    The atom is named by the ``TILE`` value's warp form — the bare leading atom token, resolved
    against the row's ``WORK`` inventory. A scalar ``TILE`` (``f..`` or empty) names no atom →
    ``None``."""
    plan = _tile_plan(knobs)
    return plan.atom.name if plan is not None and plan.is_warp else None


def is_warp(knobs: dict) -> bool:
    """True if ``knobs`` is a warp-tier (tensor-core MMA) variant — i.e. it
    names a concrete atom kind. The single tier discriminator shared by the tile
    passes, the scorer, and the featurizer."""
    return mma_atom(knobs) is not None


def _stage_features(knobs: dict) -> dict[str, float]:
    """Engineered ``D_*`` features for the operand-staging decision (the ``STAGE`` codec
    ``d<depth>/smem|smem-async|smem-tma[/p<reg_depth>]``). The prior prices the smem pipeline: a
    deeper / async transport trades smem footprint + a fill prologue for K-loop overlap. Absent / empty
    ``STAGE`` (the gmem-direct baseline) contributes nothing (``{}``); a present codec emits
    the pipeline depth and a small transport one-hot so the model separates the synchronous
    smem copy from cp.async from TMA. Read schema-agnostically off the raw codec, exactly as
    ``_reduce_decomp`` reads ``REDUCE`` — so a ``d2/smem-async`` stage featurizes identically on a
    scalar (``TILE``) and a warp (``WARP``) contraction (the cross-kind feature transfer)."""
    _work, _tile, spec, _reduce = _row_values(knobs)
    if not spec:
        return {}
    st = _parsed_stage(str(spec))
    if st is None:
        return {}
    return {
        "D_stage_depth": float(st.depth),
        "D_stage_async": 1.0 if st.is_async else 0.0,
        "D_stage_tma": 1.0 if st.transport == "smem-tma" else 0.0,
        "D_stage_reg_depth": float(st.reg_depth),  # smem→register double-buffer (p<n>)
    }


@lru_cache(maxsize=1024)
def _parsed_stage(spec: str):
    """``Stage.parse`` memoized on the spelling (``None`` on an unparseable one) — same rationale
    as :func:`_resolved_tile`."""
    from emmy.compiler.ir.schedule import Stage  # noqa: PLC0415

    try:
        return Stage.parse(spec)
    except ValueError:
        return None


@lru_cache(maxsize=4096)
def _parsed_work(work: str):
    """``Work.parse``, memoized on the spelling."""
    from emmy.compiler.ir.schedule import Work  # noqa: PLC0415

    return Work.parse(work)


@lru_cache(maxsize=1024)
def _parsed_reduce(reduce: str, work: str):
    """``Reduce.parse`` against the row's inventory, memoized on the spelling pair —
    ``ValueError`` maps to ``None`` (the caller owns the coop-without-inventory degrade)."""
    from emmy.compiler.ir.schedule import Reduce, Work  # noqa: PLC0415

    try:
        return Reduce.parse(reduce, Work.parse(work))
    except ValueError:
        return None


class NodeSlice(Mapping):
    """One schedule-bearing node's geometry inputs — THE input type of
    :func:`_schedule_node_features` and, as the same object, its memo key. The block is a pure
    function of this mapping, so "what the featurizer may read" and "what the memo keys on" are
    one thing by construction and cannot drift: a featurizer that needs a new field must widen
    :func:`node_slices`, which widens the key automatically. Hashable on its item set; an
    unhashable value surfaces at the memo lookup (compute uncached), never as a wrong share."""

    __slots__ = ("_items", "_hash")

    def __init__(self, items: dict):
        self._items = items
        self._hash: int | None = None

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __hash__(self):
        if self._hash is None:
            self._hash = hash(frozenset(self._items.items()))
        return self._hash

    def __eq__(self, other):
        if isinstance(other, NodeSlice):
            return self._items == other._items
        return NotImplemented


def node_slices(knobs: dict) -> tuple[NodeSlice, ...]:
    """Project a row into one geometry slice per classic consumer node.

    ``TILE@<route>``, ``REDUCE@<route>`` and ``STAGE@<route>`` name their node by its route, so
    one route groups the complete node choice — tile and transport together. Generic
    non-classic ``@`` scopes retain their literal grouping for the schema-agnostic feature
    tools. A bare group represents an analytical branch prefix; complete
    runtime schedule rows remain exact-site only.
    """
    groups: list[str] = []
    keys_by_group: dict[str, list[str]] = {}
    has_bare = False
    for key in knobs:
        if family_of(key) not in _SITE_FAMILIES:
            continue
        scope = axis_of(key)
        if scope is None:
            has_bare = True
            continue
        group = scope
        if group not in keys_by_group:
            groups.append(group)
            keys_by_group[group] = []
        keys_by_group[group].append(key)
    if not groups and not has_bare:
        return ()
    context = {k: v for k, v in knobs.items() if k.startswith((STRUCT_PREFIX, CTX_PREFIX)) and "@" not in k}

    def bare_slice(work_by_presence: bool) -> NodeSlice:
        sub = dict(context)
        for fam in _SITE_FAMILIES:
            if fam in knobs:
                sub[fam] = knobs[fam]
        # The bare group carries WORK because TILE and REDUCE both decode their worker widths
        # against it; empty TILE itself is always the per-cell choice.
        if knobs.get("WORK") or (work_by_presence and "WORK" in knobs):
            sub["WORK"] = knobs["WORK"]
        return NodeSlice(sub)

    if not groups:  # one bare branch prefix: the whole row's geometry projection
        return (bare_slice(work_by_presence=True),)
    out: list[NodeSlice] = []
    for group in groups:
        sub = dict(context)
        sub.update((key, knobs[key]) for key in keys_by_group[group])
        values = [(family_of(key), value) for key, value in sub.items()]
        needs_work = any(family == "TILE" and value for family, value in values) or any(
            family == "REDUCE" and "coop" in str(value) for family, value in values
        )
        if knobs.get("WORK") and (needs_work or len(groups) == 1):
            sub["WORK"] = knobs["WORK"]
        out.append(NodeSlice(sub))
    if has_bare:
        out.append(bare_slice(work_by_presence=False))
    return tuple(out)


def _schedule_node_features(node_knobs: dict) -> dict[str, float]:
    """The per-node schedule-geometry ``D_*`` / ``MMA_*`` feature block for ONE node's ``knobs`` slice
    (its ``TILE`` / ``REDUCE`` / ``STAGE`` codecs + the node's structural context). Reads every codec
    via :func:`family_value`, so a bare and a suffixed key featurize identically. ``MMA_tier`` is left
    unset for a scalar node (the caller defaults it to ``0.0`` once, after pooling)."""
    feats: dict[str, float] = {}
    # Atom (tensor-core cell) features. The warp fragment names its atom on the ``TILE`` value
    # (the site form's bare atom, resolved via the row WORK); expand its
    # physical cell / dtype properties into the ``MMA_*`` family the priors
    # rank on. A scalar ``TILE`` names no atom → no ``MMA_tier`` here (the caller's default fills it).
    plan = _tile_plan(node_knobs)
    if plan is not None and plan.is_warp:
        feats.update(_atom_features(plan.atom))
    tile_feats = _tile_features(node_knobs)
    feats.update(tile_feats)
    # Warp-tier occupancy: the scalar ``_tile_features`` above models the thread tile (``BN·BM``) and
    # skips warp rows, so compute the SAME ``D_*`` family from the warp tile geometry instead — using
    # the atom cell dims read off the parsed warp ``TILE`` codec. Shared ``D_*`` names across tiers let
    # the prior learn occupancy / CTA-count uniformly.
    if is_warp(node_knobs):
        feats.update(_warp_tile_features(node_knobs))
    elif not tile_feats:
        # TILE-less row (a pure reduce kernel, or a contraction's REDUCE fork before the tile is
        # decided): the REDUCE codec must still featurize, or the row is indistinguishable from its
        # siblings — see ``_reduce_features``.
        feats.update(_reduce_features(node_knobs))
    feats.update(_stage_features(node_knobs))  # operand-staging pipeline (STAGE codec); {} when gmem-direct
    # The B multiplicand's STORED width, on the rows where it differs from the width the mma
    # fragment consumes (``MMA_a_bits``). A packed-pair (NVFP4) weight staged as raw bytes puts 4
    # bits per element through the copy and the slab — a quarter of the traffic at the SAME atom,
    # tile and transport spelling — so without this the priors price it exactly like a 16-bit
    # weight stream. It is deliberately a PRODUCT of two facts, because neither alone identifies
    # the row: the packed dtype (``S_dtype_f4e2m1x2``) is a whole-kernel fact that the compute-fill
    # sibling rows share, and ``D_stage_async`` is a transport flag every 16-bit matmul sets too.
    # Only their conjunction is the packed byte slab, and the packed arm of ``resolve_warp_stage``
    # is its only producer. Emitted ONLY there, so every other row is untouched. Additive: a fit made before this key has no
    # weight for it and scores it 0.0, so no ``FEATURIZER_VERSION`` bump is owed, and both fitted
    # views name their ``MMA_*`` keys explicitly, so neither picks it up until asked to.
    if feats.get("D_stage_async") and float(node_knobs.get("S_dtype_f4e2m1x2", 0.0) or 0.0) > 0 and "MMA_a_bits" in feats:
        feats["MMA_b_store_bits"] = float(PACKED_PAIR_STORE_BITS)
    return feats


#: slice → its memoized geometry feature block, read-only (``MappingProxyType``): the blocks are
#: SHARED across hits and sum-pooled by callers, so mutation must raise rather than corrupt a
#: sibling row. Bounded by wholesale clear — the key space is small (distinct slices per pool),
#: so the bound is a leak guard, not an eviction policy.
_GEOMETRY_MEMO: dict[NodeSlice, Mapping] = {}


def _node_geometry(sl: NodeSlice) -> Mapping:
    """The memoized front door onto :func:`_schedule_node_features`. The slice object is the memo
    key (see :class:`NodeSlice` — input and key are one thing, so the memo cannot drift from what
    the block reads). The parses under the block are already memoized per spelling
    (:func:`_resolved_tile`); this memoizes the whole derived feature dict, which is what
    dominates per-row featurization on a large candidate pool."""
    try:
        block = _GEOMETRY_MEMO.get(sl)
    except TypeError:  # an unhashable knob value — compute uncached
        return _schedule_node_features(sl)
    if block is None:
        if len(_GEOMETRY_MEMO) >= 65536:
            _GEOMETRY_MEMO.clear()
        block = _GEOMETRY_MEMO[sl] = MappingProxyType(_schedule_node_features(sl))
    return block


def knob_features(knobs: dict) -> dict[str, float]:
    """Convert a knob dict into a flat numeric feature vector for the planner priors — the single
    featurizer over the whole dict.

    - ``STRUCT_PREFIX`` (``S_``) structural-feature knobs and ``CTX_PREFIX``
      (``H_``) host/hardware-regime knobs pass through as floats: they already
      are the kernel's structural / regime feature set.
    - Registered tuning ``Knob``s are encoded by type: ``INT`` → float, ``BOOL``
      → 0/1, ``BINMASK`` (binary string) → ``{<name>_popcount, _width, _frac}``.
    - A ``Knob`` with a custom ``features`` callable dispatches through it — no
      per-knob special-casing here.
    - Unregistered, non-structural knobs are best-effort float-coerced (skipped
      when non-numeric); other ``STR`` knobs have no generic encoding.

    The schedule-geometry block (``D_*`` / ``MMA_*``) is featurized **per node** and **sum-pooled**.
    A multi-node kernel groups each exact integer node id and its incident edge choices through :func:`node_slices`,
    featurizes every group with :func:`_schedule_node_features`, and sums the
    blocks into the fixed-width vector. A single-node kernel has one group, so the sum is that one
    node's block. Per-node attribution remains outside this whole-kernel feature contract."""
    feats: dict[str, float] = {}
    for name, val in knobs.items():
        if name.startswith(STRUCT_PREFIX) or name.startswith(CTX_PREFIX):
            feats[name] = float(val)
            continue
        knob = get(name)
        if knob is not None and knob.unfeatured:
            continue  # unfeatured knob (cosmetic re-spell / umbrella gate): never a ranking feature
        if knob is not None and knob.features is not None:
            feats.update(knob.features(val))
            continue
        if knob is None:
            num = _coerce_float(val)
            if num is not None:
                feats[name] = num
            continue
        if knob.type is KnobType.INT:
            feats[name] = float(val)
        elif knob.type is KnobType.BOOL:
            feats[name] = 1.0 if _as_bool(val) else 0.0
        elif knob.type is KnobType.BINMASK:
            s = str(val)
            pop = float(s.count("1"))
            feats[f"{name}_popcount"] = pop
            feats[f"{name}_width"] = float(len(s))
            feats[f"{name}_frac"] = pop / len(s) if s else 0.0
        # STR knobs with no custom featurizer: no generic numeric encoding.
    # Per-node schedule geometry: featurize each schedule-bearing node's slice and sum-pool the blocks.
    for sl in node_slices(knobs):
        for name, val in _node_geometry(sl).items():
            feats[name] = feats.get(name, 0.0) + val
    feats.setdefault("MMA_tier", 0.0)  # scalar tier / no schedule node = no warp atom
    work = _serial_cell_trips(knobs)
    if work:
        # The one feature monotone in per-thread serial work — a fit signal for the priors.
        feats["D_serial_cell_work"] = math.log2(1.0 + work)
    return feats


def _state_key(kernel: Op, knobs: Mapping) -> str | None:
    """The key ``knobs`` spells the storage of ``kernel``'s one carried state under, or ``None``: the state's
    content (:attr:`TileOp.state_routes`)."""
    tile = kernel_tile(kernel)
    routes = tile.state_routes if tile is not None else ()
    key = f"STAGE@{routes[0]}" if len(routes) == 1 else None
    return key if key in knobs else None


class Featurizer:
    """The one featurizer every prior reads: a candidate's row is the card's ``H_*`` features, the decided kernel's
    stamps (:func:`stamps`), whether its schedule space holds a warp plan, and the candidate's knobs
    (:func:`knob_features`), joined with the kernels the candidate leaves summed and maxed (:func:`piece_features`).
    A schedule row leaves its kernel whole; a placement arm leaves the cut's pieces. Training and deploy featurize
    through :meth:`features`, so both priors read one feature set, and nothing a row is built from is stored: every
    ``S_*`` feature is computed here from the kernel."""

    def __init__(self, base: Mapping[str, float], ctx=None) -> None:
        self.base = dict(base)
        self.ctx = ctx

    @classmethod
    def of(cls, ctx) -> Featurizer:
        """The featurizer of the card and regime ``ctx`` compiles for."""
        return cls(ctx.features(), ctx)

    def features(self, kernel: Op, knobs: Mapping = MappingProxyType({}), *, pieces: Graph | Op | None = None) -> dict[str, float]:
        """One candidate's feature row. ``kernel`` is the kernel the fork decides; ``knobs`` the candidate's own row;
        ``pieces`` the kernels it leaves (a cut's fragment ``Graph`` or the fused op; ``None``: the kernel itself)."""
        base = {**self.base, **stamps(kernel)}
        terms = self.terms(kernel) if pieces is None else ()
        if any(term.warp_eligible for term, _ in terms):
            base["S_warp_eligible"] = 1.0
        knobs = _at_sites(terms, knobs)
        if (key := _state_key(kernel, knobs)) is not None:
            # A carried state's storage is no operand fill: the row prices it as its own facts.
            base["D_state_shared"] = float(knobs[key] == "d1/smem")
            base["D_state_reg"] = float(knobs[key] == "d1/reg")
            knobs = {name: value for name, value in knobs.items() if name != key}
        row = knob_features({**base, **knobs})
        if terms:
            tiled = [list(_tiled_nodes(term.tile, knobs)) for term, _ in terms]
            row.update(_launch_features(terms[0][0].tile, tiled[0], knobs, base))
            if fill := _register_fill(tiled):
                row["D_register_fill"] = fill
        row.update(_whole(kernel) if pieces is None else piece_features(kernel, kernel_pieces(pieces)))
        return row

    def terms(self, kernel: Op) -> tuple:
        """The terms the classic schedule offers ``kernel`` on, with their sites' offers (``_row.kernel_offers``): what a
        schedule row is read against. Empty for a kernel no tile stands behind, on a CPU, and for a featurizer given no
        context."""
        from emmy.compiler.pipeline.passes.tile._row import kernel_offers  # noqa: PLC0415

        tile = kernel_tile(kernel)
        if tile is None or tile.op is None or self.ctx is None or self.ctx.backend_name == "cpu":
            return ()
        return kernel_offers(tile, self.ctx)

    def warp_eligible(self, kernel: Op) -> bool:
        """Whether the classic schedule space of ``kernel`` holds a warp plan on this card — the scheduling
        problem's own answer, whatever the precision pins are. A schedule row reads it: a scalar tile on such a
        kernel competes against tensor cores."""
        return any(term.warp_eligible for term, _ in self.terms(kernel))


def _at_sites(terms: tuple, knobs: Mapping) -> Mapping:
    """``knobs``, a schedule row, read at the sites of its kernel's ``terms`` (:meth:`Featurizer.terms`): at each, the
    value the row takes there, which is the row's where it spells the site's key and the site's one value where the
    site spells none. The row's term is the one whose states take the storage it names. A key the row spells that
    names no site of the walk (a row spelled before the walk) is read as it is spelled."""
    from emmy.compiler.ir.schedule.classic.schedule import classic_state_keys  # noqa: PLC0415

    row = {str(key): str(value) for key, value in knobs.items()}
    for term, offers in terms:
        if all(row[key] in {stage.spell() for stage in term.state_stages} for key in classic_state_keys(term.tile) if key in row):
            sites = {key: knobs.get(key, values[0]) for key, values in offers.items() if key in knobs or len(values) == 1}
            return {**{key: value for key, value in knobs.items() if key not in offers}, **sites}
    return knobs


def _tiled_nodes(tile, knobs: Mapping):
    """Each node of ``tile`` the schedule row ``knobs`` tiles, with its plan, the root-most first."""
    from emmy.compiler.ir.schedule.classic.schedule import classic_node_key  # noqa: PLC0415

    for site in tile.family_sites["TILE"]:
        plan = _tile_plan({"TILE": knobs.get(classic_node_key(tile, "TILE", site)) or "", "WORK": knobs.get("WORK") or ""})
        if plan is not None and plan.is_tiled:
            yield tile.sites[site].node, plan


def _register_fill(tiled: list) -> float:
    """How full the fragments of a tensor-core tile make the registers its threads may hold (``register_envelope``): the
    sums and the operand of every product the kernel sums at the tile's site, and the operand they share once. The
    products of one kernel are live together, so a tile that fits one product spills where the kernel holds two. The
    fullest tile's where a kernel has several (``tiled``, by the kernel's terms); 0 without one."""
    from emmy.compiler.ir.schedule.classic.refusals import register_envelope  # noqa: PLC0415

    fill = 0.0
    for node, plan in chain.from_iterable(tiled):
        if plan.is_warp:
            a, b = (plan.atom.fragment_registers(role) for role in "ab")
            product = plan.reg_n * b + plan.reg_m * plan.reg_n * plan.atom.sum_registers
            held = plan.reg_m * a + len(node.bilinear_channels()) * product
            fill = max(fill, held / register_envelope(plan.block_threads))
    return fill


def _launch(tile, tiled: list, knobs: Mapping) -> tuple[int, int, int]:
    """The blocks the kernel ``tile`` is launched with under the schedule row ``knobs``, the threads of one, and the
    blocks a cell's sum is split over. One launch runs the whole kernel, whatever number of places of it carry a
    schedule: its cells are those of the free axes the grid binds, and the tile on two of them divides their sides,
    the last block standing whole. A loop the block runs (a store's sweep) is no cell, nor is a tile inside another
    sum the grid's. With no tile a block holds the cells its sum packs, and with no threads named a block of
    ``BLOCK_SIZE`` takes one cell a thread: of a kernel with fewer cells the other threads have no work, and do not
    count."""
    from emmy.compiler.ir.kernel.ir import BLOCK_SIZE  # noqa: PLC0415

    spelled = str(knobs.get("WORK") or "")
    work, free = _parsed_work(spelled), {axis.name: axis.hint_extent for axis in tile.place.free}
    sums = [plan for key, value in knobs.items() if value and family_of(key) == "REDUCE" and (plan := _parsed_reduce(str(value), spelled))]
    split = math.prod(plan.cta for plan in sums)
    threads, held = work.count if work.kind == "thread" else 1, 1
    for plan in sums:
        if plan.coop > 1:  # a transposed sum reads a run of cells in each lane of a warp
            held = plan.coop_output_lanes * plan.coop_columns if plan.coop_transposed else work.units[1]
    cells = math.prod(free.values())
    for node, plan in tiled:
        sides = tile.grid_sched.mn_of(node)
        if sides is None and len(free) == 1:
            cells, held = -(-cells // (plan.tile_m * plan.tile_n)), 1
        elif sides is None or not {side.name for side in sides} <= free.keys():
            continue
        else:
            grid = free | {side.name: -(-side.hint_extent // width) for side, width in zip(sides, (plan.tile_m, plan.tile_n), strict=True)}
            cells, held = math.prod(grid.values()), 1
        threads = plan.block_threads
        break
    if threads == 1:
        threads, held = min(cells * split, BLOCK_SIZE), BLOCK_SIZE
    return -(-cells * split // held), threads, split


def _launch_features(tile, tiled: list, knobs: Mapping, base: Mapping) -> dict[str, float]:
    """The ``D_*`` columns of a schedule row's launch (:func:`_launch`), in place of those :func:`knob_features` sums
    over the nodes of a row with no kernel at hand: summed, a node with no tile counted a block for every output cell
    beside the tiled one's, and three nodes of one kernel made 2^54 blocks of 448."""
    blocks, threads, split = _launch(tile, tiled, knobs)
    return {
        "D_splitk": float(split),
        **_threads(threads),
        **_occupancy(blocks, split, float(base.get("H_sm_count") or 170.0), base["S_ext_free_prod"], base.get("S_ext_reduce_prod", 0.0)),
    }


def stamps(op: Op) -> dict[str, float]:
    """The ``S_*`` row of the kernel ``op`` realizes: :func:`structure_features` of the body its identity digests —
    its tile's derived body (``wire.kernel_tile``), or a loop op's own body where no tile stands behind it — with
    each recurrence stored in place (``stored_in_place``): the identity holds a state's step in a subroutine, and
    the kernel runs it where it calls it, once per step and cell. The operand dtypes are read off the kernel's own
    io. A function of the kernel alone, so it is computed wherever it is read and never stored; memoized on the
    kernel, which is immutable. Empty for an op that is no kernel."""
    from emmy.compiler.ir.loop import LoopOp  # noqa: PLC0415
    from emmy.compiler.ir.loop.assembly import stored_in_place  # noqa: PLC0415

    kernel = kernel_tile(op) or op
    cached = kernel.__dict__.get("_stamps")
    if cached is None:
        body = kernel.written_out().body if isinstance(kernel, LoopOp) else getattr(kernel, "loop_body", None)
        cells = {axis.name for axis in kernel.place.free} if kernel_tile(op) is not None else ()
        cached = structure_features(stored_in_place(body)[0], {**kernel.outputs, **kernel.inputs}, cells) if body is not None else {}
        kernel.__dict__["_stamps"] = cached
    return cached


def kernel_pieces(option: Graph | Op) -> list[tuple[Op, bool]]:
    """Each kernel ``option`` leaves — a cut's pieces, bound to the fragment's buffers, or the fused kernel itself —
    with whether it folds a whole contraction."""
    from emmy.compiler.graph import Graph  # noqa: PLC0415
    from emmy.compiler.ir.tile.ir import TileOp  # noqa: PLC0415

    if isinstance(option, Graph):
        ops = [node.op.with_io(option, node) for node in option.nodes.values() if isinstance(node.op, TileOp)]
    else:
        ops = [option]
    return [(op, op.op is not None and op.op.tiles_whole()) for op in ops]


def piece_features(kernel: Op, left: list[tuple[Op, bool | None]]) -> dict[str, float]:
    """The ``P_*`` block: how many kernels a candidate leaves, each ``S_*`` stamp summed and maxed over them, and —
    where known — how many fold a whole contraction, which tells apart cuts whose Loop histograms agree but whose
    contraction has a surrounding projection."""
    rows = [stamps(op) for op, _ in left]
    feats = {"P_n_pieces": float(len(left))}
    for key in sorted({k for row in rows for k in row}):
        values = [row.get(key, 0.0) for row in rows]
        feats[f"P_sum_{key[2:]}"] = sum(values)
        feats[f"P_max_{key[2:]}"] = max(values)
    if all(whole is not None for _, whole in left):
        feats["P_n_whole_contraction_roots"] = float(sum(whole for _, whole in left))
    whole = stamps(kernel)
    if whole.get("S_ext_trips"):
        # The work the candidate's kernels do against the work the kernel it decides does: 1 where the kernel stays
        # whole, below it where a cut computes a cone once that the whole kernel recomputed per output.
        feats["P_trips_ratio"] = feats["P_sum_ext_trips"] / whole["S_ext_trips"]
        # The same against the work that is left once nothing is recomputed (``_varying_trips``): far above 1 where
        # the pieces do work the kernel never did, as dense maps composed for a rank-one step.
        feats["P_varying_ratio"] = feats["P_sum_ext_varying_trips"] / whole["S_ext_varying_trips"]
    return feats


def _whole(kernel: Op) -> dict[str, float]:
    """The ``P_*`` block of a kernel left as it is, which every schedule row of it has: memoized on the kernel."""
    if (cached := kernel.__dict__.get("_whole")) is None:
        cached = kernel.__dict__["_whole"] = piece_features(kernel, [(kernel, None)])
    return cached


def _serial_cell_trips(knobs: dict) -> float:
    """The trips a thread actually serializes: the kernel's worst per-cell reduce-nest product
    (``S_ext_serial_cell_work``, :func:`stamps`) after the row's reduce-partition
    coverage. cta (``g<n>``) and coop lanes divide; the register/ILP fold (``r<n>``) does not —
    the same thread walks every trip, just on independent accumulator chains. ``0.0`` when the
    row carries no such feature."""
    work = float(knobs.get("S_ext_serial_cell_work") or 0.0)
    if not work:
        return 0.0
    decomp = _reduce_decomp(knobs)
    return work / max(decomp.cta * decomp.coop, 1)


def _free_slots(knobs: dict) -> tuple[int, int, int, int] | None:
    """The ``(par_n, reg_n, par_m, reg_m)`` slot widths for the (≤2) tiled free axes.

    Both fragments source the free split from the single ``TILE`` codec (site value + the row's
    ``WORK`` inventory — ``_tile_plan`` decodes both grammars). The **warp** fragment keeps the
    TRUE codec axes — ``(WN, FN)`` / ``(WM, FM)`` verbatim: the mma atom is physically asymmetric
    (``atom_m ≠ atom_n``) and the enumeration offers both orientations (``w4x2`` and ``w2x4`` are
    different tiles), so any re-ordering here collapses transposed siblings into one feature
    vector / signature and mislabels ``tile_m`` / ``tile_n`` on every row whose wide slot is M.
    The **scalar** fragment canonicalizes wide-is-``n`` (the coalesced slot) — a no-op for every
    enumerated row (the scalar grid spells ``par_n ≥ par_m``), kept so recorded scalar rows'
    historical encoding does not shift. A single free axis fills the ``n`` slot with a degenerate
    ``(1, 1)`` ``m`` slot. Returns ``None`` for a non-tiled scalar kernel (per-cell ``TILE``)."""
    tile = _tile_plan(knobs)  # one parse for exact or bare analytical values — the atom discriminates
    if tile is None or not tile.is_tiled:
        return None
    if tile.is_warp:
        return tile.units_n, tile.reg_n, tile.units_m, tile.reg_m
    pairs = [(tile.units_n, tile.reg_n), (tile.units_m, tile.reg_m)]
    pairs.sort(key=lambda pr: (pr[0], pr[1]), reverse=True)  # wider par = the n slot
    (par_n, reg_n) = pairs[0]
    (par_m, reg_m) = pairs[1] if len(pairs) >= 2 else (1, 1)
    return par_n, reg_n, par_m, reg_m


@dataclass(frozen=True)
class _Decomp:
    """The reduce-axis decomposition factors the featurizer reads (``fold``/``cta``/``coop``)
    plus the cross-CTA ``finalize`` codec letter. The per-thread serial remainder is derived by
    the materializer (``ceil(extent / parallel)``), never spelled by the ``REDUCE`` codec, so it
    is NOT a field here — a ``serial`` field defaulting to 1 is what silently fed the warp
    K-chunk features for a year (the K-chunk lives on the ``TILE`` codec, ``Tile.bk``)."""

    fold: int = 1
    cta: int = 1
    coop: int = 1
    finalize: str = "atomic"
    # The ``coop-t`` transposed cooperative band (k-major matvec lane mapping) — a different
    # kernel from the interleaved ``coop`` at the same width, so it must reach both the features
    # and the ``tile_signature`` identity (``coop-t`` goldens are recorded in the per-GPU golden files).
    coop_transposed: bool = False
    # The lane's contiguous run (``/v<n>``; the output columns a ``coop-t`` lane owns): part of the identity, so a
    # ``coop/v8`` golden row matches its own candidate, and read by ``D_reduce_run`` on a ``coop`` band.
    columns: int = 1


def _reduce_decomp(knobs: dict) -> _Decomp:
    """The primary reduce axis's ``(cta, coop, reg)`` partition factors, decoded from the
    single ``REDUCE`` codec knob (``g<cta>`` cta / ``coop[-t]`` coop / ``r<reg>`` reg — the reduce
    tier's one decomposition knob, decided by the classic schedule). The ``serial``
    remainder is derived from the schedule (``ceil(extent / parallel)``), not a knob, so it
    stays the ``_Decomp`` default."""
    from emmy.compiler.ir.schedule import Reduce, Work  # noqa: PLC0415

    work, _tile, _stage, reduce = _row_values(knobs)
    plan = _parsed_reduce(reduce, work)
    if plan is None:
        if reduce and "coop" in reduce:
            # A site ``coop`` value with no WORK inventory in the dict (a fork PREFIX row cut
            # above the WORK level, or a stripped evidence dict): the width is genuinely
            # unknown — degrade to the serial decomposition rather than raise mid-featurize.
            return _Decomp()
        Reduce.parse(reduce, Work.parse(work))  # re-raise the original error, uncached
        raise AssertionError("unreachable — the uncached parse must raise what the memo mapped to None")
    # ``finalize`` must be forwarded here AND by every ``_geom_feats`` caller: dropping it leaves
    # a default "atomic" in place, so ``D_finalize_kernel`` goes dead (0.0) on the affected rows
    # and the offline prior's atomic-free split interaction never fires (found scalar-side by the
    # 2026-07-07 reduce-featurization tests; the warp tier repeated the same drop until 2026-07-28).
    return _Decomp(
        fold=plan.reg, cta=plan.cta, coop=plan.coop, finalize=plan.finalize, coop_transposed=plan.coop_transposed, columns=plan.coop_columns
    )


def _packed_cells(knobs: dict) -> int:
    """Cells stacked per CTA by ``packed_works`` (``WORK=t<coop>x<cells>``); 1 otherwise."""
    work, _tile, _stage, _reduce = _row_values(knobs)
    if not work:
        return 1
    try:
        inv = _parsed_work(work)
    except ValueError:
        return 1
    return inv.units[1] if inv.kind == "thread" and len(inv.units) > 1 else 1


def tile_signature(knobs: dict) -> tuple:
    """Schema-agnostic structural identity of a tile config: the free-axis slots, the slab
    K-chunk, the primary reduce decomposition, and the atom kind — read from the native codec
    knobs (``TILE`` / ``REDUCE`` / ``STAGE``, either exact-site or bare analytical values). Two configs
    with equal signatures are the same kernel variant whichever key form spelled them, so this
    is the bridge for matching a recorded golden file row against the native enumeration's
    candidate rows (``emmy fit``'s golden group builder / ``search/ranking.evaluate_record``).
    The K-chunk (``Tile.bk``) is part of the identity — without it every ``k<n>`` sibling in
    a warp pool joined ambiguously (a golden recorded at ``k4`` matched the ``k1`` candidate).
    Operand staging (the ``STAGE`` codec) is part of the identity — a staged and a gmem-direct
    config are different variants — but defaults to ``None`` when absent, so a golden recorded
    without a ``STAGE`` still matches a native unstaged candidate (both ``None``)."""
    slots = _free_slots(knobs)
    decomp = _reduce_decomp(knobs)
    packed = _packed_cells(knobs) if slots is None and decomp.coop > 1 else 1
    return (slots, _tile_bk(knobs), decomp, mma_atom(knobs), _stage_sig(knobs), packed)


def _tile_bk(knobs: dict) -> int:
    """The warp tile's slab K-chunk (``Tile.bk``, atom_k multiples) for ``tile_signature``;
    1 on the scalar tier / per-cell / unparseable rows (the scalar codec spells no K token).
    Decoded via ``_tile_plan`` from either an exact site or a bare analytical value."""
    plan = _tile_plan(knobs)
    return plan.bk if plan is not None else 1


def _stage_sig(knobs: dict) -> tuple | None:
    """The structural staging identity for ``tile_signature``: the ``(depth, transport)`` of every site that
    stages, in order, or ``None`` when none does (the gmem-direct baseline). A kernel that carries a state and
    stages an operand has two ``STAGE`` sites, and a row that keeps the state in shared memory is another variant
    than the one that keeps it in global memory whatever the operand's site says. The sites' names are no part of
    it, so a row that spells a bare ``STAGE`` still meets the candidate that spells the site. ``split`` (one
    transport per staged edge — the flash stream's form) is a different pipeline from the single grouped
    transport, so it is part of the identity."""
    staged = []
    for key, spec in knobs.items():
        if spec and (key == "STAGE" or key.startswith("STAGE@")):
            st = _parsed_stage(str(spec))
            if st is not None:
                staged.append((st.depth, st.transport))
    return tuple(sorted(staged, key=repr)) or None


def _threads(threads: int) -> dict[str, float]:
    """The threads of a block, and whether they are a power of two: a periodic predicate no split on ``D_threads`` can
    express."""
    return {"D_threads": float(threads), "D_pow2_threads": 1.0 if threads > 0 and (threads & (threads - 1)) == 0 else 0.0}


def _occupancy(ctas: float, splitk: int, sm: float, free_prod: float, k_ext: float) -> dict[str, float]:
    """How a launch of ``ctas`` blocks fills the card's ``sm`` cores, where each cell's sum is split over ``splitk`` of
    the blocks."""
    out = {}
    free_ctas = ctas / splitk
    waves = math.log2(max(ctas / sm, 1e-3))
    out["D_log2_ctas"] = math.log2(max(ctas, 1.0))
    out["D_log2_waves"] = waves  # CTAs relative to SM count
    # How full the last wave is: 112 CTAs on 108 SMs leave the second wave 4% full and nearly double the time
    # of one full wave. A periodic function of the CTA count, which no split on ``D_log2_waves`` can express.
    full = math.ceil(ctas) / sm
    out["D_wave_fill"] = full / math.ceil(full)
    # Split-K beyond what occupancy needs is pure atomic/combine waste. The free
    # axes alone give ``free_ctas = free_prod/area`` CTAs; split-K is justified
    # only to lift that toward ~2 waves. The terms above
    # fold ``splitk`` straight into ``ctas``, so they CANNOT tell "≈2 waves via a
    # small tile" (golden, free) from "≈2 waves via heavy split-K on a big tile"
    # (atomic-bound) — both score the same waves. This credits split-K up to the
    # need and penalizes the excess.
    # Split-K is justified to (a) lift occupancy toward ~2 waves AND (b) hide the K-streaming
    # latency of a K-HEAVY GEMM — a long reduction per output tile parallelizes across the split
    # CTAs even when the free dims already fill the machine. The occupancy-only ``needed`` mispriced
    # exactly (b): mlp_down (M=512, N=4096, K=14336) has ``free_ctas`` alone saturating the SMs, so
    # it credited ZERO split and ranked the winning ``g8k`` golden ~9000-deep. ``k_ext /
    # sqrt(free_prod)`` is the K-per-output-linear-dim heaviness (config-independent; ≈1 for a
    # square / balanced GEMM, large only when K ≫ √(M·N)) — a second floor on the split the shape
    # justifies.
    occ_need = 2.0 * sm / max(free_ctas, 1.0)
    kheavy_need = k_ext / math.sqrt(max(float(free_prod), 1.0)) if k_ext > 0 else 1.0
    needed = max(occ_need, kheavy_need, 1.0)
    out["D_splitk_excess"] = math.log2(max(splitk / needed, 1.0))
    # The deficit side: UNDER-splitting a shape that justifies a wide split (``splitk < needed``)
    # is the K-heavy miss — the penalty that lifts the ``g<w>k`` golden over the ``g1`` tile the
    # occupancy terms alone rank as safe. Zero once ``splitk ≥ needed`` (and for every shape with
    # ``needed == 1``, so the well-tuned non-split geometries are untouched).
    out["D_splitk_deficit"] = math.log2(max(needed / max(float(splitk), 1.0), 1.0))
    return out


def _geom_feats(
    knobs: dict,
    *,
    threads: int,
    cells: int,
    tile_m: int,
    tile_n: int,
    splitk: int,
    bn: int,
    bm: int,
    bk: int,
    br: int,
    free_prod,
    sm: float,
    warp: bool,
    finalize: str = "atomic",
) -> dict[str, float]:
    """The engineered ``D_*`` tile-geometry / occupancy feature family — the
    single featurization the priors rank on: the derived signal a tree can't
    cheaply reconstruct from raw knobs + the *coarse* ``S_ext_*`` extents. A
    monotone transform of a kept column, or a threshold on one, is left out: a
    tree forms it with a split.

    ``warp`` selects the tier. ``free_prod`` is the output free-dim
    product (``S_ext_free_prod``); when present the occupancy terms are added —
    ``#CTAs ≈ M·N / tile_area · SPLITK`` (ceil-free, needs only the product the
    ``S_*`` features carry, not the per-axis split). ``BN``/``BM`` are the OFF
    sentinel ``0`` on a warp row. A schedule row of a kernel takes the launch's own count instead
    (:func:`_launch_features`). The K-chunk ``bk`` is a knob of the warp tier alone (the ``TILE`` codec's ``k<n>``,
    atom_k multiples)."""

    def l2(x: float) -> float:
        return math.log2(max(float(x), 1.0))

    area = max(tile_m * tile_n, 1)
    reuse = area / (tile_m + tile_n) if (tile_m + tile_n) else 0.0
    aspect = l2(tile_m) - l2(tile_n)
    k_ext = float(knobs.get("S_ext_reduce_prod") or 0.0)
    kchunks = max((k_ext / br) / bk, 1.0) if k_ext > 0 else 1.0
    out = {
        # core geometry
        **_threads(threads),
        "D_cells": float(cells),
        "D_tile_m": float(tile_m),
        "D_tile_n": float(tile_n),
        "D_log2_area": l2(area),
        "D_reuse": reuse,
        "D_aspect": aspect,
        "D_near_kchunks": -abs(l2(kchunks) - 5.0),
        # thread-tier geometry bands (raw BN/BM/BK/SPLITK; 0 on a warp row)
        "D_l2_bn": l2(bn),
        "D_l2_bm": l2(bm),
        "D_bn_ge_bm": 1.0 if bn > 0 and bn >= bm else 0.0,
        "D_w_l2_bk": l2(bk) if warp else 0.0,
        "D_splitk": float(splitk),
        # Cross-CTA finalize fold (the REDUCE codec ``c`` field's letter): 1.0 = deferred
        # KERNEL combine (``c<cta>k``), 0.0 = in-place ATOMIC (``c<cta>a`` / bare). The
        # offline prior's split-K gate reads it.
        "D_finalize_kernel": 1.0 if (splitk > 1 and finalize == "kernel") else 0.0,
        # A scalar tile on a warp-ELIGIBLE contraction (operands of 16 bits or fewer, atoms offered —
        # ``Featurizer.warp_eligible``, which does not count the TF32 atom of an fp32 product) competes against
        # tensor cores: the
        # roofline bar none of the flat geometry terms can see. 0 on warp rows and on kernels
        # with no warp offer, so fp32 / non-contraction ranking is untouched.
        "D_scalar_on_warp_eligible": 1.0 if (not warp and float(knobs.get("S_warp_eligible", 0.0) or 0.0) > 0) else 0.0,
    }
    if free_prod:
        out.update(_occupancy(float(free_prod) / area * splitk, splitk, sm, free_prod, k_ext))
        # The deferred split-K finalize (``g<w>k``) writes + re-reads a full free-size partial
        # workspace and launches the combine kernel — a round-trip volume the in-place atomic
        # ``g<w>a`` finalize does not pay.
        out["D_splitk_roundtrip"] = l2(free_prod) if out["D_finalize_kernel"] else 0.0
    return out


# The reduce-partition slice of the shared ``_geom_feats`` block — the keys a TILE-less row keeps.
# The tile-geometry keys (area / bands / aspect / cells) would be fabricated constants on a row
# with no tile; the thread / split-K / finalize / occupancy keys carry the real partition signal
# (``area=1`` makes ``#CTAs = free_prod·splitk`` — exactly the per-output-cell reduce grid).
_REDUCE_FEATURE_KEYS = (
    "D_threads",
    "D_cells",
    "D_pow2_threads",
    "D_splitk",
    "D_splitk_excess",
    "D_finalize_kernel",
    "D_splitk_roundtrip",
    # The scalar-on-warp-eligible guard MUST travel with the bonus features: a per-cell contraction
    # leaf (TILE decided-OFF, REDUCE coop fold) is exactly a scalar row competing against tensor
    # cores, and granting it the thread/occupancy bonuses without this penalty made greedy deploy a
    # 1157us per-cell b256 kernel over the 3.5us mma golden (square.512.fp16, 2026-07-07 5090 gate).
    "D_scalar_on_warp_eligible",
    "D_log2_ctas",
    "D_log2_waves",
    "D_wave_fill",
)


def _reduce_features(knobs: dict) -> dict[str, float]:
    """Reduce-partition ``D_*`` features for a **TILE-less** row — a pure reduce kernel's rows
    (leaves included) and the partial rows at a contraction's REDUCE fork, where no tile is decided
    yet. Without this block the ``REDUCE`` codec featurized ONLY inside :func:`_tile_features` /
    :func:`_warp_tile_features`, so a TILE-less row's siblings (serial vs ``b64`` coop vs ``g2k``
    cross-CTA — 759 µs vs 17 µs subtrees) produced byte-identical vectors and NO prior could rank
    them — the 2026-07-07 cold-baseline REDUCE-regret finding (30–68x median across three cards).
    Runs the same :func:`_geom_feats` formulas with the tile degenerated to one output cell and
    keeps the :data:`_REDUCE_FEATURE_KEYS` slice; the ILP register fold (``r<n>``) rides its own
    ``D_reduce_ilp`` — serial and ``r4`` differ in neither threads nor split-K. Empty when the row
    carries no ``REDUCE`` family key, so pointwise rows stay feature-free as before. Additive
    encoding: raw knob dicts re-featurize at read time, so existing perf rows / reservoirs gain
    these keys on the next fit — no ``FEATURIZER_VERSION`` bump."""
    if not any(family_of(k) == "REDUCE" for k in knobs):
        return {}
    d = _reduce_decomp(knobs)
    cells = _packed_cells(knobs) if d.coop > 1 else 1
    k_ext = float(knobs.get("S_ext_reduce_prod") or 0.0)
    g = _geom_feats(
        knobs,
        threads=d.coop * cells,
        cells=cells,
        tile_m=1,
        tile_n=cells,
        splitk=d.cta,
        bn=0,
        bm=0,
        bk=1,  # a TILE-less row has no K-chunk knob (the serial remainder is derived, not spelled)
        br=d.coop,
        free_prod=knobs.get("S_ext_free_prod"),
        sm=float(knobs.get("H_sm_count") or 170.0),
        warp=False,
        finalize=d.finalize,
    )
    out = {k: g[k] for k in _REDUCE_FEATURE_KEYS if k in g}
    out["D_reduce_ilp"] = math.log2(max(float(d.fold), 1.0))
    out["D_coop_excess"] = math.log2(max(float(d.coop) / k_ext, 1.0)) if k_ext > 0 else 0.0
    # The ``coop-t`` transposed band: same thread count as its interleaved twin, entirely different
    # kernel (k-major lane sweep, smem-tree combine) — without this flag the two featurize
    # byte-identically. Coop moves enumerate on the TILE-less / per-cell tier only, so this block
    # is the one place the letter needs to surface.
    out["D_reduce_transposed"] = 1.0 if d.coop_transposed else 0.0
    # A ``coop/v<n>`` lane reads ``n`` adjacent reduce elements per step, one vector load where the operand is
    # contiguous along the reduction: the same threads and split as its plain band, a different kernel.
    out["D_reduce_run"] = 0.0 if d.coop_transposed else math.log2(max(float(d.columns), 1.0))
    return out


def _tile_features(knobs: dict) -> dict[str, float]:
    """Scalar thread-tile ``D_*`` features (``BN·BM`` threads, ``BM·FM × BN·FN``
    output). Empty unless the core tile knobs (``BN/BM/FM/FN``) are present, so
    pointwise / non-tiled kernels are unaffected (a TILE-less row with a
    ``REDUCE`` codec gets the :func:`_reduce_features` block instead). Warp-tier
    (tensor-core) rows are skipped here — :func:`knob_features` computes their
    occupancy via :func:`_warp_tile_features` (the warp tile is ``WM·WN·32``
    threads, ``WM·FM·atom_m × WN·FN·atom_n`` output), so the warp ``BM=BN=0`` OFF
    sentinels don't feed a meaningless scalar tile."""
    if is_warp(knobs):
        return {}
    slots = _free_slots(knobs)
    if slots is None:
        return {}
    par_n, reg_n, par_m, reg_m = slots  # (BN, FN, BM, FM)
    d = _reduce_decomp(knobs)
    # The scalar ``TILE`` codec spells no K-chunk (the smem slab's K granularity is derived
    # fit-to-smem at stage resolution, never a knob), so ``bk`` is 1 here.
    bn, bm, fm, fn, br, bk, splitk = par_n, par_m, reg_m, reg_n, d.coop, 1, d.cta
    return _geom_feats(
        knobs,
        threads=bn * bm * br,
        cells=fm * fn,
        tile_m=bm * fm,
        tile_n=bn * fn,
        splitk=splitk,
        bn=bn,
        bm=bm,
        bk=bk,
        br=br,
        free_prod=knobs.get("S_ext_free_prod"),
        sm=float(knobs.get("H_sm_count") or 170.0),
        warp=False,
        finalize=d.finalize,
    )


def _warp_tile_features(knobs: dict) -> dict[str, float]:
    """Warp-tier (tensor-core MMA) tile ``D_*`` features — the warp analogue of
    :func:`_tile_features`. The CTA runs ``WM·WN`` warps (``·32`` lanes) over a
    ``WM·FM·atom_m × WN·FN·atom_n`` output tile, where ``atom_m/atom_n`` are the MMA cell dims read
    from the parsed warp ``TILE`` value's atom. Empty if the ``TILE`` value isn't a warp form or
    doesn't parse (so a malformed row degrades gracefully)."""
    plan = _tile_plan(knobs)
    if plan is None or not plan.is_warp:
        return {}
    am, an = plan.atom.atom_m, plan.atom.atom_n
    slots = _free_slots(knobs)
    if slots is None:
        return {}
    wn, fn, wm, fm = slots  # (WN, FN, WM, FM) — the true codec axes (units_n/reg_n/units_m/reg_m)
    if wm <= 0 or wn <= 0:
        return {}
    d = _reduce_decomp(knobs)
    out = _geom_feats(
        knobs,
        threads=wm * wn * 32,
        cells=fm * fn,
        tile_m=wm * fm * am,
        tile_n=wn * fn * an,
        splitk=d.cta,
        bn=0,  # OFF sentinels: the BN/BM bands don't fire on a warp row
        bm=0,
        # The slab K-chunk is the TILE codec's ``k<n>`` token (``Tile.bk``, atom_k multiples —
        # the codec's native unit). It used to read
        # the never-set ``_Decomp.serial`` (always 1), so every ``D_w_*_bk`` was constant and
        # k-chunk siblings featurized byte-identically.
        bk=plan.bk,
        br=d.coop,
        free_prod=knobs.get("S_ext_free_prod"),
        sm=float(knobs.get("H_sm_count") or 170.0),
        warp=True,
        # Forward the split-K finalize letter: without it the ``_geom_feats`` default ("atomic")
        # made a warp ``g<n>k`` row featurize as its ``g<n>a`` twin — the deferred-combine choice
        # was invisible exactly on the tensor-core tier where wide split-K matters most.
        finalize=d.finalize,
    )
    # The warp-grid arrangement: how the CTA's warps split across the two canonical free slots
    # (``_free_slots``' wide/narrow ordering, same convention as the scalar ``D_l2_bn``/``D_l2_bm``
    # pair). The CTA tile dims fold ``w·f·atom``, so no tile-level feature recovers the grid
    # itself — yet it decides per-warp fragment reuse vs cross-warp parallelism. The 2026-07-09
    # 5090 sweep's TILE misses were exactly wide-vs-narrow warp grids over the same pool (golden
    # w2x4/w4x2 vs picked w4x1/w8x2). Absent on scalar rows (skip-if-missing 0.0), like the
    # tier-split ``D_w_*_bk`` pair.
    out["D_w_grid_m"] = math.log2(max(wm, 1))
    out["D_w_grid_n"] = math.log2(max(wn, 1))
    out["D_w_grid_aspect"] = math.log2(max(wm, 1)) - math.log2(max(wn, 1))
    return out


def _atom_features(atom) -> dict[str, float]:
    """Physical-property expansion of a tensor-core :class:`AtomKind` (the warp ``TILE`` codec's
    bare atom token) into the ``MMA_*`` feature family the priors rank on: the tier flag, the cell
    ``(m, n, k)`` dims, and the multiplicand / accumulator bit-widths."""
    m, n, k = atom.shape
    return {
        "MMA_tier": 1.0,
        "MMA_atom_m": float(m),
        "MMA_atom_n": float(n),
        "MMA_atom_k": float(k),
        "MMA_a_bits": float(atom.operand_bits("a")),
        "MMA_acc_bits": float(atom.operand_bits("c")),
    }


def _as_bool(v: object) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.lower() in {"1", "true", "yes", "on"}
    return bool(v)


def _coerce_float(v: object) -> float | None:
    try:
        return float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# The ``S_*`` stamps — a kernel body's structural features
# ---------------------------------------------------------------------------


def structure_features(body: Body, buffers: Mapping | None = None, cells: Collection[str] = ()) -> dict[str, float]:
    """Flat ``S_``-prefixed structural feature dict for a Loop IR ``body``:
    the extent-free skeleton merged with the ``S_ext_*`` loop extents.

    ``buffers`` (a kernel's io: buffer name to ``Tensor``) supplies operand dtypes for the ``S_dtype_*``
    multiset; omit it (an ad-hoc caller with a bare body) to skip dtype features. ``cells`` names the axes of the
    kernel's grid, each point of which is computed on its own (:func:`_extents`); without them the body is one cell.
    Values are floats so the dict drops straight into the numeric feature row."""
    return {**_skeleton(body, buffers), **_extents(body, cells)}


def _skeleton(body: Body, buffers: Mapping | None) -> dict[str, float]:
    """Extent-free histogram: stmt-type counts + pointwise/reduce op multisets
    + loop-nest roles/depth + operand dtype multiset."""
    feats: Counter[str] = Counter()
    loads = body.loads
    feats["S_n_load"] = len(loads)
    feats["S_n_distinct_input"] = len({ld.input for ld in loads})
    feats["S_n_write"] = len(body.writes)
    feats["S_n_accum"] = len(body.accums)
    feats["S_n_cond"] = len(body.iter_of_type(Cond))
    # A definition holds a tree in the stored body; the work it stands for is its operation nodes, one each.
    values = [s.value for s in body.iter() if isinstance(s, (Assign, Accum))]
    operations = [node.operation for value in values for node in value.subterms() if node.operation is not None]
    feats["S_n_assign"] = len(operations)
    for op in operations:
        feats[f"S_pw_{op.name}"] += 1
    for s in body.accums:
        feats[f"S_reduce_{s.op.name}"] += 1
    loops = body.loops
    # A buffer is row-major, so a load whose last index follows a reduction axis reads that axis contiguously:
    # the same contraction over a weight stored the other way round is a different kernel to split or tile.
    reduce_axes = {loop.axis.name for loop in loops if loop.is_reduce}
    feats["S_n_load_reduce_inner"] = sum(1 for ld in loads if ld.index and ld.index[-1].free_vars() & reduce_axes)
    feats["S_n_loop"] = len(loops)
    feats["S_n_reduce_loop"] = sum(1 for loop in loops if loop.is_reduce)
    feats["S_n_free_loop"] = sum(1 for loop in loops if not loop.is_reduce)
    feats["S_loop_depth"] = _loop_depth(body)
    if buffers is not None:
        for ld in loads:
            t = buffers.get(ld.input)
            dt = str(t.dtype) if t is not None else "?"
            feats[f"S_dtype_{dt}"] += 1
    return {k: float(v) for k, v in feats.items()}


def _loop_depth(body: Body) -> int:
    """Max ``Loop`` nesting depth along any path (non-Loop wrappers like
    ``Cond`` recurse without incrementing)."""
    best = 0
    for s in body:
        if isinstance(s, Loop):
            best = max(best, 1 + _loop_depth(s.body))
        else:
            for nested in s.nested():
                best = max(best, _loop_depth(nested))
    return best


def _bounded_mul(value: float, extent: float) -> float:
    """One saturating multiply step of an extent product — never an unbounded Python integer."""
    if extent and value > float_info.max / extent:
        return float_info.max
    return value * extent


def _steps(body: Body) -> Callable[[Loop], float]:
    """How many steps a loop of ``body`` takes: its extent, a symbolic one at the size the kernel is compiled for
    (``Axis.hint_extent``); over a range, what the range spans, the mean of the first and the last step of the loops
    around it. A block of a split sum walks its share and a causal sum half its keys on average. A range that a loaded
    value bounds counts as the whole axis."""
    from emmy.compiler.wire import symbolic_bindings  # noqa: PLC0415

    sizes = {loop.axis.name: loop.axis.hint_extent for loop in body.loops}
    symbols = symbolic_bindings((), (loop.axis.extent for loop in body.loops))

    def steps(loop: Loop) -> float:
        if loop.range is None or not (loop.range[0].free_vars() | loop.range[1].free_vars()) <= sizes.keys() | symbols.keys():
            return float(loop.axis.hint_extent)
        ends = [symbols | at for at in (dict.fromkeys(sizes, 0), {name: size - 1 for name, size in sizes.items()})]
        return sum(max(0, int(loop.range[1].eval(env)) - int(loop.range[0].eval(env))) for env in ends) / 2

    return steps


def _serial_cell_work(body: Body, steps: Callable[[Loop], float]) -> float:
    """Worst per-cell serial trip count: the max over loop-nest paths of the product of the
    reduce-loop extents along the path. Nest-aware where ``S_ext_reduce_prod`` is flat —
    sibling reduces take the max, nested reduces multiply — so a subtree re-evaluated under an
    enclosing reduce is priced by the trips a thread actually serializes (DeepSeek-V4
    ``post4096``'s elected consumer piece recomputed a 16384-step statistics contraction inside a
    4096-step reduce: flat product 2^36-blind, nest product the honest 2^30). Free and sweep
    loops are excluded (grid-distributed / conservative), so the value is a lower bound; saturates at the largest
    finite float."""
    best = 1.0
    for s in body:
        if isinstance(s, Loop):
            inner = _serial_cell_work(s.body, steps)
            if s.is_reduce:
                inner = _bounded_mul(inner, steps(s))
            best = max(best, inner)
        else:
            for nested in s.nested():
                best = max(best, _serial_cell_work(nested, steps))
    return best


def _trips(body: Body, steps: Callable[[Loop], float]) -> float:
    """The statement executions ``body`` performs: every leaf statement once per trip of the loops around it, free and
    reduce alike; saturates at the largest finite float."""
    total = 0.0
    for s in body:
        if isinstance(s, Loop):
            total += _bounded_mul(_trips(s.body, steps), steps(s))
        else:
            nested = s.nested()
            total += sum(_trips(inner, steps) for inner in nested) if nested else 1.0
    return min(total, float_info.max)


def _varying_trips(body: Body, steps: Callable[[Loop], float]) -> float:
    """The statement executions ``body`` performs where each statement runs only as often as its value changes: a
    leaf once per trip of the loops around it whose axis it depends on (``Body.axis_dependencies``; a load of
    a carried state reads the step, the axis of the loop that carries it). :func:`_trips` charges a statement every loop around it,
    so a contraction that sits inside an output loop it does not read is a matrix of work per step there and a row
    here. That is what tells a recurrence whose step is a rank-one update from one whose step is a dense product:
    their loop nests agree, and composing the first costs a matrix product where its walk paid a row."""
    depends = body.axis_dependencies

    def walk(stmts: Body, around: tuple[tuple[str, float], ...]) -> float:
        total = 0.0
        for s in stmts:
            if isinstance(s, Loop):
                total += walk(s.body, (*around, (s.axis.name, steps(s))))
            elif nested := s.nested():
                total += sum(walk(inner, around) for inner in nested)
            else:
                reads = set(s.deps()).union(*(e.free_vars() for e in s.expressions()))
                axes = reads.union(*(depends.get(name, ()) for name in reads))
                runs = 1.0
                for name, extent in around:
                    if name in axes:
                        runs = _bounded_mul(runs, extent)
                total += runs
        return min(total, float_info.max)

    return walk(body, ())


def _extents(body: Body, cells: Collection[str]) -> dict[str, float]:
    """Continuous ``S_ext_*`` loop extents, split by free vs reduce axis
    (``Loop.is_reduce``), each loop at the steps it takes (:func:`_steps`), here and in the work features;
    ``S_ext_n_symbolic_axis`` says how many are symbolic.

    ``S_ext_trips`` is the work the kernel does in all: the statements one cell of the grid runs (``cells`` names the
    grid's axes), times the cells. Before a schedule every cell is computed on its own, so a value the body computes outside
    an output loop, for all the cells of a row, is counted once a cell. That is what a cut that stores the value removes, where
    :func:`_serial_cell_work` says how long one cell takes."""
    free: list[float] = []
    reduce_: list[float] = []
    steps = _steps(body)
    for loop in body.loops:
        (reduce_ if loop.is_reduce else free).append(steps(loop))
    grid = {loop.axis.name: steps(loop) for loop in body.loops if loop.axis.name in cells}

    def of_cell(loop: Loop) -> float:
        return 1.0 if loop.axis.name in grid else steps(loop)

    def bounded_product(values: list[float]) -> float:
        """Multiply extent features without constructing an unbounded Python integer."""
        value = 1.0
        for extent in values:
            value = _bounded_mul(value, extent)
        return value

    return {
        "S_ext_n_free_axis": float(len(free)),
        "S_ext_free_prod": bounded_product(free),
        "S_ext_free_max": float(max(free)) if free else 0.0,
        "S_ext_n_reduce_axis": float(len(reduce_)),
        "S_ext_reduce_prod": bounded_product(reduce_),
        "S_ext_reduce_max": float(max(reduce_)) if reduce_ else 0.0,
        "S_ext_n_symbolic_axis": float(sum(not loop.axis.extent.is_static for loop in body.loops)),
        "S_ext_serial_cell_work": _serial_cell_work(body, steps),
        "S_ext_trips": _bounded_mul(_trips(body, of_cell), bounded_product(list(grid.values()))),
        "S_ext_varying_trips": _varying_trips(body, steps),
    }
