"""A golden against the fresh lowering of its own programs — the check and the fix.

A golden's rows are evidence for the kernels it stores, and a deploy keys them by the kernels it lowers FRESH from
the model. When the compiler starts lowering a program differently the two drift apart: the rows stay in the file
while serving builds kernels none of them describes. :func:`restamp` rewrites the golden onto the fresh lowering:
every target kernel takes the body a fresh lowering of its program gives it; every kernel-set decision is taken
again on the fresh parent, so the pieces it mints take theirs; every row follows its kernel; and no program loses its
kernels: a program no stored target stands in takes every kernel its fresh lowering writes. A file the restamp
leaves unchanged is current, which is what ``emmy golden check`` and the suite ask.
GPU-free.

What a restamp keeps is decided per row, never guessed: a target stands for the fresh kernel that writes its outputs,
and is re-keyed to it when that kernel writes more (the layer regrouped: two stored targets the fresh lowering merges
are one kernel, stored once, with the rows of both); a target whose outputs took another name (the lift names the
buffer a recurrence is stored in after the recurrence) stands for the fresh kernel of its own identity, and keeps its
body and its rows; a target no fresh kernel writes all the outputs of, and none is under another name (the layer
split), is dropped with its decisions and rows, since a row is a schedule of one kernel, and the fresh kernels that
write its outputs are added with no row; a decision the fresh parent no longer
takes the same way (another arm, another number of pieces) is dropped with its pieces' rows, unless only its seam
keys moved and another cut of the fresh parent stores the values its stored pieces store or mints exactly those pieces,
or another value it can keep leaves the stored kernel (:func:`_respelled`), or the parent kept its identity and the cut
leaves another number of pieces now: then the pieces that stand as stored keep their rows, and a new one has none; a row
whose kernel kept its
identity and whose keys name the same sites keeps its measurement, and one whose kernel was re-keyed, or whose
scoped keys were re-spelled onto the nearest offered sites or dropped, keeps its schedule and loses its microseconds
— a proposal, no evidence until a record run on the card measures it again. Re-keyed means the stored body and the
fresh lowering are two kernels: their exact identities, both computed now, differ. A change to how identity is
computed therefore re-keys nothing. A kernel that kept its identity keeps its stored body where that body is the fresh
one up to its buffers' names: one identity can be minted by several parents, each spelling the body's buffers its own
way. An identity is of a body written out, so a stored body can hold the fresh kernel's identity and keep other
subroutines, or none where the fresh one keeps some; such a kernel takes the fresh body and is reported re-written,
its rows as they are. When the decisions
that name one stored
piece (two programs' kernel sets sharing a kernel, say) now mint different kernels, the decisions that still mint
the stored kernel keep it and its rows, whatever order the file lists them in, and every other decision is
re-pointed to the kernel it mints; so a restamp of one program and of the whole file agree on whether that
program's kernel set is current. A row's whole-target latency names the kernel set it timed, and is cleared exactly
when one of those kernels is re-keyed or dropped. A row's scoped schedule keys address sites of the kernel's tile (a
path from the root, by operand position), and move with them: a key the kernel's fresh tile no longer offers is re-spelled to
the one offered key of its family and kind one segment away (:func:`_respelled_keys`), and a key that rule cannot map
to exactly one site is dropped from its row and named, never guessed. A position can also name another site than it
did, which the new tree alone cannot tell: given what each site computed before (``sites``, which a PTX baseline holds),
a key follows its site (:func:`_followed_sites`). A row's classic schedule is spelled as the offer
spells the kernel it builds (:meth:`ClassicScheduleCodec.canonical`) and a key no knob declares is dropped, the
measurement kept; of the rows on one measurement key stands the one a DB import keeps (:func:`_standing`).
"""

from __future__ import annotations

import logging
import pickle
import re
from collections import ChainMap, Counter
from collections.abc import Callable, Collection, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from math import prod
from multiprocessing import get_context
from pathlib import Path
from types import MappingProxyType

from emmy import config
from emmy.compiler import pipeline, provenance
from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import FunctionCallExpression
from emmy.compiler.ir.loop.assembly import UnfusableStmt
from emmy.compiler.ir.loop.ir import LoopOp
from emmy.compiler.ir.schedule.classic import ClassicScheduleCodec, ClassicScheduleContext
from emmy.compiler.ir.schedule.classic.schedule import CLASSIC_FAMILIES, classic_node_key, classic_stage_key, unspelled
from emmy.compiler.ir.stmt import Accum, Assign, Body, written_out
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import loaded_buffers
from emmy.compiler.ir.tile.path import kind as site_kind
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.knob import family_of
from emmy.compiler.pipeline.knob import get as knob_of
from emmy.compiler.pipeline.passes.tile._layout import settled_layouts
from emmy.compiler.pipeline.passes.tile._piece_arm import Unnamed, arm_of_pieces
from emmy.compiler.pipeline.passes.tile._row import kernel_offers, pinned_terms
from emmy.compiler.pipeline.passes.tile._subroutine import (
    cuttable_seams,
    joined_halves,
    joined_spelling,
    kernel_seams,
    realize,
    region_seams,
    stored_as,
)
from emmy.compiler.pipeline.pipeline import Run, _structural_domain
from emmy.compiler.pipeline.search.bench_record import kernel_row
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey
from emmy.compiler.pipeline.search.db import RoutingRow, knobs_json, perf_key
from emmy.compiler.pipeline.search.inventory import KernelInventory
from emmy.compiler.pipeline.search.pins import decided, spelled_arm, unpinned_decisions
from emmy.compiler.pipeline.search.space import regime_pins
from emmy.compiler.specialize import specialize_program
from emmy.compiler.wire import declared_outputs, name_of, wire_class, wire_writes

from .format import GoldenFile, Kernel, Row

logger = logging.getLogger(__name__)

#: A stored kernel body to the kernel-set forks offered on it.
CUT_PASSES = ["tile/lift", "tile/cut"]


def definition(tile, **provenance) -> Kernel:
    """The :class:`Kernel` entry of a tile kernel: its ``kernel`` row
    (:func:`~emmy.compiler.pipeline.search.bench_record.kernel_row`) with ``provenance`` (``traced``, ``origins``,
    ``bindings``) beside it."""
    row = kernel_row(tile)
    return Kernel(loop_ir=row.loop_ir, formed=row.formed, **provenance).keyed(row.exact_identity)


def lift_targets(graph, ctx: Context, *, origins: dict | None = None) -> dict[frozenset[str], TileOp]:
    """The kernels ``graph`` lowers to at ``ctx``, lifted, by the set of buffers each writes — the one lowering a
    trace inventory and a restamp share, so a stored target and its fresh lowering can only differ where the
    compiler differs. With ``origins``, each kernel before the lift puts there, under the buffers it writes, the
    traced ops it computes when it computes every one of them whole — the frontend slice that is its exact Torch twin;
    a kernel holding part of an op, and a piece of a kernel the lift splits, has none."""
    fused = Pipeline.build(pipeline.LOOP_PASSES).run(graph, ctx=ctx, db=None)
    if origins is not None:
        totals = provenance.totals(fused)
        for node in (node for node in fused.nodes.values() if isinstance(node.op, LoopOp)):
            coverage = provenance.coverage(provenance.get(node), totals)
            whole = tuple(sorted(origin for origin in coverage if origin in graph.nodes))
            origins[frozenset(node.buffer_names())] = whole if whole and all(coverage[origin][2] for origin in whole) else ()
    lowered = Pipeline.build(["tile/lift"]).run(fused, ctx=ctx, db=None)
    out: dict[frozenset[str], TileOp] = {}
    for node in lowered.nodes.values():
        if isinstance(node.op, TileOp):
            tile = node.op.with_io(lowered, node)
            out[frozenset(declared_outputs(tile))] = tile
    return out


def mint(
    root: Kernel,
    path: list[RoutingRow],
    ctx: Context,
    *,
    document: GoldenFile | None = None,
    minted: dict[str, TileOp] | None = None,
) -> list[tuple[RoutingRow, bool, list[Kernel]]]:
    """Take the compatible decisions of ``path`` again, from ``root`` down: the kernel's body through the lift and cut pass,
    each fork on a kernel ``path`` decides taking the arm its route spells, every other fork keeping the kernel whole.
    Decisions may follow sibling branches of the root, with at most one route per parent.
    Returns, per route of the path in the order the decisions were taken, the route, whether the fresh lowering
    takes it the same way (``False`` when the fresh parent takes it with another arm — a stale key dropped from a
    route the cut pass still offers — or mints another number of pieces) and the pieces' fresh definitions, none for
    another arm.
    With ``document``, fresh pieces align to stored children by exact identity first, then by what they read and
    write, then by order (:func:`_paired`). ``root`` is the kernel ``path[0]`` names as its parent. With ``minted``,
    each piece's tile is recorded there under its exact identity."""
    return _replay(root, path, ctx, document=document, minted=minted)[1]


def isolated_program(document: GoldenFile, kernel: Kernel, bindings: Mapping[str, int]) -> Graph:
    """One kernel as a program: its formed body, or its exact live tile reconstructed through recorded decisions."""
    from emmy.compiler.pipeline.search.slice import single_node_graph  # noqa: PLC0415

    if kernel.formed:
        return document.executable(kernel, bindings)
    graph, node, minted = _replayed(document, kernel, bindings)
    # Replay keeps unspecified pieces whole. Isolation starts at the piece's birth, before those
    # temporary fuse/layout/split decisions, while retaining receipts inherited from its parent.
    graph.nodes[node].op = minted
    return single_node_graph(graph, node)


def producing_program(document: GoldenFile, kernel: Kernel, bindings: Mapping[str, int]) -> Graph | None:
    """The pieces ahead of a piece in the program its recorded decisions made, which compute what it reads
    (``slice.producers_graph``), under the names the piece reads it by; ``None`` for a target, a piece that reads its
    program's inputs alone, and one whose recorded decisions no longer make it."""
    from emmy.compiler.pipeline.search.slice import producers_graph  # noqa: PLC0415

    if not document.path_to(kernel.ref):
        if kernel.traced is None:
            logger.warning("%s: its inputs are drawn at random (no recorded decision makes it)", _label(kernel))
        return None
    try:
        graph, node, tile = _replayed(document, kernel, bindings)
        ahead = producers_graph(graph, node)
        if ahead is not None and kernel.formed:
            # The stored body names the buffers as the parent it was first cut from did; one label is one buffer.
            stored = kernel.op()
            read, reads = tile.canonical_buffers(), stored.canonical_buffers()
            if tile.identity_key(with_io=True) != kernel.exact_identity:
                labels = dict(zip(kernel.key.labels, reads, strict=True))
                reads = [labels[label] for label in KernelKey.of(tile).labels]
            for made, name in zip(read, reads, strict=True):
                if made != name and ahead.buffer(made) is not None:
                    ahead.rename_buffer(made, name)
    except ValueError as exc:
        logger.warning("%s: its inputs are drawn at random (%s)", _label(kernel), exc)
        return None
    return ahead


def _replayed(document: GoldenFile, kernel: Kernel, bindings: Mapping[str, int]) -> tuple[Graph, str, TileOp]:
    """The program of the recorded decisions that made the piece ``kernel``, its node there and its tile as it was
    minted. The fresh piece may be another spelling of the stored one: one key is one kernel."""
    path = document.path_to(kernel.ref)
    if not path:
        raise ValueError(f"kernel {_label(kernel)} has no recorded route to its derived body")
    root = document.kernel(path[0].parent)
    ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name)
    minted: dict[str, TileOp] = {}
    graph, taken = _replay(root, path, ctx, document=document, bindings=bindings, minted=minted)
    fresh = None
    if graph is not None and len(taken) == len(path) and all(same for _, same, _ in taken):
        route, _, children = taken[-1]
        fresh = children[route.children.index(kernel.ref)]
    if fresh is None or not (
        fresh.exact_identity == kernel.exact_identity or (kernel.key.key is not None and fresh.key.text == kernel.key.text)
    ):
        raise ValueError(f"kernel {_label(kernel)} has a stale recorded route")
    matches = [
        node.id
        for node in graph.nodes.values()
        if isinstance(node.op, TileOp) and node.op.with_io(graph, node).identity_key(with_io=True) == fresh.exact_identity
    ]
    if not matches:
        raise ValueError(f"kernel {_label(kernel)} is not in the program of its recorded route")
    return graph, matches[0], minted[fresh.exact_identity]  # two pieces of one identity are one kernel on other inputs


def _replay(
    root: Kernel,
    path: list[RoutingRow],
    ctx: Context,
    *,
    document: GoldenFile | None,
    bindings: Mapping[str, int] | None = None,
    minted: dict[str, TileOp] | None = None,
) -> tuple[Graph | None, list[tuple[RoutingRow, bool, list[Kernel]]]]:
    """The shared recorded-route replay, keeping both its live graph and the definitions a restamp consumes."""
    ref_of: dict[str, int] = {root.exact_identity: path[0].parent}  # a fresh kernel's identity -> its ``ref`` in the file
    by_parent = {route.parent: route for route in path}
    # A layout is taken on the kernel its route names: a kernel the path splits first is split as it was recorded, and
    # only a piece of it may read the weight another way. A kernel the path says nothing about reads the weight the way
    # the recorded one does, as serving and the bench walk compile a program whose family settled it.
    layouts = {key: value for route in path for key, value in route.arm.items() if family_of(key) == "LAYOUT"}
    out: list[tuple[RoutingRow, bool, list[Kernel]]] = []

    def decide(fp):
        if fp.structural and isinstance(fp.root_op, TileOp):
            route = by_parent.get(ref_of.get(fp.root_op.identity_key(with_io=True)))
            if route is not None:
                arm = spelled_arm(fp, route.arm)
                if arm is not None:
                    return arm[0]
                # The fresh parent does not offer the stored decision: the restamp drops it, and nothing under it
                # is worth building — the first leaf would leave every piece open, a fork tree of arms deep.
                raise _NotTaken(route)
            if layouts and _structural_domain(fp.options) == ("LAYOUT",) and (arm := spelled_arm(fp, layouts)) is not None:
                return arm[0]
        return next(fp.leaves())

    def on_routing(parent, arm, pieces, _ids) -> None:
        route = by_parent.get(ref_of.get(parent.identity_key(with_io=True)))
        if route is None:
            return
        if minted is not None:
            minted.update((piece.identity_key(with_io=True), piece) for piece in pieces)
        kernels = [definition(piece) for piece in pieces]
        taken = {str(k): str(v) for k, v in arm.items()} == {str(k): str(v) for k, v in route.arm.items()}
        same = taken and len(kernels) == len(route.children)
        if same:
            if document is not None:
                kernels = _paired([document.kernel(ref) for ref in route.children], kernels, frozenset(root.loop_ir["inputs"]))
            for ref, kernel in zip(route.children, kernels, strict=True):
                ref_of[kernel.exact_identity] = ref
        elif taken and document is not None:  # the pieces that stand as they are stored keep the decisions on them
            ref_of.update((_identity(document.kernel(ref)), ref) for ref in route.children)
        out.append((route, same, kernels if taken else []))

    pipeline = Pipeline.build(CUT_PASSES).with_strategies(KernelInventory(on_routing=on_routing))
    graph = None
    with unpinned_decisions(), settled_layouts({}):
        program = (
            document.executable(root, bindings or {}) if document is not None and (layouts or bindings is not None) else root.program({})
        )
        try:
            graph, _ = Run(pipeline=pipeline, ctx=ctx).resolve(program, decide)
        except (_NotTaken, ValueError):
            pass  # the refused route and everything under it stay out of the output: not taken. A stored spelling
            # that now names seams the cut cannot build together is refused the same way.
    return graph, out


class _NotTaken(Exception):
    """A stored decision the fresh parent's fork does not offer; the replay stops at it."""

    def __init__(self, route: RoutingRow) -> None:
        super().__init__(f"{route.parent} {route.arm}")
        self.route = route


@dataclass
class Report:
    kernels: int = 0
    rekeyed: list[str] = field(default_factory=list)
    #: The kernels that kept their identity and took the body a fresh lowering writes in place of the stored one.
    rewritten: list[str] = field(default_factory=list)
    dropped_kernels: list[str] = field(default_factory=list)
    #: The programs the compiler refuses to lower, whose kernels stand as the file holds them, and why.
    refused: list[str] = field(default_factory=list)
    #: The kernels the fresh lowering of a program writes that the file did not hold, now its targets.
    added: list[str] = field(default_factory=list)
    dropped_routes: list[str] = field(default_factory=list)
    respelled: list[str] = field(default_factory=list)
    repointed: list[str] = field(default_factory=list)
    demoted: list[str] = field(default_factory=list)
    filled_latencies: list[str] = field(default_factory=list)
    cleared_latencies: list[str] = field(default_factory=list)
    dropped_rows: list[str] = field(default_factory=list)
    respelled_rows: list[str] = field(default_factory=list)
    dropped_keys: list[str] = field(default_factory=list)
    #: The row keys no knob declares, which a restamp drops: they decide nothing.
    retired_keys: list[str] = field(default_factory=list)
    #: For each row of the restamped file, the position of the row of the file it was restamped from.
    sources: list[int] = field(default_factory=list)
    #: Every surviving kernel's ref in the file restamped from, to the ref it is stored under.
    stored_as: dict[int, int] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return any(
            (
                self.rekeyed,
                self.rewritten,
                self.dropped_kernels,
                self.refused,
                self.added,
                self.dropped_routes,
                self.respelled,
                self.repointed,
                self.demoted,
                self.filled_latencies,
                self.cleared_latencies,
                self.dropped_rows,
                self.respelled_rows,
                self.dropped_keys,
                self.retired_keys,
            )
        )

    def lines(self) -> list[str]:
        out = [
            f"{len(self.rekeyed)} of {self.kernels} kernels re-keyed, {len(self.dropped_kernels)} dropped, "
            f"{len(self.added)} added, {len(self.dropped_routes)} decisions dropped, {len(self.demoted)} measured rows demoted"
        ]
        out.extend(f"kept as stored, the compiler refuses {reason}" for reason in self.refused)
        out.extend(f"re-keyed {name}" for name in self.rekeyed)
        out.extend(f"re-wrote the body of {name}" for name in self.rewritten)
        out.extend(f"re-pointed {name}" for name in self.repointed)
        out.extend(f"dropped kernel {reason}" for reason in self.dropped_kernels)
        out.extend(f"added kernel {reason}" for reason in self.added)
        out.extend(f"dropped decision {reason}" for reason in self.dropped_routes)
        out.extend(f"re-spelled seam {change}" for change in self.respelled)
        out.extend(f"demoted to a proposal {name}" for name in self.demoted)
        out.extend(f"filled the kernel set of the whole-target latency {name}" for name in self.filled_latencies)
        out.extend(f"cleared whole-target latency {reason}" for reason in self.cleared_latencies)
        out.extend(f"dropped row {reason}" for reason in self.dropped_rows)
        out.extend(f"re-spelled row {change}" for change in self.respelled_rows)
        out.extend(f"dropped key {reason}" for reason in self.dropped_keys)
        if self.retired_keys:
            out.append(f"dropped {len(self.retired_keys)} keys no knob declares, first {self.retired_keys[0]}")
        return out


class _Known(dict):
    """What the pure steps of a restamp gave, by what each was asked: a step asked again gives it again. The programs of
    a file are restamped apart to fill one (:func:`_ahead`), and the restamp of the file then runs over it as it would
    alone: a step the programs did not ask is taken, so what is known decides the time and never the outcome."""

    def of(self, key: tuple, step: Callable[[], object]):
        if key not in self:
            self[key] = step()
        return self[key]

    def minted(self, root: Kernel, path: list[RoutingRow], ctx: Context, document: GoldenFile, tiles) -> list:
        """:func:`mint` with ``minted=tiles``."""

        def step() -> tuple:
            found: dict[str, TileOp] = {}
            taken = mint(root, path, ctx, document=document, minted=found)
            return [(next(at for at, step in enumerate(path) if step is route), same, kernels) for route, same, kernels in taken], found

        taken, found = self.of(("mint", root.ref, root.exact_identity, _spelled(path)), step)
        tiles.update(found)
        return [(path[at], same, kernels) for at, same, kernels in taken]


#: The file a worker of :func:`_ahead` restamps a program of.
_DOCUMENT: GoldenFile | None = None


def _begin(document: GoldenFile) -> None:
    global _DOCUMENT  # noqa: PLW0603 — one file a worker, sent once
    _DOCUMENT = document
    config.set_workers(1)


def _program(index: int) -> tuple[int, bytes]:
    known = _Known()
    with suppress(Exception):  # the restamp of the file takes the step again and raises at its place
        restamp(_DOCUMENT, traced=index, known=known)
    return index, pickle.dumps(known)


def _ahead(document: GoldenFile, jobs: int) -> _Known:
    """What restamps of the programs of ``document`` one by one ask, on ``jobs`` processes, the largest program first. A
    process keeps one object for each subroutine content, spelled as it first met it, so the names inside a kernel follow
    what the process lowered before: each program has a process of its own, and what they give is read in the order of the
    file, so the outcome follows neither ``jobs`` nor which program ends first."""
    document.identities()  # each worker reads every kernel's identity, so they are computed once and sent with the file
    programs = sorted(range(len(document.programs)), key=lambda index: -len(document.programs[index]["nodes"]))
    server = get_context("forkserver")
    server.set_forkserver_preload([__name__])
    with server.Pool(min(jobs, len(programs)), initializer=_begin, initargs=(document,), maxtasksperchild=1) as workers:
        found = dict(workers.imap_unordered(_program, programs))
    known = _Known()
    for index in range(len(programs)):
        known.update(pickle.loads(found.pop(index)))
    return known


def restamp(
    document: GoldenFile,
    *,
    traced: int | None = None,
    jobs: int | None = None,
    known: _Known | None = None,
    sites: Mapping[int, list[dict[str, str]]] = MappingProxyType({}),
) -> tuple[GoldenFile, Report]:
    """The golden rewritten onto the fresh lowering of its programs — of traced program ``traced`` alone when
    given — and what that decided. Kernels outside the selected programs carry through unchanged, and so does a
    whole-target latency none of whose kernels is in scope. A kernel no program of the file reaches has no fresh
    lowering: a restamp of the whole file stores it as a loop op reads it, and the kernels of a program the compiler
    refuses the same way, which the report names. A file no row survives in comes back with
    no rows: deleting it or re-recording it on the card is a decision, not a restamp.

    A latency written before it named its kernel set (:attr:`Latency.kernels` empty) is filled here, once, with the
    kernels the file's decisions reach from the row's target — the set a restamp swept before the field existed —
    and is exact from then on. That fill is the one migration of files written before the field.

    With ``jobs`` each program is lowered and its decisions taken again in a process of its own, that many side by side,
    and the outcome is the same to the byte on any number (:func:`_ahead`). Without, all of it runs in this process, and
    the names inside a kernel can follow what the process lowered before.

    ``sites`` says what the schedule keys of a row's kernel named in the tree the row was written in (:func:`site_terms`),
    by the row's position in the file."""
    if known is None:
        known = _Known() if jobs is None or traced is not None else _ahead(document, jobs)
    ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name or None)
    report = Report()
    targets = [kernel for kernel in document.targets() if traced is None or kernel.traced == traced]
    groups: dict[tuple, list[Kernel]] = {}
    for kernel in targets:
        groups.setdefault((kernel.traced, tuple(sorted(kernel.bindings.items()))), []).append(kernel)
    # A program the file holds no target of is lowered all the same, at the sizes it was traced at.
    for index in range(len(document.programs)) if traced is None else [traced]:
        if not any(key[0] == index for key in groups):
            groups[(index, ())] = []
    lowerings: dict[tuple, tuple] = {}
    for index, bindings in groups:

        def lower(index=index, bindings=bindings) -> tuple[dict | None, dict | str]:
            origins: dict[frozenset[str], tuple[str, ...]] = {}
            try:
                return lift_targets(specialize_program(document.program(index), dict(bindings)), ctx, origins=origins), origins
            except UnfusableStmt as refused:
                return None, str(refused)

        lifted, origins = known.of(("lift", index, bindings), lower)
        if lifted is not None:
            lowerings[index, bindings] = lifted, origins
        elif traced is not None:
            raise UnfusableStmt(origins)
        else:  # no fresh lowering stands for its kernels: the file keeps them as it does every kernel out of scope
            report.refused.append(f"program {index}{f' at {dict(bindings)}' if bindings else ''}: {origins}")
    targets = [kernel for key in lowerings for kernel in groups[key]]
    # A target is its program's kernel, whatever cut of another program stores a piece as the same kernel: it is
    # lowered from its own program, in scope or not, and a decision on it replays from it.
    others = {kernel.ref for kernel in document.targets()} - {kernel.ref for kernel in targets}
    scope = set().union(*(document.kernel_set(kernel.ref) for kernel in targets)) - others
    # A piece two programs' kernel sets share (one kernel by identity) is reached here through a route of a program
    # in scope, never through the other program's route, whose target this restamp does not lower.
    reached: dict[int, RoutingRow] = {}
    for route in document.routing:
        if route.parent in scope:
            for child in route.children:
                if document.kernel(child).traced is None:
                    reached.setdefault(child, route)

    fresh: dict[int, Kernel | None] = {}  # a kernel's ref -> the kernel as the fresh lowering has it, None if dropped
    gone: dict[int, str] = {}  # a dropped kernel's ref -> what the first decision or program that lost it says
    added: list[Kernel] = []  # pieces the fresh lowering mints that the file holds under no ref
    tiles: dict[str, TileOp] = {}  # a fresh kernel's exact identity -> the tile the lowering built it as

    def entry(kernel: Kernel) -> int:
        """The ref of the kernel of ``kernel``'s identity: a fresh one, a stored one out of scope, or ``kernel`` stored anew."""
        identity = kernel.exact_identity
        for ref, candidate in fresh.items():
            if candidate is not None and candidate.exact_identity == identity:
                return ref
        for stored in (*added, *document.kernels):
            if stored.ref not in scope and _written_shapes(stored) == kernel.written_shapes and _identity(stored) == identity:
                return stored.ref
        ref = max(stored.ref for stored in (*document.kernels, *added)) + 1
        added.append(kernel.with_ref(ref))
        return ref

    report.kernels = len(scope)

    unheld: list[Kernel] = []  # fresh targets that stand in for what the file lost
    for (index, bindings), (lifted, origins) in lowerings.items():
        kernels = groups[index, bindings]
        stood_for, split = set(), set()
        writes = {kernel.ref: wire_writes(kernel.loop_ir) for kernel in kernels}
        stands = {kernel.ref: next((outputs for outputs in lifted if writes[kernel.ref] <= outputs), None) for kernel in kernels}
        # The lowering names the buffer a recurrence is stored in after the recurrence, so a kernel can come back as it
        # was under another name: a target no fresh kernel writes the outputs of stands for the fresh kernel of its
        # own identity that no other target stands for.
        for kernel in kernels:
            if stands[kernel.ref] is None and (identity := _identity(kernel)) is not None:
                stands[kernel.ref] = next(
                    (
                        outputs
                        for outputs, tile in lifted.items()
                        if outputs not in stands.values() and tile.identity_key(with_io=True) == identity
                    ),
                    None,
                )
        for kernel in kernels:
            outputs = stands[kernel.ref]
            if outputs is None:
                fresh[kernel.ref] = None
                split |= writes[kernel.ref]
                gone[kernel.ref] = "no fresh kernel writes its outputs"
                report.dropped_kernels.append(f"{_label(kernel)}: {gone[kernel.ref]}")
                continue
            if writes[kernel.ref] < outputs:  # the fresh kernel writes more: it computes other ops of the program too
                kernel = replace(kernel, origins=origins.get(outputs, ()))
            tile = lifted[outputs]
            stood_for.add(outputs)
            fresh[kernel.ref] = _rekeyed(kernel, definition(tile), report)
            tiles[tile.identity_key(with_io=True)] = tile
        # A program no stored target stands in takes every fresh kernel; a target the lowering split, the ones that
        # write its outputs. A program holding some of its kernels on purpose (a realization case) keeps just those.
        for outputs, tile in lifted.items():
            if outputs not in stood_for and (not stood_for or outputs & split):
                unheld.append(definition(tile, traced=index, origins=origins.get(outputs, ()), bindings=dict(bindings)))
                tiles[tile.identity_key(with_io=True)] = tile

    carried = others | {child for route in document.routing if route.parent not in scope for child in route.children}
    routing: list[RoutingRow | None] = list(document.routing)
    # A stored piece's ref -> (decision index, position, fresh body) for each decision that mints it.
    minted: dict[int, list[tuple[int, int, Kernel]]] = {}
    depth = _depths(document.routing, scope)
    shared = _shared(document)

    def settle(child: int) -> None:
        """Give the stored piece ``child`` its fresh kernel once every decision in scope that mints it was taken again.
        The decisions minting the stored kernel keep the ``ref`` and its rows, whatever order the file lists them in;
        when none does and no decision out of scope keeps the stored kernel, the decisions replayed first keep it,
        re-keyed. Every other decision is re-pointed to the kernel of the identity it mints."""
        taken_by = minted.get(child)
        if not taken_by:
            return
        stored = document.kernel(child)
        identities = {kernel.exact_identity for _, _, kernel in taken_by}
        keep = _identity(stored) if fresh.get(child) is None else fresh[child].exact_identity  # a target's is its own
        if keep not in identities and fresh.get(child) is None:
            keep = None if child in carried else taken_by[0][2].exact_identity
        for index, position, kernel in taken_by:
            if kernel.exact_identity == keep:
                if child not in fresh or fresh[child] is None:
                    fresh[child] = _rekeyed(stored, kernel, report)
                    # Decisions on the piece replay along a path that mints it, through the arm the restamp took.
                    reached[child] = replace(document.routing[index], arm=routing[index].arm)
                else:
                    also.setdefault(child, []).append(replace(document.routing[index], arm=routing[index].arm))
                continue
            route = routing[index]
            ref = entry(kernel)
            routing[index] = replace(route, children=tuple(ref if at == position else old for at, old in enumerate(route.children)))
            report.repointed.append(
                f"{_label(document.kernel(route.parent))} {_label(stored)} -> {kernel.name}: this decision mints another kernel now"
            )

    # Decisions are taken again by depth, so every decision that mints a piece is taken before the piece is settled
    # and before any decision on it.
    # The outcome of each path a decision was replayed along.
    replays: dict[tuple, tuple[bool, list[Kernel]]] = {}
    # The other decisions that mint a piece as the same kernel. Two projections of one shape are one kernel reading
    # another weight at each place, and a layout decision names the weight, so it is taken where its weight is read.
    also: dict[int, list[RoutingRow]] = {}

    def replay(path: list[RoutingRow]) -> tuple[bool, list[Kernel]]:
        if (key := _spelled(path)) not in replays:
            # One replay down the plain decisions below this one takes each of them as its own replay would.
            extended = [*path, *_plain_descent(document.routing, path[-1], scope)]
            for old, taken, pieces in known.minted(fresh[path[0].parent], extended, ctx, document, tiles):
                at = next(at for at, step in enumerate(extended) if step is old)
                replays[_spelled(extended[: at + 1])] = (taken, pieces)
            replays.setdefault(key, (False, []))
        return replays[key]

    def respell(root: Kernel, path: list[RoutingRow], parent: Kernel) -> tuple | str | None:
        def step() -> tuple:
            found: dict[str, TileOp] = {}
            return _respelled(document, root, path, parent, ChainMap(found, tiles), ctx), found

        answer, found = known.of(("respell", root.ref, root.exact_identity, parent.exact_identity, _spelled(path)), step)
        tiles.update(found)
        return answer

    for level in sorted({depth[route.parent] for route in document.routing if route.parent in scope}):
        for index, route in enumerate(document.routing):
            if route.parent not in scope or depth[route.parent] != level:
                continue
            path = [*_path_in(reached, route.parent), route]
            if any(fresh.get(step.parent) is None for step in path):
                routing[index] = None
                why = next(gone.get(step.parent, "no decision mints it") for step in path if fresh.get(step.parent) is None)
                report.dropped_routes.append(f"{_label(document.kernel(route.parent))} {route.arm}: its parent is gone, since {why}")
                for child in route.children:
                    fresh.setdefault(child, None)
                    gone.setdefault(child, why)
                continue
            elsewhere = ([*_path_in(reached, via.parent), via, route] for via in also.get(route.parent, ()))
            path = next((other for other in elsewhere if not replay(path)[0] and replay(other)[0]), path)
            same, kernels = replay(path)
            root = fresh[path[0].parent]
            # A seam a re-keyed parent still offers can name another sibling now (a chain of single cuts peeling the
            # projections off one kernel, in another order), so a spelling whose pieces are neither the stored ones
            # nor read and write as they do is re-spelled like a lost one. So is one whose parent kept its identity
            # while its pieces did not, in kind or in number: a cut of one kernel at one seam mints one set of pieces,
            # so the name moved. Where no cut mints the stored pieces, the cut itself builds others now: under one exact
            # identity a name is of one value, so the decision is the one it was.
            stored = [document.kernel(ref) for ref in route.children]
            wanted = Counter(_identity(kernel) or "" for kernel in stored)
            misnamed = same and not _stands_for(stored, kernels, frozenset(root.loop_ir["inputs"]), shared)
            moved = (
                bool(kernels)
                and _identity(document.kernel(route.parent)) == fresh[route.parent].exact_identity
                and Counter(kernel.exact_identity for kernel in kernels) != wanted
            )
            found = respell(root, path, fresh[route.parent]) if not same or misnamed or moved else None
            found, unfound = (None, found) if isinstance(found, str) else (found, None)
            if found and moved and not misnamed and Counter(kernel.exact_identity for kernel in found[1]) != wanted:
                found = None  # no cut of the parent mints the stored pieces: the stored spelling stands
            if found:
                respelled, kernels = found
                report.respelled.append(f"{_label(document.kernel(route.parent))} {dict(route.arm)} -> {dict(respelled.arm)}")
                routing[index] = respelled
                reached.update({child: respelled for child, via in reached.items() if via is route})
                same = True
            if not same and not moved:
                routing[index] = None
                why = unfound or _untaken(document, route, tiles.get(fresh[route.parent].exact_identity))
                report.dropped_routes.append(f"{_label(document.kernel(route.parent))} {route.arm}: {why}")
                for child in route.children:
                    fresh.setdefault(child, None)
                    gone.setdefault(child, why)
                continue
            children = route.children
            if not same:
                # Another number of pieces: one that stands as it is stored keeps its ref, and with it its rows and the
                # decisions on it. Every other fresh piece is stored anew, with no row, and the stored ones go.
                held = {_identity(kernel): kernel.ref for kernel in stored}
                children = tuple(held[kernel.exact_identity] if kernel.exact_identity in held else entry(kernel) for kernel in kernels)
                routing[index] = replace(route, children=children)
                stand = sum(ref in route.children for ref in children)
                counts = f"{len(children)} pieces now, {len(stored)} before, {stand} stand"
                report.repointed.append(f"{_label(document.kernel(route.parent))} {dict(route.arm)}: {counts}")
            for position, (child, kernel) in enumerate(zip(children, kernels, strict=True)):
                if child in route.children:
                    minted.setdefault(child, []).append((index, position, kernel))
        for child in [ref for ref, at in depth.items() if at == level + 1]:
            settle(child)

    # Two stored kernels the fresh lowering makes one are stored once, under the first's ref. A piece in scope that
    # no decision in scope mints any more is dropped, unless a decision out of scope still reaches it.
    kernels: list[Kernel] = []
    stored_as: dict[int, int] = {}  # every surviving kernel's ref -> the ref it is stored under
    by_identity: dict[str, Kernel] = {}
    # A restamp of one program lifts, of the other programs' kernels, only those a kernel of its own can be the same as.
    near = {kernel.written_shapes for kernel in (*fresh.values(), *added, *unheld) if kernel is not None}
    for kernel in (*document.kernels, *added):
        if kernel.ref not in scope or (kernel.ref not in fresh and kernel.ref in carried):
            # No fresh lowering stands for it. A restamp of the file stores it as it reads; one of a program leaves
            # the other programs' kernels as they are.
            rekeyed = _settled(kernel, report) if traced is None else kernel
        else:
            rekeyed = fresh.get(kernel.ref)
        if rekeyed is None:  # dropped, or a piece no decision of the file reaches
            continue
        identity = _identity(rekeyed) if traced is None or _written_shapes(rekeyed) in near else None
        if identity is not None and identity in by_identity:
            stored_as[kernel.ref] = by_identity[identity].ref
            report.dropped_kernels.append(f"{_label(kernel)}: the fresh lowering makes it the kernel {by_identity[identity].name}")
            continue
        if identity is not None:
            by_identity[identity] = rekeyed
        stored_as[kernel.ref] = kernel.ref
        kernels.append(rekeyed)
    # A kernel the fresh lowering of a program writes and no stored kernel is: the file takes it as the program's
    # target. It has no row: no stored kernel stands for it, so no schedule of the file is one of its own.
    for kernel in unheld:
        if kernel.exact_identity not in by_identity:
            kernel = kernel.with_ref(max((stored.ref for stored in (*document.kernels, *added, *kernels)), default=-1) + 1)
            by_identity[kernel.exact_identity] = kernel
            kernels.append(kernel)
            report.added.append(f"{kernel.name}: program {kernel.traced} writes it")

    kept: list[RoutingRow] = []
    for route in routing:
        if route is None:
            continue
        if any(ref not in stored_as for ref in (route.parent, *route.children)):
            report.dropped_routes.append(f"{_label(document.kernel(route.parent))} {route.arm}: a piece is gone")
            continue
        route = replace(route, parent=stored_as[route.parent], children=tuple(stored_as[child] for child in route.children))
        if route.parent in scope and any(other.parent == route.parent and other.arm == route.arm for other in kept):
            # Two stored decisions the fresh lowering spells as one (two old seams that are one subroutine now).
            report.dropped_routes.append(f"{_label(document.kernel(route.parent))} {route.arm}: the file holds this decision already")
            continue
        kept.append(route)

    def stale(ref: int) -> str | None:
        """Why the stored kernel ``ref`` is no longer what a compile builds: gone, or re-keyed; ``None`` when it is."""
        if ref not in stored_as:
            return f"{_label(document.kernel(ref))} is gone"
        moved = fresh.get(ref) is not None and fresh[ref].exact_identity != _identity(document.kernel(ref))
        return f"{_label(document.kernel(ref))} was re-keyed" if moved else None

    lifts: dict[tuple, TileOp | None] = {}

    def tile_of(ref: int, bindings: dict) -> TileOp | None:
        """The tile of the surviving kernel ``ref`` at ``bindings``: the one this restamp built it as, or, for a kernel
        it carries unchanged, the stored body lifted at the row's sizes. ``None`` where the kernel is neither."""
        key = (ref, tuple(sorted(bindings.items())))
        if key not in lifts:
            kernel = next(kernel for kernel in kernels if kernel.ref == ref)
            tile = tiles.get(_identity(kernel) or "")
            if tile is None and kernel.formed:
                try:
                    tile = kernel.op(bindings)
                except Exception:  # noqa: BLE001 — a body the compiler stopped taking back keeps its rows as they are
                    tile = None
            lifts[key] = tile if isinstance(tile, TileOp) else None
        return lifts[key]

    def offers(tile: TileOp, bindings: dict) -> dict[str, tuple[str, ...]]:
        return known.of(("offers", tile.identity_key(with_io=True), tuple(sorted(bindings.items()))), lambda: _offers(tile, ctx))

    codecs: dict[tuple, ClassicScheduleCodec | None] = {}

    def canonical(ref: int, knobs: dict, bindings: dict) -> dict:
        """``knobs`` with its classic schedule spelled as the offer spells the kernel it builds on ``ref`` at
        ``bindings`` (:meth:`ClassicScheduleCodec.canonical`): on the tile this restamp built the kernel as, or, for a
        kernel it carries unchanged, on the stored body lifted at the row's sizes. Unchanged where the kernel is
        neither, or a complete row does not decode (``golden realize`` names such a row)."""
        key = (ref, tuple(sorted(bindings.items())), tuple(sorted((k, str(v)) for k, v in knobs.items() if k.startswith("STAGE"))))
        if key not in codecs:
            tile = tile_of(ref, bindings)
            walked = () if tile is None else tuple(term for term, _ in kernel_offers(tile, ctx))
            terms = pinned_terms(walked, {k: str(v) for k, v in knobs.items()})
            codecs[key] = ClassicScheduleCodec(ClassicScheduleContext(terms[0].tile, ctx), offers(tile, bindings)) if terms else None
        codec = codecs[key]
        if codec is None:
            return knobs
        try:
            spelled = codec.canonical({key: str(knobs[key]) for key in codec.keys() if key in knobs})
        except ValueError:
            return knobs
        return {key: spelled.get(key, value) for key, value in knobs.items()}

    # The carried kernels that are ones this restamp built a tile of.
    shapes = {definition(tile).written_shapes for tile in tiles.values()} if traced is not None else ()
    built = {kernel.ref for kernel in kernels if _written_shapes(kernel) in shapes and _identity(kernel) in tiles}
    standing = {kernel.ref: kernel for kernel in kernels}
    rows: list[Row] = []
    report.stored_as = stored_as
    for source, row in enumerate(document.rows):
        if row.kernel not in stored_as:
            report.dropped_rows.append(f"{row.name}: its kernel is gone, since {gone.get(row.kernel, 'no decision mints it')}")
            continue
        # A key no knob declares decides nothing: dropped from every row, the measurement kept.
        retired = [key for key in row.knobs or {} if knob_of(family_of(key)) is None]
        report.retired_keys.extend(f"{row.name} {key}" for key in retired)
        knobs = None if row.knobs is None else {key: value for key, value in row.knobs.items() if key not in retired}
        # Where two kernels of the file are one now, the row names its sizes as that one does too.
        sizes = standing[stored_as[row.kernel]].sizes_beside(document.kernel(row.kernel), row.bindings)
        fresh_row = replace(row, kernel=stored_as[row.kernel], bindings=sizes, knobs=knobs)
        # The keys of a kernel this restamp built, and of one it carries where the rows it carries are spelled too.
        spelled_here = row.kernel in scope or traced is None or fresh_row.kernel in built
        tile = tile_of(fresh_row.kernel, fresh_row.bindings) if fresh_row.knobs and spelled_here else None
        offered = None if tile is None else offers(tile, fresh_row.bindings)
        changed = False

        def respell(moved: dict[str, str], dropped: list[str], row=row) -> None:
            nonlocal changed, fresh_row
            changed |= bool(dropped) or any(old != new for old, new in moved.items())
            report.respelled_rows.extend(f"{row.name} {old} -> {new}" for old, new in moved.items() if old != new)
            report.dropped_keys.extend(f"{row.name}: {key} names no site of {_label(document.kernel(row.kernel))}" for key in dropped)
            fresh_row = replace(fresh_row, knobs={moved[key]: value for key, value in fresh_row.knobs.items() if key not in dropped})

        if offered is not None:
            if before := sites.get(source):
                asked = "sites", tile.identity_key(with_io=True), tuple(sorted(fresh_row.bindings.items()))
                respell(*_followed_sites(fresh_row.knobs, before, known.of(asked, lambda tile=tile: site_terms(tile, ctx))))
            # A key whose site offers one value spells nothing: a row that spells that value says it by leaving it out.
            report.respelled_rows.extend(
                f"{row.name} {key}={value!r}: its site offers this value alone"
                for key, value in fresh_row.knobs.items()
                if _alone(key, value, offered)
            )
            fresh_row = replace(fresh_row, knobs={key: value for key, value in fresh_row.knobs.items() if not _alone(key, value, offered)})
            respell(*_respelled_keys(fresh_row.knobs, offered))
        if fresh_row.knobs and (row.kernel in scope or traced is None):
            # A value the kernel builder does not read is spelled as the offer spells the kernel it builds, which keeps
            # the measurement: the kernel is the one measured. A whole-file restamp spells the rows of the kernels it
            # carries too; one of a program leaves the others' as they are.
            held = tile_of(fresh_row.kernel, fresh_row.bindings)
            asked = fresh_row.kernel, fresh_row.knobs, fresh_row.bindings
            by = held and (
                "spelled",
                held.identity_key(with_io=True),
                tuple(sorted(fresh_row.bindings.items())),
                knobs_json(fresh_row.knobs),
            )
            spelled = known.of(by, lambda asked=asked: canonical(*asked)) if by else canonical(*asked)
            report.respelled_rows.extend(
                f"{row.name} {key}={fresh_row.knobs[key]!r} -> {value!r}" for key, value in spelled.items() if value != fresh_row.knobs[key]
            )
            fresh_row = replace(fresh_row, knobs=spelled)
        if row.measurements is not None and (stale(row.kernel) is not None or changed):
            fresh_row = replace(fresh_row, measurements=None)
            report.demoted.append(row.name)
        latencies = {}
        for card, latency in (row.latency or {}).items():
            if not latency.kernels:
                path = document.path_to(row.kernel)
                latency = replace(latency, kernels=document.kernel_set(path[0].parent if path else row.kernel))
                report.filled_latencies.append(row.name)
            reasons = [reason for reason in map(stale, latency.kernels) if reason is not None]
            if reasons:
                report.cleared_latencies.append(f"{row.name}: {reasons[0]}")
                continue
            latencies[card] = replace(latency, kernels=tuple(dict.fromkeys(stored_as[ref] for ref in latency.kernels)))
        rows.append(replace(fresh_row, latency=latencies or None))
        report.sources.append(source)
    rows, report.sources = _standing(rows, report, [document.rows[source].measured for source in report.sources])
    out = replace(document, kernels=kernels, routing=kept, rows=rows)
    return out, report


def _standing(rows: list[Row], report: Report, timed: list[bool]) -> tuple[list[Row], list[int]]:
    """``rows`` with one row per measurement key — the kernel, the regime its pins spell and the DB's key
    (:func:`~emmy.compiler.pipeline.search.db.perf_key`) — and the sources of the rows kept. Rows on one key are
    measurements of one kernel; the one kept is the one an import of the file leaves standing
    (``SearchDB.record_perf_row``: the row written last wins, and a proposal is no measurement), and each other is
    named in ``report.dropped_rows``. Of two rows with no measurement now, the one that had one in the file restamped
    (``timed``) stands: :func:`carried` can give it back."""
    keys = [
        None if row.knobs is None else (row.kernel, knobs_json(regime_pins(row.pins)), *perf_key(row.bindings, row.knobs)) for row in rows
    ]
    weight = [(row.measured, had) for row, had in zip(rows, timed, strict=True)]
    standing: dict[tuple, int] = {}
    for index, key in enumerate(keys):
        if key is not None and (key not in standing or weight[index] >= weight[standing[key]]):
            standing[key] = index
    kept = [index for index, key in enumerate(keys) if key is None or standing[key] == index]
    report.dropped_rows.extend(
        f"{rows[index].name}: the schedule of {rows[standing[keys[index]]].name}" for index in range(len(rows)) if index not in kept
    )
    return [rows[index] for index in kept], [report.sources[index] for index in kept]


def carried(
    path: Path, document: GoldenFile, fresh: GoldenFile, report: Report, baseline: Path, *, jobs: int | None = None
) -> tuple[GoldenFile, dict[int, str]]:
    """``fresh``, the restamp of ``document`` (the file at ``path``), with every time decided by the code: a row keeps
    the measurement ``document`` has exactly where its kernel, compiled today under the row's schedule, does the work
    (:func:`~emmy.compiler.pipeline.search.golden.realize.work`) of the PTX ``baseline`` holds for it over the same
    blocks and threads, whether or not the restamp re-keyed the kernel. The identity cannot decide it: two bodies of
    one identity, or of one key, can build kernels of other work, and the time is of the kernel that ran. A row whose
    kernel does other work, or the same over another grid, that no
    longer realizes, or that the baseline holds no code for loses its time. A whole-target latency is kept when every
    kernel it timed still stands and every measured row of those kernels kept its time. A kernel of it with no such row
    has to be as it was stored, unless a decision cuts it: then its pieces run and it does not. The second value says
    why, for each row that lost its time, by its position.
    Writes nothing: the restamped file is compiled from a copy."""
    import tempfile  # noqa: PLC0415

    from emmy.compiler.pipeline.search.golden.realize import _DOCUMENTS, launches, ptx_path, realize, work  # noqa: PLC0415

    timed = {index for index, source in enumerate(report.sources) if document.rows[source].measurements is not None}
    lost: dict[int, str] = {index: "the baseline holds no code for it" for index in timed}
    with tempfile.TemporaryDirectory() as scratch:
        copy = fresh.dump(Path(scratch) / path.name)
        held = {index: before for index in timed if (before := ptx_path(baseline, path, report.sources[index])).exists()}
        realize([copy], jobs=jobs, ptx=Path(scratch), only=held)
        _DOCUMENTS.pop(str(copy), None)
        for index, before in held.items():
            after = ptx_path(Path(scratch), copy, index)
            if not after.exists():
                lost[index] = "the compile does not realize it"
                continue
            was, now = before.read_text(), after.read_text()
            if work(now) != work(was):
                lost[index] = "its kernel does other work"
            elif launches(now) != launches(was):
                lost[index] = "other grid alone"
            else:
                del lost[index]
    same_code: dict[int, bool] = {}  # a fresh kernel's ref -> whether every measured row of it kept its time
    for index in timed:
        ref = fresh.rows[index].kernel
        same_code[ref] = same_code.get(ref, True) and index not in lost
    cut = {route.parent for route in fresh.routing}

    def stands(was: int) -> bool:
        ref = report.stored_as.get(was)
        return ref is not None and same_code.get(ref, ref in cut or fresh.kernel(ref).loop_ir == document.kernel(was).loop_ir)

    rows = []
    for index, row in enumerate(fresh.rows):
        old = document.rows[report.sources[index]]
        if index in timed:
            row = replace(row, measurements=None if index in lost else old.measurements)
        latencies = {}
        for card, latency in (old.latency or {}).items():
            kept = (row.latency or {}).get(card)
            if latency.kernels and all(map(stands, latency.kernels)):
                latencies[card] = replace(latency, kernels=tuple(dict.fromkeys(report.stored_as[ref] for ref in latency.kernels)))
            elif kept is not None and all(same_code.get(ref, True) for ref in kept.kernels):
                latencies[card] = kept
        rows.append(replace(row, latency=latencies or None))
    return replace(fresh, rows=rows), dict(sorted(lost.items()))


def tally(document: GoldenFile, fresh: GoldenFile, report: Report, lost: Mapping[int, str]) -> dict[str, int]:
    """What a restamp of ``document`` to ``fresh`` leaves, counted: its kernels, the measured rows that keep their
    time, become proposals and are dropped, by reason, its decisions the same way, its latencies, and the groups (a
    kernel at one set of sizes in one regime) that hold a measurement; and what the file holds of kernels no program of
    it leads to, which a restamp keeps as they are. ``lost`` is :func:`carried`'s reasons."""

    def groups(file: GoldenFile) -> int:
        return len({(row.kernel, knobs_json(row.bindings), knobs_json(regime_pins(row.pins))) for row in file.rows if row.measured})

    def latencies(file: GoldenFile) -> int:
        return sum(len(row.latency or {}) for row in file.rows)

    before = sum(row.measured for row in document.rows)
    reached = {ref for target in document.targets() for ref in document.kernel_set(target.ref)}
    out = Counter(
        {
            "kernels no program leads to": sum(kernel.ref not in reached for kernel in document.kernels),
            "decisions on them": sum(route.parent not in reached for route in document.routing),
            "measured rows on them": sum(row.measured and row.kernel not in reached for row in document.rows),
            "kernels": len(document.kernels),
            "kernels after": len(fresh.kernels),
            "kernels re-keyed": len(report.rekeyed),
            "programs refused": len(report.refused),
            "rows": len(document.rows),
            "rows after": len(fresh.rows),
            "measured": before,
            "measured kept": sum(row.measured for row in fresh.rows),
            "measured, dropped": before - sum(document.rows[source].measured for source in report.sources),
            "decisions": len(document.routing),
            "decisions kept": len(fresh.routing) - len(report.respelled),
            "decisions respelled": len(report.respelled),
            "groups measured": groups(document),
            "groups measured after": groups(fresh),
            "latencies": latencies(document),
            "latencies kept": latencies(fresh),
        }
    )
    demoted = Counter(lost.values()) if lost else Counter({"its kernel was re-keyed or its keys moved": len(report.demoted)})
    out.update({f"measured, now a proposal: {reason}": count for reason, count in demoted.items() if count})
    for what, reasons in (("rows dropped", report.dropped_rows), ("decisions dropped", report.dropped_routes)):
        out.update(f"{what}: {_reason(reason)}" for reason in reasons)
    return dict(out)


def _reason(line: str) -> str:
    """The reason a report line gives, without what it names."""
    reason = line.rpartition(": ")[2]
    return "another row has its schedule" if reason.startswith("the schedule of ") else reason


#: The most cuts of a parent the restamp realizes to find the one a stored route took.
RESPELL_TRIES = 256


def _respelled(
    document: GoldenFile, root: Kernel, path: list[RoutingRow], parent: Kernel, tiles: dict[str, TileOp], ctx: Context
) -> tuple | str | None:
    """The last route of ``path`` spelled by the seams whose cut mints its stored pieces on the fresh ``parent``, and
    those pieces, their tiles added to ``tiles``; ``None`` when no cut of the parent does, or why the search names none:
    it stopped at its bound, or nothing tells several cuts apart.

    A seam's key is the name of the value it cuts at, and the stored pieces store those values, so the pieces give the
    keys (``arm_of_pieces``), whatever the route calls its seams. That cut is the route where the parent takes it.

    A piece the compiler re-keyed stores another value, and a value of a step has no key. Then the stored pieces,
    whose identities this compiler computes from their stored bodies, say which cuts can be theirs. Each workspace
    they write is one subroutine cut, of that dtype and size; each piece that stores outputs of the parent beside
    another is an output region, of those outputs; a piece that stores both is the two joined. Such cuts are realized,
    :data:`RESPELL_TRIES` at most, and the one whose pieces have the stored identities is the route. Where the change
    also re-keyed a piece, a cut whose pieces :func:`_stands_for` the stored ones stands for the decision; a workspace
    no subroutine stores at the stored dtype any more counts by its size.

    The seams the route still names are tried first, since a name is its value's. Every combination of subroutines is
    tried where :data:`RESPELL_TRIES` allows it. A cut of ten seams has more, so there the subroutines of each workspace
    are found one workspace at a time, the rest as the best cut so far has them: the pieces of a cut mostly stand apart.
    Of the cuts that stand for the decision, the route is the one with the most pieces that read and compute what a
    stored one does (:func:`_content`), and none is where several are that and mint other kernels.

    A route that keeps values mints no piece of them to find it by: the parent itself keeps them. So each value the
    fresh parent can keep and the route does not name is tried in the place of a key the parent no longer offers, a cut
    the route names beside them standing as it is named, and the route whose kernels are the stored ones is the
    decision."""
    route, stopped = path[-1], f"the respell stopped at {RESPELL_TRIES} cuts"
    tile = tiles.get(parent.exact_identity)
    if tile is None or tile.loop is None:
        return None
    stored = [document.kernel(ref) for ref in route.children]
    want = Counter(_identity(kernel) or "" for kernel in stored)
    if "" not in want:
        with suppress(Unnamed):
            candidate, found = replace(route, arm=arm_of_pieces(tile, route.arm, [kernel.lifted for kernel in stored])), {}
            for taken, same, kernels in mint(root, [*path[:-1], candidate], ctx, document=document, minted=found):
                if taken is candidate and same:
                    tiles.update(found)
                    return candidate, kernels
    if "keep" in route.arm.values():
        offered = [seam.spelling for seam in kernel_seams(tile) if "keep" in seam.values]
        named = {key: value for key, value in route.arm.items() if value != "keep" or key in offered}
        free = [key for key in offered if key not in named]
        for tried, chosen in enumerate(combinations(free, len(route.arm) - len(named))):
            if tried == RESPELL_TRIES:
                return stopped
            candidate, found = replace(route, arm={**named, **dict.fromkeys(chosen, "keep")}), {}
            for taken, same, kernels in mint(root, [*path[:-1], candidate], ctx, document=document, minted=found):
                if taken is candidate and same and Counter(kernel.exact_identity for kernel in kernels) == want:
                    tiles.update(found)
                    return candidate, kernels
        return None
    inputs, shared = frozenset(root.loop_ir["inputs"]), _shared(document)
    kept = set(document.kernel(route.parent).loop_ir["outputs"])
    node = Node(id=next(iter(tile.outputs)), op=tile, inputs=list(tile.inputs), outputs=tuple(tile.outputs.values()))
    seams = cuttable_seams(tile)
    stores = {seam: (dtype, _size(shape)) for seam, (dtype, shape) in stored_as(tile, seams).items()}
    sizes = {name: (str(tensor.dtype), _size(tensor.shape)) for name, tensor in tile.outputs.items()}

    # A piece held once for several places has the buffer names of one of them, so a write the parent does not name can
    # be its output all the same. The route stores one workspace per subroutine it cuts: the writes beyond those are
    # outputs, of an output's dtype and size no named write covers where one is, and each such reading is tried.
    named = {half for key in route.arm for half in joined_halves(key)}
    written = [(name, entry) for kernel in stored for name, entry in _written(kernel).items()]
    missing = Counter(sizes.values()) - Counter(entry for name, entry in written if name in kept)
    others = [item for item in written if item[0] not in kept]
    covering = [item for item in others if missing[item[1]]]
    unnamed = max(len(others) - sum(not key.partition("@")[2].startswith("store.") for key in named), 0)
    readings = [
        kept | {name for name, _ in (*picked, *[item for item in others if item not in covering][: unnamed - len(picked)])}
        for picked in combinations(covering, min(unnamed, len(covering), sum(missing.values())))
        if not Counter(entry for _, entry in picked) - missing
    ]
    held = [seam for seam in seams if seam.target is not None]
    content = Counter(map(_content, stored))

    def some(held: list, count: int):
        """Every ``count`` of ``held``, the ones with most seams the route still names first, or all of it where a
        stored cut kept one value in more workspaces than the kernel has subroutines of it: a subroutine is stored
        once, whoever reads it."""
        return sorted(combinations(held, min(count, len(held))), key=lambda picked: -sum(seam.spelling in named for seam in picked))

    def minted(chosen: tuple, joins: tuple) -> tuple[tuple[int, bool, bool, int], frozenset]:
        """How well the pieces of a cut match the stored ones, and the identities of those pieces."""
        try:
            fragment = realize(node, chosen, joins=joins)
            fresh = [definition(piece.op.with_io(fragment, piece)) for piece in fragment.nodes.values() if isinstance(piece.op, TileOp)]
        except (ValueError, AssertionError):
            return (-1, False, False, 0), frozenset()  # a combination the cut cannot build is not the route
        kernels = Counter(kernel.exact_identity for kernel in fresh)
        stands = _stands_for(stored, fresh, inputs, shared), _stands_for(stored, fresh, inputs, shared, sized)
        close = sum((content & Counter(map(_content, fresh))).values())
        return (sum((want & kernels).values()), *stands, close), frozenset(kernels.items())

    def tries(groups):
        """Every cut the stored pieces can be with the subroutines ``groups`` for their workspaces: the output regions
        that cut leaves, and every way the pieces that store outputs beside workspaces take the subroutines of those."""
        cut = tuple(seam for group in groups for seam in group)
        listed = region_seams(tile, tuple(seam.target for seam in cut))
        # Regions of one dtype and size are told apart by name where the stored piece kept the parent's.
        alike = [
            sorted(
                (seam for seam in listed if tuple(sorted(sizes[name] for name in seam.outputs)) == signature),
                key=lambda seam: frozenset(seam.outputs) != names,
            )
            or [None]
            for signature, names, _ in owned
        ]
        for found in product(*alike):
            if len({id(region) for region in found if region is not None}) < sum(region is not None for region in found):
                continue
            alone = [
                seam for seam in listed if any(seam is region and not beside for region, (_, _, beside) in zip(found, owned, strict=True))
            ]
            if len(owned) > 1 and all(region is not None for region in found):
                alone = alone[:-1]  # the last region is the rest: handing every output away mints the same pieces
            taken = [
                [
                    tuple((seam, region) for picked in choice for seam in picked)
                    for choice in product(
                        *(some([seam for seam in cut if stores[seam] == entry], count) for entry, count in Counter(beside).items())
                    )
                ]
                for region, (_, _, beside) in zip(found, owned, strict=True)
                if region is not None and beside
            ]
            for choice in product(*taken):
                joins = tuple(pair for part in choice for pair in part)
                yield tuple(dict.fromkeys((*cut, *alone, *(region for _, region in joins)))), joins

    best: tuple = ((0, False, False, 0), (), ())
    matching: dict[frozenset, tuple] = {}  # every cut that matches as well as the best one, by its pieces
    realized: set = set()
    ran_out = False

    def take(groups) -> bool:
        """Realize the cuts of ``groups`` not realized yet; whether one is the best so far."""
        nonlocal best, matching, ran_out
        better = False
        for chosen, joins in tries(groups):
            if not chosen or (chosen, joins) in realized or best[0][0] == len(stored):
                continue
            if len(realized) == RESPELL_TRIES:
                ran_out = True
                continue
            realized.add((chosen, joins))
            match, pieces = minted(chosen, joins)
            if match > best[0]:
                best, matching, better = (match, chosen, joins), {}, True
            if match == best[0]:
                matching.setdefault(pieces, (chosen, joins))
        return better

    for outputs in readings:
        workspaces: Counter = Counter()  # what the cut subroutines store, by dtype and size
        # Per piece storing the parent's outputs: their dtypes and sizes, their names, the workspaces beside.
        owned: list[tuple[tuple, frozenset[str], tuple]] = []
        for kernel in stored:
            mine = [(name, entry, name in outputs) for name, entry in _written(kernel).items()]
            beside = tuple(entry for _, entry, parents in mine if not parents)
            workspaces.update(beside)
            if any(parents for _, _, parents in mine):
                names = frozenset(name for name, _, parents in mine if parents)
                owned.append((tuple(sorted(entry for _, entry, parents in mine if parents)), names, beside))
        # A workspace no subroutine stores at its dtype is one whose dtype the compiler moved: the subroutines of its size.
        sized = frozenset(entry[1] for entry in workspaces if not any(stores[seam] == entry for seam in held))
        choices = [
            some([seam for seam in held if stores[seam] == entry] or [seam for seam in held if stores[seam][1] == entry[1]], count)
            for entry, count in workspaces.items()
        ]
        if prod(len(options) for options in choices) <= RESPELL_TRIES:
            for groups in product(*choices):
                take(groups)
            continue
        groups = [options[0] for options in choices]
        improved = take(groups) or True
        while improved:
            improved = False
            for at, options in enumerate(choices):
                for option in options:
                    if take(trial := [*groups[:at], option, *groups[at + 1 :]]):
                        groups, improved = trial, True
    (same, alike, sized_alike, _close), chosen, joins = best
    if not chosen or not (same == len(stored) or alike or sized_alike):
        return stopped if ran_out else None

    def spelled(chosen: tuple, joins: tuple) -> dict[str, str]:
        joined = {id(seam) for pair in joins for seam in pair}
        arm = {key: value for key, value in route.arm.items() if family_of(key) != "PLACE"}
        arm.update((seam.spelling, "cut") for seam in chosen if id(seam) not in joined)
        arm.update((joined_spelling(producer, region), "cut") for producer, region in joins)
        return arm

    if len(matching) > 1:
        cuts = " or ".join(str(spelled(*cut)) for cut in matching.values())
        return f"{cuts}: several cuts of the parent give pieces like these, and nothing says which it took"
    candidate = replace(route, arm=spelled(chosen, joins))
    for taken, same, kernels in mint(root, [*path[:-1], candidate], ctx, document=document, minted=tiles):
        if taken is candidate and same:
            return candidate, kernels
    return None


def _untaken(document: GoldenFile, route: RoutingRow, tile: TileOp | None) -> str:
    """Why no decision of the fresh parent ``tile`` stands for ``route``, whose pieces :func:`_respelled` did not find. A
    cut is found by the values its pieces store, never by its name, so a name that moved is no reason. The parent offers
    fewer cuts of a size than the pieces store values of it; or its outputs stand in one region; or it offers cuts as large,
    and none of them gives these pieces, which is the one that can be a fault of the search."""
    if tile is None or tile.loop is None:
        return "the fresh parent is no kernel a cut takes"
    if "keep" in route.arm.values():
        return "the parent keeps no value that leaves this kernel"
    kept = set(document.kernel(route.parent).loop_ir["outputs"])
    written = [(name, size) for ref in route.children for name, (_dtype, size) in _written(document.kernel(ref)).items()]
    stored = Counter(size for name, size in written if name not in kept)
    if not stored:
        return "its outputs stand in one region now" if not region_seams(tile) else "its outputs stand in other regions now"
    seams = [seam for seam in cuttable_seams(tile) if seam.target is not None]
    if stored - Counter(_size(shape) for _dtype, shape in stored_as(tile, seams).values()):
        return "the parent offers no cut of a value of that size now"
    return "the parent offers a cut of that size and none gives these pieces"


def _scoped(key: str) -> bool:
    """Whether ``key`` names a site of a classic schedule family (``TILE@…``, ``REDUCE@…``, ``STAGE@…``)."""
    return "@" in key and family_of(key) in CLASSIC_FAMILIES


def _alone(key: str, value: object, offered: Mapping[str, tuple[str, ...]]) -> bool:
    """Whether a row's ``key`` at ``value`` says nothing a kernel offering ``offered`` does not: its site offers
    ``value`` alone (``unspelled``), or it is a bare key of a family every site of which offers ``value`` alone."""
    if key in offered or _scoped(key):
        return unspelled(offered).get(key) == str(value)
    family = [values for other, values in offered.items() if family_of(other) == family_of(key)]
    return bool(family) and all(values == (str(value),) for values in family)


def _offers(tile: TileOp, ctx) -> dict[str, tuple[str, ...]]:
    """What each schedule key of ``tile``'s kernel offers on ``ctx``'s card, over every term it is offered on."""
    return {key: values for _, each in kernel_offers(tile, ctx) for key, values in each.items()}


def site_terms(tile: TileOp, ctx: Context) -> list[dict[str, str]]:
    """What each schedule key of ``tile`` names, for every term the kernel is offered on: the kind of its site, the length
    of the site's loop and the loads below it, each coordinate by the lengths of the loops in it. It holds no
    position and no name of a loop or a value, so two trees that build one kernel say the same of a site wherever it stands. The key of a
    carried state is the state's content already and is left out."""
    return [_site_term(problem.tile) for problem, _ in kernel_offers(tile, ctx)]


def _site_term(tile) -> dict[str, str]:
    lengths = {axis.name: str(axis.extent) for axis in tile.axes}

    def coordinate(index) -> str:
        return " ".join(sorted(lengths.get(word, word if word.isdigit() else "_") for word in re.findall(r"\w+", str(index))))

    def computes(node_id: int) -> str:
        site = tile.sites[node_id]
        loads = {f"{_CONTENT.sub('', load.input)}[{'; '.join(map(coordinate, load.index))}]" for load in loaded_buffers(site.node)}
        return f"{site_kind(site.node)} {lengths.get(site.axis, '-')} {' '.join(sorted(loads))}"

    nodes = ((classic_node_key(tile, family, site), site) for family in ("TILE", "REDUCE") for site in tile.family_sites[family])
    edges = ((classic_stage_key(tile, edge), edge[0]) for edge in tile.stage_edges)
    return {key: computes(site) for key, site in (*nodes, *edges)}


#: What a buffer's name holds of a kernel's content: the name of a subroutine, and the hash of a buffer of the kernel's own.
_CONTENT = re.compile(r"(?:_[0-9a-f]{10}__)?s_[0-9a-f]{12}|(?<=_)[0-9a-f]{10}(?=__s_|_)")


def _followed_sites(
    knobs: Mapping[str, object], before: list[dict[str, str]], now: list[dict[str, str]]
) -> tuple[dict[str, str], list[str]]:
    """Each key of a row by the key its site has now, and the keys whose name went to another site of the row. ``before``
    and ``now`` are the kernel's :func:`site_terms` in the tree the row was written in and in this one. Sites that compute
    the same are taken in their order; where there are more or fewer of them now, and where none computes that any more,
    the key stands for :func:`_respelled_keys` to place."""
    was = max(before, key=lambda term: sum(key in term for key in knobs))

    def followed(term: dict[str, str]) -> dict[str, str]:
        moved = {}
        for key in knobs:
            if key in was:
                old, new = ([k for k in each if family_of(k) == family_of(key) and each[k] == was[key]] for each in (was, term))
                if len(old) == len(new):
                    moved[key] = new[old.index(key)]
        return moved

    moved = max(map(followed, now), key=len)
    taken = set(moved.values())
    return {key: moved.get(key, key) for key in knobs}, [key for key in knobs if key not in moved and key in taken]


def _respelled_keys(knobs: Mapping[str, object], offered: Collection[str]) -> tuple[dict[str, str], list[str]]:
    """Each key of a row by its spelling on the row's kernel as the fresh lowering built it, and the keys that have
    none. A scoped schedule key the fresh tile no longer offers moves to the one offered key of its
    family and kind (last route segment, :func:`_kind`) one segment away, when no other offered key is as near and no
    key of the row lands there already. A site address is an operand position, so a node the lift forms before it moves
    the address while the site stays, and a subroutine's name is its content's, so a change to how the value is written
    moves the name while the site stays. A site inside another is addressed through it, so it is looked for where the
    outer one moved to. A key the rule cannot map to exactly one site is dropped, never guessed."""
    moved = {key: key for key in knobs}
    dropped: list[str] = []
    taken = {key for key in knobs if not _scoped(key) or key in offered}
    sites: dict[str, str] = {}  # a site that moved -> where to
    for key in sorted(knobs, key=lambda key: len(_segments(key))):
        if not _scoped(key) or key in offered:
            continue
        family, _, site = key.partition("@")
        around = max((old for old in sites if site.startswith((f"{old}.", f"{old}/"))), key=len, default="")
        at = f"{family}@{sites.get(around, '')}{site[len(around) :]}"
        same = [other for other in set(offered) - taken if family_of(other) == family_of(key) and _kind(other) == _kind(key)]
        near = [other for other in same if _distance(at, other) == min(map(lambda each: _distance(at, each), same))]
        if len(near) == 1 and _distance(at, near[0]) <= 1:
            moved[key] = near[0]
            taken.add(near[0])
            sites.setdefault(site, near[0].partition("@")[2])
        else:
            dropped.append(key)
    return moved, dropped


#: A subroutine's name as a route segment spells it: ``s_`` and twelve hex of its content, and the place among
#: subroutines of one content where there are several.
_SUBROUTINE_NAME = re.compile(r"s_[0-9a-f]{12}(_\d+)?")


def _kind(key: str) -> str:
    """The kind of a scoped schedule key's site, its last route segment: a subroutine's name is one kind whatever its
    content, since the content's spelling moves the name and not the site."""
    last = _segments(key)[-1]
    return "s_" if _SUBROUTINE_NAME.fullmatch(last) else last


def _segments(key: str) -> tuple[str, ...]:
    """A scoped schedule key's route, segment by segment."""
    return tuple(key.partition("@")[2].split("/"))


def _distance(key: str, other: str) -> int:
    """How many route segments of ``key`` must change, be added or be removed to spell ``other``."""
    a, b = _segments(key), _segments(other)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def _depths(routing: list[RoutingRow], scope: set[int]) -> dict[int, int]:
    """Each kernel of ``scope`` by its depth: ``0`` for a kernel no decision in scope mints (a target); for a piece,
    one more than the greatest depth among the parents of the decisions in scope that mint it. A decision's pieces
    are cut from its parent, so routing has no cycles; ``seen`` only stops a malformed file from recursing forever,
    and the memoized depths of such a file then depend on visit order."""
    minters: dict[int, list[int]] = {}
    for route in routing:
        if route.parent in scope:
            for child in route.children:
                minters.setdefault(child, []).append(route.parent)
    out: dict[int, int] = {}

    def depth(ref: int, seen: frozenset[int]) -> int:
        if ref not in out:
            parents = [parent for parent in minters.get(ref, []) if parent not in seen]
            out[ref] = 1 + max((depth(parent, seen | {ref}) for parent in parents), default=-1)
        return out[ref]

    for ref in scope:
        depth(ref, frozenset())
    return out


def _spelled(path: list[RoutingRow]) -> tuple:
    """A replay path by value: the same decisions in the same order replay the same way."""
    return tuple((step.parent, knobs_json(step.arm), step.children) for step in path)


def _plain_descent(routing: list[RoutingRow], route: RoutingRow, scope) -> list[RoutingRow]:
    """The decisions straight below ``route``, each on a piece the one above mints, while each one cuts a single seam
    and settles no layout: adding such a decision to a replay changes neither the composed cuts nor the layouts the
    replay compiles under, so the decisions above it replay as they would alone. A nested cut a prior walk recorded
    is such a chain, often dozens deep, and replaying it once instead of once per decision keeps a restamp linear in
    its depth."""
    out: list[RoutingRow] = []
    while (below := next((step for step in routing if step.parent in route.children and step.parent in scope), None)) is not None:
        if len(decided(below.arm)) > 1 or any(family_of(key) == "LAYOUT" for key in below.arm):
            break
        out.append(below)
        route = below
    return out


def _path_in(reached: dict[int, RoutingRow], ref: int) -> list[RoutingRow]:
    """The decisions from a target down to ``ref`` through the routes ``reached`` holds, in order (``path_to`` over
    one program's kernel sets)."""
    path: list[RoutingRow] = []
    seen = {ref}
    while (route := reached.get(ref)) is not None and route.parent not in seen:
        path.insert(0, route)
        ref = route.parent
        seen.add(ref)
    return path


def _paired(stored: list[Kernel], fresh: list[Kernel], inputs: frozenset[str]) -> list[Kernel]:
    """``fresh``, the pieces a decision mints again, in the order of the ``stored`` pieces they stand for. A fresh piece
    of a stored piece's exact identity is that piece; unmatched pieces pair by what they read and write, then by order.
    A piece reads its target's ``inputs`` (weights, activations) under their program names, which no re-key moves,
    and a cut's workspaces under names that do; so the target inputs a piece reads tell two re-keyed siblings of one
    shape apart (a q and a k projection piece), and the dtype and element count of each output it writes come next.
    Pieces that agree on a signature pair in their relative order."""

    def reads(kernel: Kernel) -> frozenset[str]:
        return _loaded(kernel) & inputs

    remaining = dict(enumerate(fresh))
    out: dict[int, Kernel] = {}
    for signature in (_identity, lambda kernel: (reads(kernel), _writes(kernel)), reads, _writes):
        for index, piece in enumerate(stored):
            if index in out:
                continue
            want = signature(piece)
            found = next((at for at, kernel in remaining.items() if signature(kernel) == want), None)
            if found is not None:
                out[index] = remaining.pop(found)
    rest = iter(remaining.values())
    return [out[index] if index in out else next(rest) for index in range(len(stored))]


def _size(dims) -> str:
    """The element count of a shape: the product of its static dims, beside its symbolic ones with no hint (a
    stored kernel keeps the hint its record ran at)."""
    dims = [dim.to_wire() if isinstance(dim, Dim) else dim for dim in dims]
    static = prod(dim for dim in dims if isinstance(dim, int))
    symbolic = sorted(str(dim.get("sym", dim.get("expr"))) for dim in dims if not isinstance(dim, int))
    return " * ".join((str(static), *symbolic))


def _written(kernel: Kernel) -> dict[str, tuple[str, str]]:
    """The dtype and element count of each output ``kernel`` writes, by its name."""
    wire = kernel.loop_ir
    return {
        name: (str(dtype), _size(dims))
        for node in wire["nodes"]
        for name, dtype, dims, *_alias in node["outputs"]
        if name in wire["outputs"]
    }


def _writes(kernel: Kernel) -> tuple:
    """The dtype and element count of each output ``kernel`` writes."""
    return tuple(sorted(_written(kernel).values()))


def _stands_for(stored: list[Kernel], fresh: list[Kernel], inputs: frozenset[str], shared: frozenset[int], moved=frozenset()) -> bool:
    """Whether the pieces ``fresh`` are the ``stored`` ones, one to one. A fresh piece of a stored piece's exact identity
    is that piece; the others read the target's ``inputs`` and write outputs as a stored piece does (:func:`_io`). A
    stored kernel the file holds for several places (``shared``, by ref) has the buffer names of one of them, which say
    nothing of this decision, so it counts by what it writes."""
    io = {id(kernel): _io([kernel], inputs, moved)[0] for kernel in (*stored, *fresh)}
    tests = (
        lambda kernel, piece: piece.exact_identity == _identity(kernel),
        lambda kernel, piece: io[id(piece)] == io[id(kernel)],
        lambda kernel, piece: kernel.ref in shared and io[id(piece)][1] == io[id(kernel)][1],
    )
    left, unmatched = list(fresh), list(stored)
    for test in tests:
        for kernel in list(unmatched):
            if (at := next((at for at, piece in enumerate(left) if test(kernel, piece)), None)) is not None:
                del left[at]
                unmatched.remove(kernel)
    return not left and not unmatched


def _shared(document: GoldenFile) -> frozenset[int]:
    """The kernels the file holds once for several places (pieces of one shape, a program's own target), by ref."""
    places = Counter([*(child for route in document.routing for child in route.children), *(kernel.ref for kernel in document.targets())])
    return frozenset(ref for ref, count in places.items() if count > 1)


def _io(kernels: list[Kernel], inputs: frozenset[str], moved: frozenset[str] = frozenset()) -> list[tuple]:
    """What each of ``kernels`` reads of the target ``inputs`` and writes, as one sortable multiset. A write of a
    size in ``moved`` counts by its size alone: a workspace whose dtype the compiler moved."""
    writes = lambda kernel: {(dtype if size not in moved else "", size) for dtype, size in _writes(kernel)}  # noqa: E731
    return sorted((sorted(_loaded(kernel) & inputs), tuple(sorted(writes(kernel)))) for kernel in kernels)


def _loaded(kernel: Kernel) -> frozenset[str]:
    """The buffers a statement of ``kernel`` loads: a stored piece may declare an input its body no longer reads."""
    nodes = [node for node in kernel.loop_ir["nodes"] if wire_class(node["op"]) is LoopOp]
    return frozenset(name for node in nodes for name in LoopOp.from_wire(node["attrs"], "loop").body.buffers[0])


def _content(kernel: Kernel) -> tuple:
    """What ``kernel`` computes as far as a re-keyed piece still shows it, whatever its buffers are named: the element
    counts of the buffers it writes and loads, the functions it applies and the reductions it folds."""
    loaded = _loaded(kernel)
    reads = sorted(_size(dims) for node in kernel.loop_ir["nodes"] for name, _, dims, *_ in node["outputs"] if name in loaded)
    nodes = [node for node in kernel.loop_ir["nodes"] if wire_class(node["op"]) is LoopOp]
    stmts = [stmt for node in nodes for stmt in written_out(LoopOp.from_wire(node["attrs"], "loop").body).iter()]
    applied = {stmt.value.name for stmt in stmts if isinstance(stmt, Assign) and isinstance(stmt.value, FunctionCallExpression)}
    folded = {stmt.op.name for stmt in stmts if isinstance(stmt, Accum)}
    return tuple(sorted(size for _, size in _writes(kernel))), tuple(reads), frozenset(applied), frozenset(folded)


def _identity(kernel: Kernel) -> str | None:
    """``kernel``'s exact identity, or ``None`` when its stored body no longer lowers to a kernel."""
    try:
        return kernel.exact_identity
    except Exception:  # noqa: BLE001 — a body the compiler stopped taking back is a stale kernel, not an error here
        return None


def _written_shapes(kernel: Kernel) -> tuple | None:
    """``kernel.written_shapes``, or ``None`` when its stored body no longer reads: such a kernel has no identity either."""
    try:
        return kernel.written_shapes
    except Exception:  # noqa: BLE001 — as in :func:`_identity`
        return None


def _label(kernel: Kernel) -> str:
    """``kernel`` as a report names it: its name, or its position's ref when its stored body no longer lowers."""
    identity = _identity(kernel)
    return name_of(identity) if identity is not None else f"kernel #{kernel.ref}"


def _rekeyed(stored: Kernel, fresh: Kernel, report: Report) -> Kernel:
    """``stored`` as the fresh lowering defines it: its entry takes the fresh body, known by the stored ``ref``. One
    the fresh lowering makes another kernel is reported re-keyed. A kernel of the fresh identity stands as it is stored,
    since the lift takes both bodies to one: a piece two programs share is spelled as one of them spells it. So does one
    whose body is the fresh one but for its names: the lift orders operands by the names of their buffers, and the key
    says that the two are one kernel. A body stored in a form its normal form replaces takes the fresh one, and is
    reported re-written."""
    kept, form = fresh.exact_identity == _identity(stored), _form(stored)
    if all(as_read for _, as_read in form) and (kept or (form == _form(fresh) and stored.key.key and fresh.key == stored.key)):
        return stored
    out = replace(stored, loop_ir=fresh.loop_ir, formed=fresh.formed).keyed(fresh.exact_identity)
    if kept:
        report.rewritten.append(out.name)
    else:
        report.rekeyed.append(f"{_label(stored)} -> {out.name}")
    return out


def _settled(kernel: Kernel, report: Report) -> Kernel:
    """``kernel``, which no fresh lowering stands for (one recorded with no program, or a piece of one), stored as a
    loop op reads its body, and reported re-written where that is another body. The body an older compiler stored
    reads as its normal form, which one reading settles."""
    if all(as_read for _, as_read in _form(kernel)):
        return kernel
    nodes = [
        {**node, "attrs": LoopOp.from_wire(node["attrs"], "loop").to_wire()} if wire_class(node["op"]) is LoopOp else node
        for node in kernel.loop_ir["nodes"]
    ]
    report.rewritten.append(_label(kernel))
    return replace(kernel, loop_ir={**kernel.loop_ir, "nodes": nodes})


def _form(kernel: Kernel) -> tuple[tuple[str, bool], ...]:
    """The form of the body ``kernel`` stores, with the subroutines it keeps, and whether the file holds that body as
    a loop op writes it: what two bodies of one kernel that name their buffers apart share (one identity is minted by
    several parents, each spelling the buffers its own way), and two that keep other subroutines, or a body stored
    in a form its normal form replaces, do not."""
    stored = [node["attrs"] for node in kernel.loop_ir["nodes"] if wire_class(node["op"]) is LoopOp]
    formed = [LoopOp.from_wire(attrs, "loop").body for attrs in stored]
    # By identity, not text: a subroutine keeps the local names of the first body this process met it in.
    as_stored = [Body.from_wire(attrs["body"]).identity() for attrs in stored]
    return tuple((body.identity().key, body.identity() == read) for body, read in zip(formed, as_stored, strict=True))
