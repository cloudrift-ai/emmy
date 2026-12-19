"""Enumerate every kernel-set cut before any schedule is composed.

The placement of the kernel's subroutines is first, transposed-constant layout second, and cross-CTA reduction splitting third.
The rule runs to a fixpoint, so each successful choice and every fresh piece re-enters these ordered
domains before scheduling.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.schedule import Schedule, ScheduleContext, ScheduleRefused, schedule
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.fork import DeferredFork
from emmy.compiler.pipeline.knob import axis_of, family_of, family_pins, pinned_kernel
from emmy.compiler.pipeline.passes.tile._layout import layout_forks
from emmy.compiler.pipeline.passes.tile._split import split_forks
from emmy.compiler.pipeline.passes.tile._subroutine import (
    PIECE,
    cuttable_seams,
    full_projection_seams,
    join_pairs,
    joined_halves,
    joined_spelling,
    kernel_seams,
    output_map,
    realize,
    realize_kept,
    region_seams,
    rootmost,
    steps_apart,
)
from emmy.compiler.pipeline.passes.tile.cut import takes_kernel_set_decision
from emmy.compiler.pipeline.search.pins import composed_arms_for, decided, note_place_key

PATTERN = [Pattern("root", TileOp)]
FIXPOINT = True


@dataclass(frozen=True)
class _CutContext(ScheduleContext[DeferredFork, object, object]):
    """One immutable frontier over the cut pass's already-restricted structural choices."""

    choices: tuple[DeferredFork, ...]
    _schedule: Schedule = field(default_factory=lambda: Schedule(None, {}, {}), repr=False)

    @property
    def schedule(self) -> Schedule:
        return self._schedule

    def extensions(self):
        if self.schedule.kernel is None:
            for choice in self.choices:
                yield Schedule(choice, {}, {})

    def extend(self, pick: Schedule) -> _CutContext:
        if self.schedule.kernel is not None or pick.nodes or pick.edges or pick.kernel not in self.choices:
            raise ScheduleRefused("pick is outside the cut frontier")
        return replace(self, _schedule=pick)


def _cut_arm(root: Node, materialize, seams, joins=()) -> DeferredFork:
    """The arm that cuts ``seams`` of ``root``'s kernel: it spells each by its key and carries the redirect of the
    kernel's buffers onto its pieces' outputs. A joined pair is spelled by its one joined key."""
    joined = {id(seam) for pair in joins for seam in pair}
    knobs = {seam.spelling: "cut" for seam in seams if id(seam) not in joined}
    knobs.update((joined_spelling(producer, region), "cut") for producer, region in joins)
    return DeferredFork(materialize, knobs, structural=True, output=output_map(root))


def _keep_arm(root: Node, seams) -> DeferredFork:
    """The arm that keeps the values at ``seams`` in ``root``'s kernel: one kernel replaces it."""
    knobs = {seam.spelling: "keep" for seam in seams}
    return DeferredFork(lambda: realize_kept(root, seams), knobs, structural=True, output=output_map(root))


def _resolved_seams(tile: TileOp, seams, cuts, others=()) -> dict[str, tuple | None]:
    """The seams each of the keys ``cuts`` and ``others`` names on this kernel (two for a joined key), or ``None`` for
    a key one of whose seams is none of it: a subroutine's key is its content's, so such a key addresses another
    kernel of the graph. An output region is read with the subroutines the keys ``cuts`` name already stored, as one
    decision cuts them."""
    named = {seam.spelling: seam for seam in seams if seam.target is not None}
    halves = {key: joined_halves(key) for key in (*cuts, *others)}
    cut = tuple(dict.fromkeys(named[half].target for key in cuts for half in halves[key] if half in named))
    named.update((seam.spelling, seam) for seam in region_seams(tile, cut))
    return {key: tuple(named[half] for half in found) if all(half in named for half in found) else None for key, found in halves.items()}


def _placement_pins(tile: TileOp, piece: bool) -> tuple[tuple[tuple[str, str], ...], dict[str, str]]:
    """The PLACE pins this kernel reads, by their local key, and the original key of each kernel pin among them: the
    kernel pins naming it (``PLACE@<name>``, ``PLACE@<name>/<seam>`` with the seam spelled by its own key), else —
    for a kernel no cut minted (``piece``) — the pins every kernel reads. A piece of a cut is a new kernel: the pins
    its parent read never address it."""
    own = {
        "PLACE" + ("@" + site if site else ""): (key, value)
        for key, value in family_pins("PLACE", kernels=True)
        if pinned_kernel(key) == tile.name
        for site in ((axis_of(key) or "").partition("/")[2],)
    }
    if own:
        return tuple((local, value) for local, (_, value) in own.items()), {local: key for local, (key, _) in own.items()}
    return (() if piece else family_pins("PLACE")), {}


def _placement_restriction(tile: TileOp, seams, keeps, piece: bool) -> tuple[tuple, str, tuple] | None:
    """The authoritative placement spelled by live PLACE pins, or ``None``.

    This restriction is consumed entirely by the cut pass before classic schedule enumeration.
    Every scoped ``PLACE@seam=cut`` pin that names a seam of this kernel joins ONE composed decision: one
    realization cuts them together. A bare ``PLACE=cut`` names no seam: it cuts the root-most seam of every kernel no
    cut minted, once (``PLACE@<name>=cut`` cuts the one kernel of that name). A scoped pin that names no seam of this
    kernel addresses another kernel of the graph, and a kernel none of the pins address takes its own fork. A scoped
    ``PLACE@seam=fuse`` excludes that seam from the composed cut (alone, it decides fuse under that spelling). A bare
    cut supplies the root-most seam and composes with scoped cuts; a bare fuse applies only when no scoped pin
    addressed this kernel. A JOINED key (``PLACE@<subroutine>+<output region>=cut``) cuts both seams and splices
    their pieces into one; the last element of the result lists those pairs. A pin decides the forks it names: every
    piece a pinned cut mints takes its own fork, which a pin naming the piece decides, else evidence or the prior.

    A scoped ``PLACE@seam=keep`` names a value among ``keeps``, and is taken ahead of any cut: the kernel that keeps
    the value offers none. Every keep pin that names a value of this kernel joins one decision, and ``keep`` names
    its seam: a bare ``PLACE=keep`` is refused."""
    scoped_pins, source_keys = _placement_pins(tile, piece)
    pins = [(name, value) for name, value in scoped_pins if family_of(name) == "PLACE"]
    if not pins:
        return None
    for name, value in pins:
        if value not in {"fuse", "cut", "keep"} or (name, value) == ("PLACE", "keep"):
            raise ValueError(f"bad PLACE pin {name}={value!r}; expected 'fuse' or 'cut', or 'keep' at a value")
    kept = tuple(seam for seam in keeps if (seam.spelling, "keep") in pins)
    if kept:
        for seam in kept:
            note_place_key(source_keys.get(seam.spelling, seam.spelling))
        return kept, "keep", ()
    # A keep pin that names none of this kernel's values addresses another kernel, as a cut pin does.
    pins = [(name, value) for name, value in pins if value != "keep"]
    if not pins:
        return ("PLACE",), "fuse", ()
    cut: list = []
    joins: list = []
    fused: list[str] = []
    addressed: list[tuple[str, str, tuple]] = []
    missing = False
    cuts = [name for name, value in pins if name != "PLACE" and value == "cut"]
    resolved = _resolved_seams(tile, seams, cuts, [name for name, value in pins if name != "PLACE" and value != "cut"])
    offered_joins = {(producer.spelling, region.spelling) for producer, region in join_pairs(tile, seams)}
    for name, value in pins:
        if name == "PLACE":
            continue
        found = resolved[name]
        if found is None:
            missing = True  # the key names a seam of another kernel in the graph
            continue
        addressed.append((source_keys.get(name, name), value, found))
        if value == "fuse":
            fused.extend(seam.spelling for seam in found if len(found) == 1)
            continue
        if len(found) == 2 and (found[0].spelling, found[1].spelling) not in offered_joins:
            raise ValueError(f"PLACE pin {name!r} joins two seams no joined cut offers: a subroutine, then an output region")
        cut.extend(seam for seam in found if not any(chosen is seam for chosen in cut))
        if len(found) == 2:
            joins.append(found)
    refused = frozenset(fused)
    cut = [seam for seam in cut if seam.spelling not in refused]
    joins = [pair for pair in joins if all(any(chosen is seam for chosen in cut) for seam in pair)]
    bare = next(((name, value) for name, value in pins if name == "PLACE"), None)
    if bare is not None and bare[1] == "cut":
        seam = rootmost(tile, tuple(seam for seam in seams if seam.spelling not in refused))
        if seam is not None and not any(chosen is seam for chosen in cut):
            cut.append(seam)
    if cut:
        for original, value, found in addressed:
            if (value == "cut" and all(any(chosen is seam for chosen in cut) for seam in found)) or (
                value == "fuse" and all(seam.spelling in refused for seam in found)
            ):
                note_place_key(original)
        if bare is not None and bare[1] == "cut":
            note_place_key(source_keys.get("PLACE", "PLACE"))
        return tuple(cut), "cut", tuple(joins)
    if fused:
        for original, value, found in addressed:
            if value == "fuse" and all(seam.spelling in refused for seam in found):
                note_place_key(original)
        return (fused[0],), "fuse", ()
    if bare is not None:
        if bare[1] == "fuse":
            note_place_key(source_keys.get("PLACE", "PLACE"))
        return ("PLACE",), "fuse", ()
    if missing:
        return ("PLACE",), "fuse", ()
    return None


def _composed_forks(root: Node, tile: TileOp, seams, keeps, ctx, db, mint) -> list[DeferredFork]:
    """One composed arm per decision of this kernel that names several of its seams: each the run's evidence
    stores on this kernel (``db``, :meth:`SearchDB.decisions_on`), and each a replay registers
    (:func:`composed_arms_for`), the decision a pinned compile consumed those seams as, offered
    again so the row that measured it can spell it. A route that keeps every value it names is the
    arm that keeps them all; one that cuts every seam it names, the arm that cuts them all. A route is
    registered for every kernel of the compile, so most of its keys name a seam of another one, and
    are skipped. A route that resolves to fewer than two seams adds nothing the single arms lack, and
    a kernel that keeps a value takes no cut beside it."""
    if ctx is None:
        return []
    identity = tile.identity_key(structural=False, with_io=True)
    routes = composed_arms_for(identity)
    if db is not None:
        routes.extend(arm for arm in (dict(decided(arm)) for arm in db.decisions_on(identity)) if arm and arm not in routes)
    if not routes:
        return []
    out: list[DeferredFork] = []
    for arm in routes:
        values = {value for name, value in arm.items() if name != "PLACE"}
        kept = values == {"keep"}
        if not kept and values != {"cut"}:
            continue
        chosen: list = []
        joins: list = []
        names = [name for name in arm if name != "PLACE"]
        resolved = _resolved_seams(tile, keeps, (), names) if kept else _resolved_seams(tile, seams, names)
        for name in names:
            found = resolved.get(name)
            if found is None:
                continue
            note_place_key(name)
            chosen.extend(seam for seam in found if not any(picked is seam for picked in chosen))
            if len(found) == 2:
                joins.append(found)
        if len(chosen) > 1 and kept:
            out.append(_keep_arm(root, tuple(chosen)))
        elif len(chosen) > 1:
            composed, joined = tuple(chosen), tuple(joins)
            out.append(_cut_arm(root, lambda composed=composed, joined=joined: mint(composed, joined), composed, joined))
    return out


def _placement_forks(root: Node, tile: TileOp, ctx=None, db=None):
    """Return the next placement fork, or ``None`` when that domain is consumed."""
    seams = cuttable_seams(tile)
    keeps = tuple(seam for seam in kernel_seams(tile) if "keep" in seam.values)
    if not seams and not keeps:
        return None

    def mint(chosen, joins: tuple = ()) -> Graph:
        return realize(root, chosen, joins=joins)

    pinned = _placement_restriction(tile, seams, keeps, root.hints.has(PIECE))
    if pinned is not None:
        chosen, value, joins = pinned
        if value == "fuse":
            (spelling,) = chosen
            return DeferredFork(lambda: replace(tile, placement_decided=True), {spelling: "fuse"})
        if value == "keep":
            return _keep_arm(root, chosen)
        return _cut_arm(root, lambda: mint(chosen, joins), chosen, joins)

    options = [DeferredFork(lambda: replace(tile, placement_decided=True), {"PLACE": "fuse"})]
    # Of two output regions, cutting either leaves the same two pieces: one arm, the first region's.
    regions = [seam for seam in seams if seam.outputs]
    alone = [seam for seam in seams if len(regions) != 2 or seam is not regions[1]]
    # A bare recorded ``PLACE=cut`` takes the first cut arm: the root-most subroutine's, the one a bare pin cuts.
    first = rootmost(tile, seams)
    alone.sort(key=lambda seam: seam is not first)
    options.extend(_cut_arm(root, lambda seam=seam: mint((seam,)), (seam,)) for seam in alone)
    whole = full_projection_seams(tile, seams)
    if whole:
        options.append(_cut_arm(root, lambda: mint(whole), whole))
    options.extend(_cut_arm(root, lambda pair=pair: mint(pair, (pair,)), pair, (pair,)) for pair in join_pairs(tile, seams))
    options.extend(_composed_forks(root, tile, seams, keeps, ctx, db, mint))
    # A kernel that runs its recurrences itself offers the cut of all its steps as one arm: the pick where none of
    # its arms is measured (``greedy.recurrence_unmeasured``).
    steps = steps_apart(tile) if tile.own_buffers else ()
    knobs = {seam.spelling: "cut" for seam in steps}
    if steps and not any(option.knobs == knobs for option in options):
        options.append(_cut_arm(root, lambda: mint(steps), steps))
    options.extend(_keep_arm(root, (seam,)) for seam in keeps)
    return options


def rewrite(match: Match, root: Node, ctx=None, db=None):
    tile: TileOp = root.op
    if not takes_kernel_set_decision(tile):
        raise RuleSkipped("TileOp already scheduled")
    choices = None if tile.placement_decided else _placement_forks(root, tile, ctx, db)
    if choices is None:
        choices = layout_forks(match, root)
    if choices is None:
        choices = split_forks(match, root)
    if choices is None:
        raise RuleSkipped("no pending kernel-set cut")
    choices = choices if isinstance(choices, list) else [choices]
    options = [cut.kernel for cut in schedule(_CutContext(tuple(choices)))]
    return options if len(options) > 1 else options[0]
