"""Enumerate every kernel-set cut before any schedule is composed.

The placement of the kernel's subroutines is first, transposed-constant layout second, and cross-CTA reduction splitting third.
The rule runs to a fixpoint, so each successful choice and every fresh piece re-enters these ordered
domains before scheduling.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.schedule import Schedule, ScheduleContext, ScheduleRefused, schedule
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.fork import DeferredFork
from emmy.compiler.pipeline.knob import axis_of, family_of, family_pins, pinned_kernel
from emmy.compiler.pipeline.passes.tile._layout import layout_forks
from emmy.compiler.pipeline.passes.tile._split import split_forks
from emmy.compiler.pipeline.passes.tile._subroutine import (
    PIECE,
    arm,
    full_projection_seams,
    joined_halves,
    kernel_seams,
    reads_kept,
    region_seams,
)
from emmy.compiler.pipeline.passes.tile.cut import takes_kernel_set_decision
from emmy.compiler.pipeline.search.pins import note_place_key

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


def _placement_pins(tile: TileOp, piece: bool) -> tuple[tuple[tuple[str, str], ...], dict[str, str]]:
    """The PLACE pins this kernel reads, by their local key, and the original key of each kernel pin among them: the
    kernel pins naming it (``PLACE@<name>``, ``PLACE@<name>/<seam>`` with the seam spelled by its own key), else the
    pins every kernel reads. A piece of a cut (``piece``) is a new kernel, so of those it reads the bare one alone: a
    pin that names a seam of its parent never cuts it again."""
    own = {
        "PLACE" + ("@" + site if site else ""): (key, value)
        for key, value in family_pins("PLACE", kernels=True)
        if pinned_kernel(key) == tile.name
        for site in ((axis_of(key) or "").partition("/")[2],)
    }
    if own:
        return tuple((local, value) for local, (_, value) in own.items()), {local: key for local, (key, _) in own.items()}
    return tuple((key, value) for key, value in family_pins("PLACE") if not piece or key == "PLACE"), {}


def _pinned(tile: TileOp, seams, piece: bool) -> dict[str, str] | None:
    """The decision the live PLACE pins take on this kernel, or ``None`` where they take none.

    The pins that name a seam of this kernel are one decision (:func:`arm`), whatever their values: a cut, a kept
    value and a fuse beside each other. A pin that names no seam of this kernel says nothing about it: it addresses
    another kernel of the graph, and this one takes its own fork. A bare ``PLACE=fuse`` fuses every kernel no pin
    names a seam of; a pin that names no seam at ``cut`` or ``keep`` is refused where it is read
    (:func:`~emmy.compiler.pipeline.knob.family_pins`). A pin decides the
    forks it names: every piece a pinned cut mints takes its own fork, which a pin naming the piece or the bare one
    decides."""
    scoped_pins, source_keys = _placement_pins(tile, piece)
    pins = [(name, value) for name, value in scoped_pins if family_of(name) == "PLACE"]
    named = {seam.spelling: seam for seam in seams}
    cuts = [name for name, value in pins if value == "cut"]
    targets = tuple(named[half].target for name in cuts for half in joined_halves(name) if half in named and not named[half].outputs)
    regions = {seam.spelling for seam in region_seams(tile, targets)} if targets else set()
    decision = {name: value for name, value in pins if name in named or name in regions}
    for name, _ in pins:
        halves = joined_halves(name)
        if len(halves) == 2 and name not in named and all(half in named or half in regions for half in halves):
            raise ValueError(f"PLACE pin {name!r} joins two seams no joined cut offers: a subroutine, then an output region")
    if not decision:
        if ("PLACE", "fuse") in pins:
            note_place_key(source_keys.get("PLACE", "PLACE"))
            return {"PLACE": "fuse"}
        return None
    for name in decision:
        note_place_key(source_keys.get(name, name))
    return decision


def _placement_forks(root: Node, tile: TileOp):
    """Return the next placement fork, or ``None`` when that domain is consumed: the decision the pins take, else
    the fuse arm, one arm for each value but ``fuse`` of each seam (:func:`kernel_seams`), and the full-projection
    cut. Any other decision is no arm of the ballot: whoever takes it asks :func:`arm` for it."""
    seams = kernel_seams(tile)
    if not seams:
        return None
    pinned = _pinned(tile, seams, root.hints.has(PIECE))
    whole = {
        seam.spelling: "cut"
        for seam in full_projection_seams(
            tile, [seam for seam in seams if "cut" in seam.values and not (seam.target is not None and seam.outputs)]
        )
    }
    if pinned is not None:
        # The full-projection cut is one arm, whatever the order its pins stand in: a piece writes its outputs in the
        # order of the seams, and its exact identity is of that order.
        chosen = arm(root, whole if whole and {key: value for key, value in pinned.items() if value != "fuse"} == whole else pinned, seams)
        if chosen is None:
            named = {seam.spelling: seam for seam in seams}
            cut, kept = ([named[key] for key, value in pinned.items() if value == want and key in named] for want in ("cut", "keep"))
            if cut and kept and (reading := reads_kept(tile, tuple(cut), tuple(kept))):
                raise ValueError(f"the PLACE pins {pinned} cut {reading}, which read a value the kernel {tile.name!r} keeps")
            raise ValueError(f"the PLACE pins {pinned} name seams of the kernel {tile.name!r} no one decision takes")
        return chosen
    # Of two output regions, cutting either leaves the same two pieces: one arm, the first region's.
    regions = [seam for seam in seams if seam.outputs and seam.target is None]
    alone = [seam for seam in seams if len(regions) != 2 or seam is not regions[1]]
    options = [arm(root, {}, seams), *(arm(root, {seam.spelling: value}, seams) for seam in alone for value in seam.values[1:])]
    if whole:
        options.append(arm(root, whole, seams))
    return options


def rewrite(match: Match, root: Node, ctx=None, db=None):
    tile: TileOp = root.op
    if not takes_kernel_set_decision(tile):
        raise RuleSkipped("TileOp already scheduled")
    choices = None if tile.placement_decided else _placement_forks(root, tile)
    if choices is None:
        choices = layout_forks(match, root)
    if choices is None:
        choices = split_forks(match, root)
    if choices is None:
        raise RuleSkipped("no pending kernel-set cut")
    choices = choices if isinstance(choices, list) else [choices]
    options = [cut.kernel for cut in schedule(_CutContext(tuple(choices)))]
    return options if len(options) > 1 else options[0]
