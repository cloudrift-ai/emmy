"""Scoped tuning-knob pins and realized-pin validation."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping

from emmy import config
from emmy.compiler.ir.schedule import Level, Reduce, Tile, Work
from emmy.compiler.ir.schedule.base import pin_refusal
from emmy.compiler.ir.schedule.classic import CLASSIC_FAMILIES
from emmy.compiler.pipeline.knob import (
    KERNEL_DECISION_FAMILIES,
    SCHEDULE_FAMILIES,
    axis_of,
    carries,
    family_of,
    family_pins,
    get,
    is_off_value,
    kernel_scoped,
    parse_knob_spec,
    pin_key_matches,
    pinned_kernel,
    realizes,
    values_equal,
)

#: A synthetic thread inventory so ``Reduce.parse`` accepts a ``coop`` token here. The width
#: value never matters — ``spell`` is site-local and drops it — but a count > 1 is load-bearing:
#: at ``units=(1, 1)`` the parsed ``coop`` collapses to 1 and ``spell`` drops the token entirely,
#: silently reading ``g2k/coop`` as ``""``.
_ANY_THREAD_WORK = Work(kind="thread", units=(32, 1))

#: Graph hint carrying the final greedy resolution's placement receipts. Placement is consumed by
#: a graph splice before CUDA kernels exist, so this is the realized side of a PLACE pin check.
PLACEMENT_DECISIONS_HINT = "search.placement_decisions"
PLACEMENT_APPLIED_PINS_HINT = "search.placement_applied_pins"

#: The cut pass's kernel-set fork domains — a placement cut, a cross-CTA or carry split, a storage layout — each to
#: the tier its forks land in in the placement space. One rule decides all of them: a measured arm, else the
#: placement prior over the arms, else the first arm.
KERNEL_SET_DOMAINS = {("PLACE",): "place", ("REDUCE",): "split", ("LAYOUT",): "layout"}


def parse_reduce(spec: str) -> Reduce | None:
    """A ``REDUCE`` spelling read through :class:`Reduce` with the synthetic thread inventory, so a
    ``coop`` token parses; ``None`` when the codec does not parse it."""
    try:
        return Reduce.parse(str(spec), _ANY_THREAD_WORK)
    except ValueError:
        return None


def fork_ahead(tile, decision: Mapping) -> bool:
    """Whether the kernel-set fork a stored decision (a routing row's arm) was taken at still lies ahead of ``tile``,
    which is when the decision's price is a price of ``tile``. A decision ``tile`` has taken already — a placement
    once its placement is decided, the layout of a constant it already reads folded, a split once it declined the
    split — left another kernel and prices that one; so does the other arm of a fork ``tile`` is the kept arm of."""
    for key in decision:
        family = family_of(str(key))
        if (family == "PLACE" and tile.placement_decided) or (family == "REDUCE" and tile.split_consumed):
            return False
        if family == "LAYOUT" and str(key).partition("@")[2] in tile.layout_decided:
            return False
    return True


def spelled_arm(fp, row) -> tuple[object, dict[str, str]] | None:
    """The kernel-set arm a knob row spells at a cut-pass fork ``fp``, as ``(option, its knobs)`` — or ``None`` when
    the row decides nothing at this fork.

    At a placement fork the row's ``PLACE`` keys are one decision of the kernel: the ballot's arm of the same
    decision where the ballot holds one, else the arm that takes it (:func:`~emmy.compiler.pipeline.passes.tile.
    _subroutine.arm`), and nothing where a key names no seam of this kernel — a stale spelling, or another kernel's
    seam — or where a pin took another decision, so the ballot is that one arm. A row that cuts and keeps nothing, a
    schedule row with no ``PLACE`` key among them, says the kernel it decorates ran fused. A decision the kernel cannot
    take, a value kept beside a cut that changed what it reads, decides nothing either. At a split fork it spells the
    offered plan whose cross-CTA half equals its ``REDUCE`` value's, and the unsplit arm when that value carries no such
    half or the row carries no ``REDUCE`` at all — a schedule row measured the kernel whole. One reading for every
    consumer: the deploy's evidence pick reads every measured row of the kernel through it, and the golden replay
    follows a record's route and knobs through it.
    Nothing is installed on the kernel; the pieces an arm mints are brand-new kernels whose own forks consult their
    own rows."""
    from emmy.compiler.pipeline.fork import leaf_knobs, left_out  # noqa: PLC0415

    arms = [(option, {str(key): str(value) for key, value in leaf_knobs(option).items()}) for option in fp.leaves()]
    keys = {key for _, knobs in arms for key in knobs}
    if any(family_of(key) == "LAYOUT" for key in keys):
        offered = {key for key in keys if family_of(key) == "LAYOUT"}
        want = {str(key): str(value) for key, value in row.items() if key in offered}
        if want:
            return next(((option, knobs) for option, knobs in arms if knobs == want), None)
        return next(((option, knobs) for option, knobs in arms if all(value == "folded" for value in knobs.values())), None)
    if any(family_of(key) == "PLACE" for key in keys):
        from emmy.compiler.ir.loop.assembly import NotSupported  # noqa: PLC0415
        from emmy.compiler.pipeline.passes.tile._subroutine import arm  # noqa: PLC0415

        taken = dict(decided({str(key): str(value) for key, value in row.items()}))
        if not taken:
            return next(((option, knobs) for option, knobs in arms if knobs.get("PLACE") == "fuse"), None)
        offered = next(((option, knobs) for option, knobs in arms if dict(decided(knobs)) == taken), None)
        if offered is not None or len(arms) == 1:  # one arm: a pin took the decision
            return offered
        built = arm(fp.match.root, taken)
        if built is None:
            return None
        try:
            built.expand()  # a value kept beside a cut is kept by the piece that holds it, where one still does
        except (ValueError, NotSupported) as refused:
            left_out(fp.root_op.name, taken, refused)
            return None
        return built, dict(built.knobs)
    key = next((key for key in sorted(keys) if family_of(key) == "REDUCE"), None)
    if key is None:
        return None
    value = row.get(key, row.get("REDUCE"))
    want = parse_reduce(value) if value is not None else None
    if value is not None and want is None:
        return None
    for option, knobs in arms:
        got = parse_reduce(knobs[key]) if knobs.get(key) else None
        if got is None:
            if want is None or not want.needs_split:
                return option, knobs  # the row measured the kernel whole: no cross-CTA split
        elif want is not None and want.needs_split and (got.cta, got.finalize, got.pairs) == (want.cta, want.finalize, want.pairs):
            return option, knobs
    return None


def held_whole(document, row, kernel) -> dict[str, str]:
    """The pins that hold the kernel of ``row``, a row of the golden ``document``, whole while its schedule is replayed: no
    cut and no split. A row is of one kernel, and a decision that leaves others is the routing's to record
    (:func:`spelled_arm` reads a measured row the same way). For a replay alone: a compile and a serve take the kernel
    set the evidence says. ``kernel`` is the row's kernel as lifted; a loop op over a derived body has no split to hold.

    The split is decided at the key of a ``REDUCE`` site (``_split.split_key``), and a row leaves out a key whose site
    offers one value, so the pin says that value. Where the site offers several and the row names none, the row leaves
    the schedule open there, and a pin of the split would close it: none is made."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import kernel_offers  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._split import split_key  # noqa: PLC0415

    key = split_key(kernel) if isinstance(kernel, TileOp) else None
    if key is None or {key, "REDUCE"} & (row.knobs or {}).keys():
        return {"PLACE": "fuse"}
    ctx = Context.from_target(tuple(document.compute_cap), gpu_name=document.gpu_name or None)
    offered = {value for _, offers in kernel_offers(kernel, ctx) for value in offers.get(key, ())}
    return {"PLACE": "fuse", key: ""} if offered <= {""} else {"PLACE": "fuse"}


def stampable_reduce(want: str) -> str | None:
    """The part of a ``REDUCE`` pin a kernel can still stamp, or ``None`` if it carries no
    cross-CTA stage. Read through :class:`Reduce` — the same typed reading the schedule
    walk's pin path consumes the ``g`` half with — so the rule has one statement; a value the
    codec does not parse answers ``None`` and is probed as-is.

    A cross-CTA split is realized by REPLACING the kernel: the structural ``030_cut``
    fork mints brand-new
    pieces and ``knob.consume_kernel_row`` strips their schedule row, so no piece may carry the
    ``g<n>`` it came from (``test_split_fresh_kernels`` asserts that outright). The receipt is
    structural — the piece's reduce axis is a slice of the parent — and knob stamps cannot show
    it.

    Only the cross-CTA stage is invisible. The rest of the value (``coop`` / ``r<n>``) is decided
    by the piece on its own body and stamped there, so it stays gateable.
    """
    try:
        plan = Reduce.parse(str(want), _ANY_THREAD_WORK)
    except ValueError:
        return None
    if not plan.needs_split:
        return None
    return Reduce(tuple(st for st in plan.stages if st.level is not Level.GRID)).spell()


def unreproducible_pin_flag(
    pinned: dict,
    kernel_knobs: list[dict],
    *,
    placement_knobs: list[dict] | None = None,
    reject_conflicts: bool = False,
    kernel_names: list[str] | None = None,
    applied_place_pins: dict[str, str] | None = None,
) -> str | None:
    """Describe pins not realized by any compiled CUDA kernel, or return ``None``.

    A registered family with no realized key is ungateable because serialized IR
    can omit knob stamps. Declared OFF values mean not-applicable rather than a
    conflicting realization; a bare fuse or folded pin also accepts a trace that
    records no other placement or layout (a kernel with no seam, or no weight to read
    another way, stamps none). A decision another pin asks for is none against a bare fuse.
    ``reject_conflicts`` additionally rejects any matching child scope that decided
    a different non-OFF value, even when another child realized the requested pin.
    """
    if not any(kernel_knobs) and not any(placement_knobs or []):
        return None
    misses: list[str] = []
    # Each named PLACE pin by the key its receipt carries, which is local to the kernel a kernel pin names.
    asked = {f"PLACE@{axis_of(key).rpartition('/')[2]}": want for key, want in pinned.items() if family_of(key) == "PLACE" and axis_of(key)}
    for label, want in pinned.items():
        fam = family_of(label)
        # A kernel pin is its family's bare pin, asked of the kernels it names (``kernel_names``, launch
        # order beside ``kernel_knobs``); without names, of every kernel, as a bare pin is. A placement
        # receipt names a local seam; a kernel-scoped PLACE pin instead needs the exact source-key receipt
        # from the cut pass.
        name = fam if kernel_scoped(label) and fam != "PLACE" else label
        if fam in {"PLACE", "LAYOUT"}:
            if placement_knobs is None:
                continue  # callers without a resolution trace cannot gate a splice receipt
            realized_knobs = placement_knobs
            # A child-site pin addresses a named piece, while the structural
            # receipt uses a site name local to that piece. The cut pass records
            # an exact source-key/value receipt only after applying its choice.
            if fam == "PLACE" and label != "PLACE" and applied_place_pins is not None:
                if label in applied_place_pins and values_equal(label, want, applied_place_pins[label]):
                    continue
        elif kernel_scoped(label) and kernel_names is not None:
            realized_knobs = [knobs for knobs, kernel in zip(kernel_knobs, kernel_names, strict=True) if pinned_kernel(label) == kernel]
        else:
            realized_knobs = kernel_knobs
            if name == fam and kernel_names is not None:
                # A kernel-scoped pin supersedes the bare family pin on that
                # kernel, including when the scoped value is OFF. Other kernels
                # remain subject to the bare pin and are still checked below.
                scoped = {pinned_kernel(key) for key in pinned if family_of(key) == fam and kernel_scoped(key)}
                realized_knobs = [raw for raw, kernel in zip(kernel_knobs, kernel_names, strict=True) if kernel not in scoped]
                if not realized_knobs:
                    continue
        probe = want
        if fam == "REDUCE":
            # Likewise a realized cross-CTA split — but only its ``g<n>`` stage is structural,
            # so gate whatever the pieces still stamp.
            rest = stampable_reduce(want)
            if rest is not None:
                if not rest:
                    continue
                probe = rest
        others: list[str] = []
        conflicts: list[str] = []
        saw_off = False
        hit = False
        # A schedule knob a kernel carries is realized as the evidence pick reads it (``knob.realizes``), so a row
        # this gate refuses is a row no compile takes as evidence either.
        site = fam in SCHEDULE_FAMILIES
        for raw in realized_knobs:
            hit = hit or (site and carries(raw, name) and realizes(raw, name, probe))
            for key, got in raw.items():
                if family_of(key) != fam or (label == "PLACE" and asked.get(key) == got):
                    continue
                same_scope = pin_key_matches(name, key)
                if same_scope and values_equal(name, probe, got):
                    hit = hit or not site
                elif is_off_value(fam, got):
                    saw_off = True
                else:
                    spell = f"{key}={got}" if key != name else str(got)
                    if spell not in others:
                        others.append(spell)
                    if same_scope and spell not in conflicts:
                        conflicts.append(spell)
            if hit and not reject_conflicts:
                break
        if hit and (not reject_conflicts or not conflicts):
            continue
        if not conflicts and (is_off_value(fam, probe) or ((name, probe) in {("PLACE", "fuse"), ("LAYOUT", "folded")} and not others)):
            continue  # a family pinned OFF is what a kernel that never stamps it realizes
        # An unstamped registered family is ungateable, except PLACE beside a resolution trace: the trace
        # records every placement decision, so a pinned cut it does not carry was not taken.
        if not others and not saw_off and get(fam) is not None and fam not in {*CLASSIC_FAMILIES, "WORK", "PLACE", "LAYOUT"}:
            continue
        ran_values = conflicts if reject_conflicts and conflicts else others
        ran = "/".join(ran_values) if ran_values else ("(off)" if saw_off else "(unset)")
        refused = pin_refusal(label if not kernel_scoped(label) else name, want)
        misses.append(f"{label}={want} realized {ran}" + (f" (refused: {refused})" if refused else ""))
    return f"unreproducible pin: {'; '.join(misses)}" if misses else None


_RESOLVED_PLACE_KEYS: list[set[str]] = []


@contextlib.contextmanager
def tracking_place_keys():
    """Collect the scoped ``PLACE`` keys — pinned or a golden route's — that the cut pass resolved to a
    site on some kernel while the block runs (:func:`note_place_key`). A key the whole compile never
    resolved addressed nothing: a stale spelling, which the cut pass alone cannot tell from a key
    meant for another kernel of the graph."""
    seen: set[str] = set()
    _RESOLVED_PLACE_KEYS.append(seen)
    try:
        yield seen
    finally:
        del _RESOLVED_PLACE_KEYS[next(i for i, tracked in enumerate(_RESOLVED_PLACE_KEYS) if tracked is seen)]


def place_keys_tracked() -> bool:
    """Whether an enclosing caller is already collecting resolved ``PLACE`` keys — and so owns the report."""
    return bool(_RESOLVED_PLACE_KEYS)


def unmatched_place_pins(resolved: set[str]) -> list[str]:
    """The live scoped ``PLACE`` pins no kernel of a compile resolved (:func:`tracking_place_keys`)."""
    return sorted(
        name for name, _ in family_pins("PLACE", kernels=True) if family_of(name) == "PLACE" and name != "PLACE" and name not in resolved
    )


def note_place_key(key: str) -> None:
    """Record that ``key`` resolved to a site of the kernel the cut pass is deciding."""
    for seen in _RESOLVED_PLACE_KEYS:
        seen.add(key)


def decided(arm: dict[str, str]) -> tuple[tuple[str, str], ...]:
    """The seams a kernel-set arm decides, each with its value: every ``PLACE`` key whose value is not ``fuse``, in
    key order. A cut and a keep are each a decision; the fuse arm decides none."""
    return tuple(sorted((key, value) for key, value in arm.items() if family_of(key) == "PLACE" and value != "fuse"))


def measured_regime_pins() -> dict[str, bool]:
    """The effective regime, recorded as golden input pins: the umbrella always, a precision-trading knob when it is
    pinned on its own, any other regime knob when it is off its default — the spelling ``space.regime_pins`` reads
    back as the live regime.

    A recorded row's ``pins`` is the regime a replay republishes (:func:`pinned_knobs`), so a row
    measured under one of these has to carry it: the reduced-accumulate and native-fp8 cells are
    not offered without it, and the row would otherwise name a candidate no later compile enumerates
    — measured evidence for a pick nothing can take again."""
    from emmy.compiler.pipeline.search.space import FAST_MATH, PRECISION_KNOBS, REGIME_KNOBS, regime_pin  # noqa: PLC0415

    def recorded(knob) -> bool:
        if knob in PRECISION_KNOBS:
            return knob is FAST_MATH or knob.raw() is not None
        return regime_pin(knob) != knob.hints[0]

    return {knob.name: regime_pin(knob) for knob in REGIME_KNOBS if recorded(knob)}


@contextlib.contextmanager
def unpinned_decisions():
    """Temporarily withdraw every live kernel-decision pin — the ``EMMY_<FAMILY>`` and
    ``EMMY_<FAMILY>@site`` vars of :data:`~emmy.compiler.pipeline.knob.KERNEL_DECISION_FAMILIES` and
    their entries in the ``EMMY_KNOBS`` aggregate — so an evidence replay reads a record against the
    unrestricted enumeration. A replay reconstructs what a record measured; the live compile's pins
    decide the live forks, where a row the pin contradicts finds no leaf and is not picked. Keeping
    the pins out of the replay makes it a function of the record and the compiler alone, which is
    what lets the rows the golden import files hold for every pinned compile."""
    prefixes = tuple(config.knob_var(family) for family in KERNEL_DECISION_FAMILIES)
    saved = {key: value for key, value in os.environ.items() if any(key == p or key.startswith(p + "@") for p in prefixes)}
    aggregate = os.environ.get(config.KNOBS)
    try:
        for key in saved:
            del os.environ[key]
        if aggregate is not None:
            kept = [f"{k}={v}" for k, v in parse_knob_spec(aggregate).items() if family_of(k) not in KERNEL_DECISION_FAMILIES]
            os.environ[config.KNOBS] = ",".join(kept)
        yield
    finally:
        os.environ.update(saved)
        if aggregate is not None:
            os.environ[config.KNOBS] = aggregate


@contextlib.contextmanager
def pinned_knobs(knobs: dict):
    """Temporarily publish ``knobs`` as authoritative environment pins.

    Axis-scoped keys ride both their programmatic ``EMMY_<KNOB@site>`` splat and the raw
    ``EMMY_KNOBS`` aggregate because ``@`` is not a portable shell-variable name.
    """
    saved: dict[str, str | None] = {}
    try:
        scoped = []
        for name, value in knobs.items():
            key = config.knob_var(name)
            saved[key] = os.environ.get(key)
            os.environ[key] = str(value)
            if axis_of(name) is not None:
                scoped.append(f"{name}={value}")
        if scoped:
            saved[config.KNOBS] = os.environ.get(config.KNOBS)
            aggregate = config.knobs_aggregate()
            os.environ[config.KNOBS] = ",".join(part for part in (aggregate, *scoped) if part)
        yield
    finally:
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def hand_pins(keys) -> dict:
    """The hand pins in force for ``keys``: the ``EMMY_KNOBS`` aggregate, then each key's own ``EMMY_<KNOB>``."""
    return {
        **parse_knob_spec(config.knobs_aggregate()),
        **{key: config.knob_raw(key) for key in keys if config.knob_raw(key) is not None},
    }


def hand_pin_conflicts(regime: dict) -> dict:
    """Each pin of ``regime`` a hand pin (``EMMY_<KNOB>``, ``EMMY_KNOBS``) sets to another value, as
    ``{name: (recorded, pinned)}``."""
    live = hand_pins(regime)
    return {key: (value, live[key]) for key, value in regime.items() if key in live and not values_equal(key, live[key], value)}


def golden_regime(document, rows=None) -> dict:
    """The precision regime ``rows`` of the golden ``document`` (every row of it by default) were recorded in, as knob
    pins: a row is evidence only in its own regime, so a compile that deploys from them runs in it
    (``pinned_knobs``). Rows that disagree pin nothing. A hand pin at another value raises ``ValueError``: under it,
    none of the rows would be evidence."""
    regime = document.shared_regime(rows)
    if conflicts := hand_pin_conflicts(regime):
        raise ValueError(
            "the golden rows were measured under "
            + ", ".join(f"{key}={recorded}" for key, (recorded, _) in conflicts.items())
            + ", but the hand pins say "
            + ", ".join(f"{key}={pinned}" for key, (_, pinned) in conflicts.items())
        )
    return regime


# --- the regime a record was measured under --------------------------------------------------


def fast_math_knobs(knobs: Mapping) -> bool:
    """Whether recorded knobs select a precision-trading realization."""
    from emmy.compiler.pipeline.search.space import FAST_EXP  # noqa: PLC0415

    for key, value in knobs.items():
        spelling = str(value)
        if family_of(str(key)) == "TILE" and spelling:
            try:
                plan = Tile.parse(spelling, Work(kind="warp", units=(1, 1)))
            except ValueError:
                plan = None
            if plan is not None and plan.is_warp and plan.atom.operand_dtype("c").nbytes == 2:
                return True
        if key == FAST_EXP.name and spelling.casefold() in {"true", "1", "yes", "on"}:
            return True
    return False


def precision_trading_pins(pins: Mapping) -> bool:
    """Whether recorded pins enable a precision-trading decision: one the standard regime leaves off."""
    from emmy.compiler.pipeline.search.space import precision_pins  # noqa: PLC0415

    standard = precision_pins({})
    return any(value and not standard[name] for name, value in precision_pins(dict(pins)).items())
