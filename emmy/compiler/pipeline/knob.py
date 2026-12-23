"""Knob descriptor — the canonical schema for a tunable / forkable rule parameter.

Each ``Knob`` declares one tuning dimension: its name (also the env-var
key), its type (driving parse + pretty), the autotune candidate hints,
and a short help string. Rules emit knob values into ``TileOp.knobs``
dicts; the env layer reads ``EMMY_<NAME>`` to pin a knob across
the whole run; pretty-printing routes through the descriptor so
display matches storage.

This module owns the ``Knob`` *descriptor* (the dataclass), the
registry, and the env plumbing — **not** the concrete knob
declarations (those live in :mod:`emmy.compiler.pipeline.search.space`,
beside the enumeration value grids) and **not** the featurizers (those
live in :mod:`emmy.compiler.pipeline.search.features`). INVARIANT:
every ``Knob`` *instance* is declared in ``search/space.py``, and rules
import the knobs they decide from there. Registration is construction:
``Knob.__post_init__`` records every instance in the registry the
moment its declaration executes — no ``register(...)`` wrapper, no
manual bookkeeping, and no dependence on what else the process has
imported. :func:`registry` imports ``space.py`` before answering, so
the canonical set is complete in ANY process that can ask — the
pre-2026-07-28 module-scan discovery silently dropped a knob's
features in processes that featurized without the pipeline loaded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any

from emmy import config
from emmy.compiler.ir.schedule.classic import CLASSIC_FAMILIES


class _Unset:
    """Sentinel for ``Knob.off`` meaning "no OFF value declared" — the knob is
    expected to always be stamped by its owning pass, so
    :func:`apply_off_defaults` never auto-fills it."""

    def __repr__(self) -> str:
        return "<unset>"


_UNSET = _Unset()


class KnobType(Enum):
    """Knob value type — drives ``Knob.parse`` and ``Knob.pretty``."""

    INT = "int"
    BOOL = "bool"
    BINMASK = "binmask"
    STR = "str"


@dataclass(frozen=True)
class Knob:
    """Schema for one tunable parameter.

    ``name`` is used as the key in ``TileOp.knobs`` dicts and to derive
    the env override ``EMMY_<NAME>``. ``hints`` is the autotune
    candidate list (a guideline, not a constraint — rules apply their
    own structural validity gates). ``help`` is a short docstring shown
    by ``emmy eval knobs``."""

    name: str
    type: KnobType
    hints: tuple = ()
    help: str = ""
    # Optional custom featurizer for the online-prior feature vector: maps this
    # knob's value to a ``dict[str, float]`` of sub-features. Declared at the
    # knob (e.g. ``MMA`` expands an atom kind into physical cell/dtype props) so
    # ``knob_features`` needs no per-knob special-casing. ``None`` → encode by
    # ``type`` (INT → float, BOOL → 0/1, BINMASK → popcount/width/frac).
    features: Callable[[Any], dict[str, float]] | None = None
    # The "unused / declined" OFF value. When a knob doesn't apply to a variant
    # (a tier-foreign knob like ``WM`` on a scalar kernel) or its owning pass
    # declines / is skipped, :func:`apply_off_defaults` stamps this value so the
    # realized variant carries an *explicit* decision rather than an absent key —
    # letting the online prior tell "decided: unused" (an OFF value) from
    # "not-yet-decided" (still absent → NaN-filled). ``_UNSET`` (the default)
    # means the knob is always stamped by its pass and is never auto-filled.
    off: Any = _UNSET
    # An **unfeatured** knob: it must never enter the online-prior feature vector
    # (``knob_features`` skips it). A *meta / umbrella* pin qualifies: it gates which forks are OFFERED
    # without being a kernel property itself (``FAST_MATH`` — the realized fork is already fully
    # identified by the knobs it enables, e.g. the ``TILE`` codec's atom token). Its value cannot
    # disambiguate kernels, and letting it perturb the features would split one perf class into
    # spurious variants.
    unfeatured: bool = False

    def __post_init__(self) -> None:
        # Construction IS registration: a module-level ``Knob`` declaration lands in the registry
        # the moment it executes, wherever it lives. First-seen wins, matching the old module-scan
        # collapse rule (duplicate declarations should agree on type / hints anyway). The canonical
        # declarations in ``search/space.py`` load first, so a throwaway knob built before anything
        # asked the registry (a test's stand-in) can never claim a canonical name.
        from emmy.compiler.pipeline.search import space  # noqa: F401, PLC0415 — deferred: space imports knob

        _REGISTRY.setdefault(self.name, self)

    @property
    def env(self) -> str:
        return config.knob_var(self.name)

    def raw(self) -> str | None:
        """Live env pin (``EMMY_<NAME>``); ``None`` when unset."""
        return config.knob_raw(self.name)

    def read_int(self, default: int) -> int:
        """Read this knob's ``EMMY_<NAME>`` env pin as an int (empty /
        unset / unparseable → ``default``).

        Reads a knob's env override through its canonical descriptor rather
        than re-spelling the name as a bare string, so a rename of the constant
        fails loudly instead of silently reading a dead env var. ``INT`` knobs
        only."""
        if self.type is not KnobType.INT:
            raise ValueError(f"Knob.read_int only valid for INT knobs ({self.name!r} is {self.type})")
        return config.int_env(self.env, default)

    def parse(self, raw: str, *, width: int | None = None) -> Any:
        """Decode an env-string value per ``type``. ``width`` is required
        for ``BINMASK`` (number of candidate buffers in the current tile).

        BINMASK accepts a binary string ``"101"`` (char ``i`` selects
        ranked-buffer ``i``; length must match ``width``), the keywords
        ``"all"`` / ``"none"``, or a decimal / ``0x``-hex int (clamped
        to ``width`` bits)."""
        s = raw if self.name in SCHEDULE_FAMILIES else raw.strip()
        if self.type is KnobType.INT:
            return int(s, 0)
        if self.type is KnobType.BOOL:
            low = s.lower()
            if low in {"1", "true", "yes", "on"}:
                return True
            if low in {"", "0", "false", "no", "off"}:
                return False
            # Anything else (a typo like ``ture`` / ``banana``, or a stray ``2``) used to
            # coerce silently to False, disabling the knob with no diagnostic. Fail loudly.
            raise ValueError(f"bad BOOL value for knob {self.name!r}: {raw!r} (expect 1/true/yes/on or 0/false/no/off)")
        if self.type is KnobType.BINMASK:
            if width is None:
                raise ValueError(f"BINMASK knob {self.name!r} parse needs width")
            if s == "all":
                return (1 << width) - 1
            if s == "none":
                return 0
            if len(s) == width and all(c in "01" for c in s):
                return sum(int(c) << i for i, c in enumerate(s))
            return int(s, 0) & ((1 << width) - 1)
        if self.type is KnobType.STR:
            return s
        raise ValueError(f"unhandled knob type: {self.type}")

    def pretty(self, value: Any, *, width: int | None = None) -> str:
        """Render ``value`` for display / storage. ``BINMASK`` produces
        a fixed-width binary string (char ``i`` = bit ``i``); other types
        round-trip through ``str()``."""
        if self.type is KnobType.BINMASK:
            if width is None:
                raise ValueError(f"BINMASK knob {self.name!r} pretty needs width")
            return "".join("1" if (value >> i) & 1 else "0" for i in range(width))
        return str(value)

    def narrow(self, candidates: Iterable[Any]) -> tuple:
        """Override ``candidates`` with the env pin ``EMMY_<NAME>``.

        Folds env-driven pinning into the same iteration that produces
        hint-driven candidates, so callers don't enumerate-then-filter:

            reduce_choices = REDUCE.narrow(cands)  # 1-tuple if pinned

        Returns ``tuple(candidates)`` unchanged when the env var is
        absent; otherwise a 1-tuple ``(pinned,)`` — *authoritative*,
        even if ``pinned`` is not in ``candidates``. Hints are guidance,
        not constraint: the user knows what they're doing. Downstream
        structural gates (divisibility, threads-per-CTA budget, etc.)
        still apply, so a structurally invalid pin yields an empty
        enumeration; callers that need a peer-kernel fallback (empty
        after structural gates → invalid pin for *this* shape →
        re-enumerate without pins) implement that policy rule-side.

        ``BINMASK`` isn't supported — it would need ``width``, and no
        rule enumerates BINMASK candidates today."""
        raw = self.raw()
        if raw is None:
            return tuple(candidates)
        if self.type is KnobType.BINMASK:
            raise ValueError(f"Knob.narrow not supported for BINMASK ({self.name!r})")
        pinned = self.parse(raw)
        return (pinned,)

    @contextmanager
    def pinned(self, value: str):
        """Temporarily pin ``EMMY_<NAME>=value`` for the enclosed block, restoring the prior
        state (previous value or absence) on exit — the scoped form of the env pin, for
        regime-aware diagnostics that must evaluate under a gate the caller didn't set (e.g.
        ranking a fast-math golden inside the ``F16_MMA_F32_ACC``-gated enumeration). Process-
        global like every env pin: not safe around concurrently-compiling threads."""
        prev = self.raw()
        config.set_knob(self.name, value)
        try:
            yield
        finally:
            if prev is None:
                config.unset_knob(self.name)
            else:
                config.set_knob(self.name, prev)

    def pin_at(self, element: str) -> str | None:
        """The env pin for this knob's ``<NAME>@<element>`` key ALONE — no bare fallback. The
        EXPLICIT half of :meth:`narrow_at`: a bare pin cannot say which site of a multi-site family
        it meant, so a caller that must tell an authoritative site pin from a fanned-out bare one
        asks this first. The ``@``-suffixed key is not a valid shell var name, so it rides the
        ``EMMY_KNOBS`` aggregate; :func:`parse_knob_spec` canonicalizes its element to lowercase,
        matching the lowercase element spelling producers use."""
        return config.knob_raw(f"{self.name}@{element}")

    def narrow_at(self, element: str) -> str | None:
        """Return the exact site pin, falling back to the global family pin."""
        value = self.pin_at(element)
        return value if value is not None else self.raw()


# --- Site-scoped schedule keys ---------------------------------------------
#
# A node family's key carries its site's route (``TILE@map.1/twist.1/inner``), a ``STAGE`` key its
# consumer's route or a state's content (``STAGE@s_<hex>``); a bare node or edge family names the kernel's
# one site of it. Kernel families remain bare.
_SITE_FAMILIES = CLASSIC_FAMILIES


def family_of(key: str) -> str:
    """The knob family — the part before an ``@<scope>`` suffix (``TILE@map.1/inner`` → ``TILE``); the
    whole key when unsuffixed."""
    return key.split("@", 1)[0]


def axis_of(key: str) -> str | None:
    """The generic ``@<scope>`` element of a knob key, or ``None`` when bare.

    A classic schedule's scope is a site's route (``map.1/twist.1/inner``). The historical function name
    remains internal to the schema-agnostic feature machinery; it does not imply axis identity.
    """
    return key.split("@", 1)[1] if "@" in key else None


def family_value(knobs: dict, family: str):
    """Return the global or first site-scoped value in ``family``, or ``None`` when absent.

    This pooled read is only for diagnostics that deliberately collapse a family. Semantic
    consumers address a concrete site through :class:`Schedule`.
    """
    if family in knobs:
        return knobs[family]
    prefix = family + "@"
    for k, val in knobs.items():
        if k.startswith(prefix):
            return val
    return None


# --- Registry --------------------------------------------------------------

#: ``name → Knob`` — filled at declaration time by ``Knob.__post_init__``, first-seen wins.
_REGISTRY: dict[str, Knob] = {}


def registry() -> dict[str, Knob]:
    """``{name: Knob}`` — every declared knob, registered at construction time.

    Completeness is guaranteed by importing ``search/space.py`` (the single home of every
    ``Knob`` declaration) before answering: any process that can ask for a knob sees the full
    canonical set, no matter how little of the pipeline it has loaded. The import is deferred
    (``space`` imports this module at its top level)."""
    from emmy.compiler.pipeline.search import space  # noqa: F401, PLC0415 — deferred: space imports knob

    return _REGISTRY


def get(name: str) -> Knob | None:
    """Lookup a registered ``Knob`` by name. ``None`` if no rule has
    declared it."""
    return registry().get(name)


def apply_off_defaults(knobs: dict, declared: Iterable[Knob]) -> dict:
    """Fill any ``declared`` knob with a defined ``off`` value into ``knobs``
    when it is absent — the "every emitted variant carries an explicit value for
    every declared knob" rule. Mutates and returns ``knobs``.

    Used in two places: the pipeline stamps a pass's declared OFF knobs on the
    realized variant at the pass boundary (so a declined / skipped / no-variant
    pass still records its OFF decision), and the partition planner stamps the
    tier-foreign knobs (``WM``/``WN``/``MMA`` on a scalar row; ``BM``/``BN``/…
    on a warp row) on each enumerated row so the OFF value rides the variant
    identity from enumeration → score → DB → materialized ``TileOp.knobs``.
    Idempotent: a knob already present (real value *or* a prior OFF fill) is left
    untouched; knobs whose ``off`` is ``_UNSET`` are never filled."""
    for knob in declared:
        if knob.off is _UNSET:
            continue
        if knob.name not in knobs:
            knobs[knob.name] = knob.off
    return knobs


def pin_key_matches(pinned: str, realized: str) -> bool:
    """Whether ``realized`` is the exact site pin, or a site covered by a global pin."""
    return pinned == realized or axis_of(pinned) is None


def validate_family_value(name: str, value) -> str:
    """Validate one classic value's sole codec spelling and return it unchanged.

    The dummy inventory supplies the out-of-band worker type needed to parse a site-local value;
    strict choice parsers still require the input to equal what they spell. Non-classic values are
    returned unchanged.
    """
    fam = family_of(name)
    v = str(value)
    return _validate_family_cached(fam, v) if v else v


@lru_cache(maxsize=8192)
def _validate_family_cached(fam: str, v: str) -> str:
    from emmy.compiler.ir.schedule import Raster, Reduce, Stage, Tile, Work  # noqa: PLC0415

    if fam == "WORK":
        return Work.parse(v).spell()
    if fam == "TILE":
        work = Work(kind="thread", units=(2, 1)) if v.startswith("f") else Work(kind="warp", units=(1, 1))
        return Tile.parse(v, work).spell()
    if fam == "REDUCE":
        return Reduce.parse(v, Work(kind="thread", units=(32, 1))).spell()
    if fam == "STAGE":
        return Stage.parse(v).spell()
    if fam == "RASTER":
        return Raster.parse(v).spell()
    return v


def values_equal(name: str, want, got) -> bool:
    """Pinned-vs-realized value equality for knob ``name``: casefolded ``str`` equality
    (the env round-trip stringifies), else both sides decoded through the registered
    knob's canonical :meth:`Knob.parse` — a BOOL pinned ``1``/``yes``/``on`` matches a
    realized ``True``, a hex INT its decimal, a BINMASK spelling the stamped binary
    string (width taken from the realized binary spelling — the :meth:`Knob.pretty`
    storage convention). Classic schedule values compare by exact wire spelling; their parsers
    reject aliases and alternative token order. An unregistered family compares by string only."""
    raw_w, raw_g = str(want), str(got)
    if family_of(name) in SCHEDULE_FAMILIES:
        return raw_w == raw_g
    w, g = raw_w.strip(), raw_g.strip()
    if w.casefold() == g.casefold():
        return True
    kn = get(family_of(name))
    if kn is None:
        return False
    width = None
    if kn.type is KnobType.BINMASK:
        if not (g and all(c in "01" for c in g)):
            return False  # realized side isn't the canonical binary spelling — no width to decode with
        width = len(g)
    try:
        return kn.parse(w, width=width) == kn.parse(g, width=width)
    except ValueError:
        return False


def is_off_value(family: str, value) -> bool:
    """Whether ``value`` is ``family``'s declared OFF value — :func:`apply_off_defaults`
    stamps it on every variant the knob doesn't apply to (``""`` for the codec knobs,
    ``False`` for the BOOL policies), so it means "declined / not applicable", never a
    conflicting realization. ``False`` for an unregistered family or a knob with no
    declared OFF. Registered parsers decide equality; classic schedule codecs require exact spelling."""
    kn = get(family)
    if kn is None or kn.off is _UNSET:
        return False
    return values_equal(family, value, kn.off)


# --- Aggregate env var ------------------------------------------------------


def apply_knobs_env(raw: str | None = None) -> dict[str, str]:
    """Splat ``EMMY_KNOBS="K1=V1,K2=V2,..."`` into individual
    ``EMMY_<K>=V`` env vars.

    Convenience for setting many knobs from one place (CLI invocation,
    Makefile recipe, pytest ``monkeypatch.setenv``). Individual
    ``EMMY_<K>`` vars take precedence: this only writes a key when
    the per-knob env var is unset, so callers can pin one knob from
    the command line and supply the rest via ``EMMY_KNOBS``
    without surprise.

    Whitespace is tolerant; empty entries are skipped. A malformed
    entry (no ``=``) raises ``ValueError``. Returns the dict of keys
    actually applied (for tests / diagnostics).

    Runs at module import time on the live process environment. Pass
    ``raw`` explicitly to apply a different aggregate without touching
    ``EMMY_KNOBS`` (useful in tests).
    """
    if raw is None:
        raw = config.knobs_aggregate()
    applied: dict[str, str] = {}
    for key, value in parse_knob_spec(raw).items():
        # Individual per-knob env vars win — don't clobber an explicit
        # ``EMMY_BK=4`` with whatever the aggregate says.
        if config.set_knob(key, value, overwrite=False):
            applied[config.knob_var(key)] = value
    return applied


#: The scope prefix of a KERNEL pin, ``FAMILY@k_<hash>``: the family's pin for every kernel of that name — a
#: kernel's name is its exact identity (:func:`~emmy.compiler.wire.kernel_name`) — where a bare pin reaches every
#: kernel. A ``PLACE`` kernel pin may name a seam of that kernel after a ``/`` (``PLACE@k_<hash>/<seam>``).
KERNEL_SCOPE = "k_"


def kernel_scoped(key: str) -> bool:
    """Whether ``key`` is a kernel pin (:data:`KERNEL_SCOPE`) rather than a site-scoped or bare one."""
    return (axis_of(key) or "").startswith(KERNEL_SCOPE)


def pinned_kernel(key: str) -> str | None:
    """The name of the kernel the kernel pin ``key`` names, or ``None`` for a pin that names no kernel."""
    return (axis_of(key) or "").partition("/")[0] if kernel_scoped(key) else None


def kernel_pin(family: str, kernel: str) -> str | None:
    """The kernel pin of ``family`` that names the kernel called ``kernel``, or ``None``."""
    return next((value for key, value in _environ_pins(family) if axis_of(key) == kernel), None)


def family_pins(family: str, *, kernels: bool = False) -> tuple[tuple[str, str], ...]:
    """Live pins for one knob family, bare first and scoped pins in key order. Kernel pins
    (:data:`KERNEL_SCOPE`) name no site of every kernel, so a site reader skips them and reads its kernel's through
    :func:`kernel_pin`; ``kernels`` keeps them, for a check over every pin that was set."""
    return tuple((key, value) for key, value in _environ_pins(family) if kernels or not kernel_scoped(key))


def _environ_pins(family: str) -> tuple[tuple[str, str], ...]:
    import os  # noqa: PLC0415 — knob.py owns the ``EMMY_<KNOB>`` environment namespace

    family = family.upper()
    prefix = config.knob_var(family)
    pairs = []
    if prefix in os.environ:
        pairs.append((family, os.environ[prefix]))
    scoped = sorted(
        (family + "@" + name[len(prefix) + 1 :].lower(), value) for name, value in os.environ.items() if name.startswith(prefix + "@")
    )
    if family == "PLACE":
        for key, value in (*pairs, *scoped):
            _check_placement_pin(key, value)
    return tuple((*pairs, *scoped))


def _check_placement_pin(key: str, value: str) -> None:
    """Refuse a ``PLACE`` pin no seam can take: its value is ``fuse``, ``cut`` or ``keep``, and ``cut`` and ``keep``
    name their seam, so a bare one, or a kernel pin ``PLACE@k_<hash>`` with no seam after its ``/``, names none."""
    seam = (axis_of(key) or "").partition("/")[2] if kernel_scoped(key) else axis_of(key)
    if value not in {"fuse", "cut", "keep"} or (value != "fuse" and not seam):
        raise ValueError(f"bad PLACE pin {key}={value!r}; expected 'fuse', or 'cut' or 'keep' at a seam")


def parse_knob_spec(raw: str) -> dict[str, str]:
    """Parse the shared ``K1=V1,K2=V2`` knob-spec grammar (the ``EMMY_KNOBS``
    aggregate, ``run --ab``) into an ordered ``{NAME: value}`` dict — whitespace
    tolerated around an entry, empty entries skipped. A malformed entry (missing ``=``,
    an empty KEY, or whitespace inside the value, which is two pins written without
    their comma) raises ``ValueError``. Case is canonicalized per key part: the family
    (before any ``@``) uppercases, while the exact site (after it) lowercases — so
    ``stage@MAP.1/INNER=…`` pins ``STAGE@map.1/inner``, the route's own spelling."""
    out: dict[str, str] = {}
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"knob spec entry {entry!r} is missing '=' (expected KEY=VALUE)")
        key, _, value = entry.partition("=")
        key = key.strip()
        if not key:
            raise ValueError(f"knob spec entry {entry!r} has empty KEY")
        fam, at, element = key.partition("@")
        key = fam.upper() + (at + element.lower() if at else "")
        value = value.strip()
        if len(value.split()) > 1:
            raise ValueError(f"knob spec entry {entry!r} holds whitespace in its value (entries are separated by ',')")
        out[key] = value
    return out


# Splat ``EMMY_KNOBS`` once at import so every later per-knob reader
# (``config.knob_raw`` / ``config.int_env`` — knob.py is imported transitively
# by every pipeline pass) sees the individual ``EMMY_<NAME>`` keys.
apply_knobs_env()


# --- Rendering -------------------------------------------------------------

# Canonical display order for tuning knobs. The exact-site schedule codecs (``TILE@`` /
# ``REDUCE@`` / ``STAGE@``) lead, each family's keys sorted by site; the bare exact-name knobs
# follow in ``KNOB_ORDER``, unknown knobs last (alpha). Shared by the ``run --bench`` kernel table
# and the ``emmy eval`` tables so columns read stably.
_FAMILY_ORDER = ("PLACE@", "LAYOUT@", "TILE@", "REDUCE@", "STAGE@")
KNOB_ORDER = ("PLACE", "LAYOUT", "WORK", "TILE", "REDUCE", "STAGE")
_KNOB_RANK = {k: i for i, k in enumerate(KNOB_ORDER)}

# The complete classic families emitted at every semantic leaf. Node and edge families are always
# site-keyed; kernel families are bare.
SCHEDULE_FAMILIES = ("WORK", "TILE", "REDUCE", "STAGE", "RASTER")
KERNEL_DECISION_FAMILIES = ("PLACE", "LAYOUT", *SCHEDULE_FAMILIES)


def consume_kernel_row(knobs: dict) -> dict:
    """``knobs`` with every decision taken on the kernel it came from removed — every kernel decision family
    (``PLACE`` plus the schedule families).

    A rule that splits a kernel calls this on the pieces it mints. What it takes out is the row the kernel being
    replaced was scheduled with: a piece is a brand-new kernel and is scheduled on its own, from its own body.

    It leaves any knob outside those families that the rewrite computed for the piece itself."""
    return {k: v for k, v in knobs.items() if family_of(k) not in KERNEL_DECISION_FAMILIES}


def schedule_pin_fingerprint(kernel: str | None = None) -> tuple[tuple[str, str], ...]:
    """Every live env pin the schedule enumeration can read, as sorted ``(env var, value)`` pairs spelled as
    the scheduler's catalog arm reads them: the :data:`SCHEDULE_FAMILIES` pins (bare and ``@``-keyed) as
    set, each restricting a domain, and the atom gates by effect — one ``"1"`` entry per gate
    ``space.precision_policy`` resolves ON (``space.ATOM_GATES``, under their ``FAST_MATH`` umbrella), nothing for
    a gate OFF. Unset gates follow the enabled FAST_MATH default.
    The scheduler folds this into its schedule-space stamp, which also seeds a budgeted pool's draw:
    equivalent effective gates share a stamp regardless of how the pins spell them.
    Given the name ``kernel`` of the one kernel being stamped, a kernel pin naming another kernel is left
    out: that kernel never reads it, so it must not re-seed that kernel's draw and move an unpinned pick.
    The environ scan is this module's to make — the ``EMMY_<KNOB>`` namespace is knob.py-owned (the one
    exception to ``config.py``'s env ownership), and the ``@``-keyed pins land there via the ``EMMY_KNOBS`` splat."""
    import os  # noqa: PLC0415 — the one environ read outside ``config``, per the ownership note above

    from emmy.compiler.pipeline.search.space import ATOM_GATES, precision_policy  # noqa: PLC0415

    prefixes = tuple(config.knob_var(name) for name in SCHEDULE_FAMILIES)
    pins = [(var, val) for var, val in os.environ.items() if any(var == p or var.startswith(p + "@") for p in prefixes)]
    if kernel:
        pins = [(var, val) for var, val in pins if pinned_kernel(_pin_key(var)) in (None, kernel)]
    pins.extend((ATOM_GATES[flag].env, "1") for flag, allowed in precision_policy().items() if allowed)
    return tuple(sorted(pins))


def _pin_key(var: str) -> str:
    """The knob key the env var ``var`` pins (``EMMY_TILE@K_…`` → ``TILE@k_…``)."""
    family, at, element = var[len(config.knob_var("")) :].partition("@")
    return family + at + element.lower()


def knob_sort_key(name: str) -> tuple[int, str]:
    """Sort key: scoped keys first (by family in :data:`_FAMILY_ORDER`, then scope), then the
    codec knobs in :data:`KNOB_ORDER`, unknown knobs last (alpha)."""
    for i, prefix in enumerate(_FAMILY_ORDER):
        if name.startswith(prefix):
            return (i, name[len(prefix) :])
    return (len(_FAMILY_ORDER) + _KNOB_RANK.get(name, len(KNOB_ORDER)), name)


def tuning_knob_items(knobs: dict) -> list[tuple[str, str]]:
    """The filtered, canonically-ordered ``(name, str(value))`` tuning knobs —
    the tuning-knob view, as items so callers can
    build aligned columns. A boolean knob is a regime pin, not a tuning knob, and is dropped; the rest is sorted by
    :func:`knob_sort_key`. The unified
    ``TILE`` output-fragment knob is one column for both the scalar and warp tiers
    (the value self-describes), so there are no tier-foreign OFF knobs to hide.

    Keys render as stored. A scoped key already names its site by its route, so this view performs no aliasing or
    scope collapse."""
    rendered: list[tuple[str, str]] = []
    for k, v in knobs.items():
        knob = get(k)
        if knob is not None and knob.type is KnobType.BOOL:
            continue
        rendered.append((k, str(v)))
    return sorted(rendered, key=lambda kv: knob_sort_key(kv[0]))


def canonical_row_key(knobs: dict) -> tuple[tuple[str, str], ...]:
    """Content-based ORDER over candidate knob rows — the :func:`tuning_knob_items`
    view as a comparable tuple. Every deploy pick (model argmin, measured-evidence
    argmin, golden realization) breaks score / µs ties with this key, so the selected
    variant is a function of the candidates' CONTENT, never of their enumeration
    order. Without it, a tie falls to whichever leaf a fork emitted first — an order
    that can shift across processes — and the deployed kernel flips boot to boot (the
    2026-07 gemma-4 5090 image's bimodal cubin set: the offline prior scored 8
    same-featurized tiles identically at the drifted m16 forks, and emission order
    chose among them)."""
    return tuple(tuning_knob_items(knobs))


def schedule_row_key(knobs: dict) -> tuple[tuple[str, str], ...]:
    """The schedule families of a row, as a comparable tuple — what a kernel's schedule decision is
    RECORDED as. :func:`schedule_match_key` is what two such rows are compared by.

    A recorded row legitimately carries later forks' knobs too (the
    kernel-stage policy BOOLs); those are separate decisions at separate forks and
    never part of THIS fork's identity. Structural branch prefixes pass through this helper while
    matching a complete leaf, so validation belongs at recording and leaf-construction boundaries."""
    return canonical_row_key({k: v for k, v in knobs.items() if family_of(k) in SCHEDULE_FAMILIES})


def schedule_match_key(knobs: dict) -> tuple[tuple[str, str], ...]:
    """:func:`schedule_row_key` without its OFF anchors — the projection two rows are compared as
    the SAME schedule by.

    The two sides of that comparison are written in different spellings. A resolved kernel carries
    every declared OFF value, because the pipeline stamps them at the pass boundary
    (:func:`apply_off_defaults`), and that is the row a recording is taken from. A fork offers its
    leaves in the codec's spelling, which keys only the families the kernel's own sites give it. So
    the same schedule is spelled with different anchors depending on which side names it, and an
    anchor carries no schedule content either way — it records a pass that declined. Comparing the
    spellings exactly is what left two thirds of the recorded golden rows matching nothing.

    Recording keeps the anchors: a forkless kernel's row IS its OFF anchors; a kernel that never
    carried one records an empty row, read as the fused, unsplit arm of the kernel it names."""
    return tuple((key, value) for key, value in schedule_row_key(knobs) if not is_off_value(family_of(key), value))


def carries(keys: Iterable[str], key: str) -> bool:
    """Whether a kernel that spells ``keys`` has the site ``key`` names: the key itself, or, for a bare family key,
    some site of the family. The key set alone answers it, so a schedule tree can ask it before it builds a leaf."""
    family = family_of(key)
    return any(have == key or (key == family and family_of(have) == family) for have in keys)


def realizes(carried: Mapping[str, object], key: str, value) -> bool:
    """Whether a kernel whose knobs are ``carried`` realizes the schedule knob ``key=value``: THE reading of a schedule
    knob against a kernel, which the evidence pick asks of each knob a measured row names
    (:func:`evidence_row_vouches`) and the gate a pinned row is held to asks of each knob it pins
    (``pins.unreproducible_pin_flag``), so a row no compile realizes is no evidence either. A key the kernel carries
    realizes its own value. A bare key on a kernel that spells the family per site is a disjunction, as a bare pin
    is: one site carries the value and every other is OFF (a bare OFF stamp beside the sites is an anchor). A key
    that names a site the kernel does not carry (:func:`carries`) realizes only OFF, which names no schedule: a row
    measured at a site the kernel has lost is not the kernel this compile builds."""
    family = family_of(key)
    sites = [str(have) for name, have in carried.items() if key == family and name != family and family_of(name) == family]
    if sites:
        want = str(value)
        return want in sites and all(have == want or is_off_value(family, have) for have in sites)
    if key in carried:
        return values_equal(key, value, carried[key])
    return is_off_value(family, value)


def evidence_row_vouches(cand_tun: dict, row_tun: dict) -> bool:
    """Whether a measured evidence row vouches for a candidate: the candidate realizes every schedule knob the row
    names (:func:`realizes`), and agrees with every other knob both name. Any other knob the candidate decides is
    free in the row (a later pass decides it), and so is a later fork's knob the row names and the candidate does not
    carry."""
    return all(
        realizes(cand_tun, key, value)
        if family_of(key) in SCHEDULE_FAMILIES
        else key not in cand_tun or values_equal(key, value, cand_tun[key])
        for key, value in row_tun.items()
    )


def complete_kernel_row(knobs: dict) -> dict[str, str]:
    """Return one realized kernel row in key order, refusing a malformed one.

    Which keys a row spells is the kernel's: :class:`ClassicScheduleCodec` keys a row off the sites whose offer has
    more than one value, so a site with one value, a kernel with no contraction, and a state's site addressed by its
    content are all its business. This recording boundary holds the context-free half: the kernel families are
    bare, and every value is one its family can take.
    """
    out = dict(tuning_knob_items(knobs))
    for key, value in out.items():
        family, separator, _ = key.partition("@")
        if family in {"WORK", "RASTER"} and separator:
            raise ValueError(f"classic kernel family {family} must be bare, got {key}")
        if family in SCHEDULE_FAMILIES:
            validate_family_value(key, value)
    return dict(sorted(out.items(), key=lambda item: knob_sort_key(item[0])))
