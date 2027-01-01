"""Fork interface + implementations: the deferred fork options the search engine ranks and resolves.

:class:`Fork` is the interface — ``knobs``, ``is_leaf``, ``expand()``, and the descent hooks ``narrow`` /
``admits``. Two implementations hold their producer's state as data: :class:`DeferredFork`, a leaf whose selected
``Op`` / ``Graph`` is built on expansion (what the cut and split passes offer, and what the search lifts a concrete
option into), and the lazy schedule tree — :class:`_ScheduleTree` with its :class:`_ScheduleFork` prefixes — that
``schedule.py`` builds over a semantic ``ScheduleContext``, whose leaves are its ``ScheduleLeaf``. Siblings are
emitted in grouping order — RANKING IS SEARCH POLICY: the policies rank the frontier with the online prior (Forks
carry no score).

The engine in ``pipeline.py`` consumes ``fork.knobs`` flat (it doesn't walk ancestors): branch Forks pin their
decided slice of the row, leaves carry the whole row. :func:`iter_leaves` and :func:`leaf_for` walk any option
sequence; ``ForkPoint`` wraps them for an offer.
"""

from __future__ import annotations

import os
import random
import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from multiprocessing import current_process, get_context
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph
    from emmy.compiler.ir.base import Op

from emmy import config
from emmy.compiler.ir.schedule import Schedule, ScheduleContext, ScheduleRefused, schedule
from emmy.compiler.pipeline.knob import SCHEDULE_FAMILIES, carries, evidence_row_vouches, family_of, is_off_value, values_equal


class Fork(ABC):
    """Interface for a deferred fork option.

    Two flavors share the interface:

    - **Branch Fork** (``is_leaf=False``) — produced explicitly by a rule's
      ``rewrite()`` to spawn a hierarchical fork point. ``expand()`` returns
      the next level of options (more Forks, concrete leaves, or a mix); the
      decide callback walks them (:func:`iter_leaves`).
    - **Leaf Fork** (``is_leaf=True``) — wraps one concrete ``Op`` /
      ``Graph`` rewrite. ``expand()`` returns ``[option]`` (one element);
      ``Run.resolve`` invokes it once at resolve time to retrieve the leaf
      and apply it.

    ``knobs`` is the knob-delta this Fork pins (the variant identity the
    perf DB and the prior key on, read without expanding). Ranking is the
    decide callback's job: it ranks the leaves with measured evidence and the
    :class:`~emmy.compiler.pipeline.search.prior.Prior` (greedy
    ``mean_score`` argmin). Forks carry no score of their own; siblings are
    emitted in grouping order and the no-prior fallback is that emission
    order."""

    knobs: dict
    is_leaf: bool = False
    structural: bool = False
    #: The enumeration's minted pool identity, carried by every node of a schedule tree
    #: (the schedule adapter mints it from the variant key + hints + pins +
    #: split receipt + spelled key vocabulary). ``None`` for forks outside a schedule enumeration.
    #: Consumers key memoized decisions on THIS, never on a re-derived identity.
    pool_id: str | None = None
    #: Upper bound on the enumeration's leaf count (Π of the per-node option tuples × the RASTER
    #: fan-out — legality only shrinks it), carried the same way. ``None`` outside a schedule
    #: enumeration. The greedy cold-pool budget triggers on this without walking anything.
    pool_bound: int | None = None

    @abstractmethod
    def expand(self) -> list[Op | Graph | Fork]: ...

    def sample_child(self, rng: random.Random) -> Op | Graph | Fork | None:
        """One option below this branch, drawn uniformly, or ``None`` when it has none — the step of a random
        descent (:func:`descent_sample`). The default expands the branch and draws; a branch that can draw
        without expanding (a schedule prefix, whose context draws one extension) overrides it."""
        kids = self.expand()
        return rng.choice(kids) if kids else None

    def narrow(self, row: Mapping) -> Fork:
        """This branch with its enumeration re-sourced to ``row`` where it can be: a schedule
        root offers the row's values at the sites the row names. The default is the branch itself —
        a tree with no enumeration behind it descends as it is."""
        return self

    def admits(self, row: Mapping) -> bool:
        """Whether a knob ``row`` — complete, or partial with the undecided knobs absent — can lie
        below this branch: every knob the branch has decided agrees with the row. The one descent
        rule for a row that names a leaf (the decision memo's replay, the evidence pick's direct
        descent to a measured row). The base reading is value equality; a tree whose branches
        carry a prefix of the leaf's spelling or a level's projection of it refines it."""
        return all(name not in row or values_equal(name, row[name], value) for name, value in self.knobs.items())


@dataclass(frozen=True)
class DeferredFork(Fork):
    """A lazy concrete leaf whose selected ``Op`` or ``Graph`` is built on expansion."""

    materialize: Callable[[], Op | Graph]
    knobs: dict = field(default_factory=dict)
    structural: bool = False
    #: What ``Match.output`` becomes when this arm is spliced: each buffer of the kernel the arm's
    #: fragment replaces, mapped to the fragment output that takes it over. Set where the arm is
    #: enumerated and applied by the engine, so an arm built on a forked worker — whose builder's
    #: match the parent never sees — reconnects the kernel's buffers like one built in process.
    #: ``None`` for an op rebind, and for a builder that sets the match's output itself.
    output: dict[str, str] | None = None
    #: The kernels a cut leaves, as the shapes of buffers each writes and of those it reads that the cut adds: a pick
    #: reads them to know, ahead of the build, that no measured kernel can price the cut (``db.can_price``). ``None`` for
    #: an arm whose kernels are not known so.
    leaves_kernels: Callable[[], tuple] | None = None
    is_leaf = True

    def expand(self) -> list[Op | Graph | Fork]:
        # Built once per arm: the route and placement readers each expand the same arm.
        if "_built" not in self.__dict__:
            object.__setattr__(self, "_built", self.materialize())
        return [self.__dict__["_built"]]


#: How many extensions a sampled child draws before giving the branch up as dead: a pick the composition
#: refuses is rare (the frontier was filtered for it), so a run of them means the prefix has nothing to offer.
_REFUSED_PICK_DRAWS = 4


@dataclass(frozen=True)
class _ScheduleTree:
    """Shared callbacks and identity for one generic lazy schedule tree."""

    branch_knobs: Mapping
    row_delta: Callable[[ScheduleContext, ScheduleContext], Mapping]
    leaf: Callable[[Schedule], Fork]
    pool_id: str
    exact: Callable[[Mapping[str, str]], Fork | None] | None = None
    exact_keys: frozenset[str] | None = None

    def step(self, context: ScheduleContext, row: Mapping) -> list[Fork]:
        """Every extension of ``context``, composed by the generic driver, as a child of the prefix spelling ``row``."""
        return [self.child(context, row, composed) for composed in schedule(context, recursive=False)]

    def child(self, context: ScheduleContext, row: Mapping, composed: ScheduleContext | Schedule) -> Fork:
        """One composed extension of ``context`` as a child: a complete schedule becomes a leaf, a context the next
        prefix carrying ``row`` plus what the step decided. The one place a child is built, for the walk
        (:meth:`step`) and the draw (``_ScheduleFork.sample_child``)."""
        if isinstance(composed, Schedule):
            return self.leaf(composed)
        return _ScheduleFork(self, composed, {**row, **self.row_delta(context, composed)})


@dataclass(frozen=True)
class _ScheduleFork(Fork):
    """One immutable prefix in a generic lazy schedule tree."""

    tree: _ScheduleTree
    context: ScheduleContext
    row: Mapping

    @property
    def knobs(self) -> dict:
        return {**self.tree.branch_knobs, **self.row}

    @property
    def pool_id(self) -> str:
        return self.tree.pool_id

    @property
    def pool_bound(self) -> int:
        return self.context.problem.bound

    def expand(self) -> list[Fork]:
        return self.tree.step(self.context, self.row)

    def sample_child(self, rng: random.Random) -> Fork | None:
        """One child drawn without expanding: the context draws one compatible extension
        (:meth:`ScheduleContext.random_step`), composed by :meth:`_ScheduleTree.child` as the walk composes
        every extension. A pick the composition refuses is drawn again, as the walk skips such a pick; ``None``
        is a dead end the descent restarts from."""
        for _ in range(_REFUSED_PICK_DRAWS):
            try:
                composed = self.context.random_step(rng)
            except ScheduleRefused:
                continue
            if composed is None:
                return None
            return self.tree.child(self.context, self.row, composed.schedule if composed.schedule.kernel is not None else composed)
        return None

    def narrow(self, row: Mapping) -> Fork:
        """The root of a schedule tree re-sourced to ``row``: its problem offers the row's values at
        the sites the row names, so the descent below it instantiates one path. A branch below the
        root has decided sites already and descends as it is."""
        if self.row or self.context.schedule.nodes or self.context.schedule.kernel is not None:
            return self
        return replace(self, context=self.context.narrowed(row))

    def admits(self, row: Mapping) -> bool:
        """A schedule branch spells each decided knob as the PREFIX of what its leaves will spell
        (``w2x2`` before ``w2x2+p1``, ``…/f2x2`` before ``…/f2x2/k2``; an OFF default ``''`` before
        anything), so the row's value must extend the branch's value at a segment boundary. A
        site the row names only by its bare family key reads as a bare pin does
        (``evidence_row_vouches``): the site may be OFF or carry the value, never another — pruned
        here so a row that names no leaf costs O(path), not the pool.

        The prefix reading has one exception, and leaving it out cost the pool bound it advertises:
        every string extends the empty one, so an OFF already in ``row`` admitted every request and
        the descent only failed at leaf matching. One such site doubles the work and these kernels
        carry dozens. The claim is only about the EMPTY spelling — a field in ``row`` is one the
        codec emitted, not necessarily one whose spelling is complete (``WORK`` still grows its
        producer band there) — and an emitted empty never fills in later: the classic codec writes a
        site's node and edge values when that site advances, and an unclaimed inventory stays
        ``None`` rather than spelling ``Work()``. An OFF merely INHERITED through ``branch_knobs``
        is a pin, not a decision, and still admits, as does a bare family key — a bare pin permits
        OFF.

        A row that names a schedule at a site no leaf of the tree spells (``carries``, over the codec's keys and the
        branch's) is admitted by none: no leaf realizes it (``evidence_row_vouches``), and leaving it to the leaves
        would walk the whole narrowed pool to learn that."""
        if self.tree.exact_keys is not None:
            spelled = self.tree.exact_keys | self.knobs.keys()
            for name, value in row.items():
                family = family_of(name)
                if family in SCHEDULE_FAMILIES and not carries(spelled, name) and not is_off_value(family, value):
                    return False
        for name, value in self.knobs.items():
            family = name.split("@", 1)[0]
            if name in row:
                want = str(row[name])
                if name in self.row and not str(value) and want:
                    return False
            elif name != family and family in row:
                want = str(row[family])
            else:
                continue
            have = str(value)
            # A cooperative reduce's ``t<coop>`` grows to the packed ``t<coop>x<cells>`` at the kernel site.
            grows = (have + "/", have + "+", have + "x") if family == "WORK" and "x" not in have else (have + "/", have + "+")
            if have and want != have and not want.startswith(grows):
                return False
        return True


def schedule_forks(
    context: ScheduleContext,
    *,
    branch_knobs: Mapping,
    row_delta: Callable[[ScheduleContext, ScheduleContext], Mapping],
    leaf: Callable[[Schedule], Fork],
    pool_id: str,
    exact: Callable[[Mapping[str, str]], Fork | None] | None = None,
    exact_keys: frozenset[str] | None = None,
) -> list[Fork]:
    """Represent any schedule context as a lazy pipeline Fork tree: one unexpanded root, so
    nothing is enumerated until a consumer expands it — or narrows it to a row first."""
    tree = _ScheduleTree(dict(branch_knobs), row_delta, leaf, pool_id, exact, exact_keys)
    return [_ScheduleFork(tree, context, {})]


def exact_schedule_leaf(
    options: Sequence[Op | Graph | Fork], row: Mapping[str, str], required_keys: frozenset[str]
) -> tuple[frozenset[str], Fork | None] | None:
    """Decode one complete row through an unsampled semantic schedule without enumerating it.

    ``None`` means the options are not the single root made by :func:`schedule_forks`. The declared
    key set accompanies an exact hit or miss so a strict replay can distinguish stale site names.
    This does not change :meth:`Fork.admits`: partial rows elsewhere may carry keys for later forks.
    """
    roots = [option for option in options if isinstance(option, _ScheduleFork)]
    if len(roots) != 1 or len(options) != 1 or roots[0].tree.exact is None or roots[0].tree.exact_keys is None:
        return None
    root = roots[0]
    keys = root.tree.exact_keys
    if not required_keys <= keys:
        return keys, None
    return keys, root.tree.exact({key: str(value) for key, value in row.items() if key in keys})


def descent_sample(options: Sequence[Op | Graph | Fork], *, draw: int, seed: object, skip: Callable | None = None) -> list:
    """Up to ``draw`` complete leaves drawn by seeded uniform descents through the lazy tree — a child at
    random at every branch (:meth:`Fork.sample_child`, which a schedule prefix answers without expanding), so
    the draw reaches every level's values the way an emission-order prefix never does and costs the options
    it tries rather than the frontiers it passes. Dead ends (a branch with no child — legality killed the
    subtree) and leaves ``skip`` refuses retry, up to four attempts per row. Duplicates are kept; the caller
    decides whether a repeat matters. The draw is a pure function of the tree, ``draw`` and ``seed``."""
    rng = random.Random(str(seed))
    sample: list = []
    attempts = 4 * draw
    while len(sample) < draw and attempts > 0:
        attempts -= 1
        option = rng.choice(options)
        dead = False
        while isinstance(option, Fork) and not option.is_leaf:
            option = option.sample_child(rng)
            if option is None:
                dead = True
                break
        if dead or (skip is not None and skip(option)):
            continue
        sample.append(option)
    return sample


#: The seeded pieces a parallel draw is cut into — fixed, so the rows do not depend on the worker count.
_DRAW_CHUNKS = 64


def _draw_chunk(tree: tuple, job: tuple[str, int]) -> list[dict]:
    (options, skip), (seed, draw) = tree, job
    return [leaf_knobs(leaf) for leaf in descent_sample(options, draw=draw, seed=seed, skip=skip)]


def parallel_descent_rows(
    options: Sequence[Op | Graph | Fork], *, draw: int, seed: object, skip: Callable | None = None, workers: int = 1
) -> list[dict]:
    """The knob rows of :func:`descent_sample` cut into :data:`_DRAW_CHUNKS` pieces, each seeded on ``seed`` and
    its index and drawn on up to ``workers`` forked processes. The rows are a pure function of the tree, ``draw``
    and ``seed``, whatever ``workers`` is; ``1`` draws every piece in this process. A worker returns rows, not
    leaves: the lazy tree cannot cross a process boundary, so the caller builds only the leaf it picks."""
    jobs = [(f"{seed}/{i}", draw // _DRAW_CHUNKS + (i < draw % _DRAW_CHUNKS)) for i in range(_DRAW_CHUNKS)]
    chunks = forked(_draw_chunk, [job for job in jobs if job[1]], workers, shared=(options, skip))
    return [row for chunk in chunks for row in chunk]


#: The ``shared`` value of the :func:`forked` call whose pool is running: set before the fork, so the children inherit
#: it, never pickled.
_SHARED: object = None


def _apply(fn: Callable, job: object) -> object:
    return fn(_SHARED, job)


def forked(fn: Callable, jobs: Sequence, workers: int, *, shared: object = None) -> list:
    """``fn(shared, job)`` for each of ``jobs``, on up to ``workers`` forked processes that inherit this process's
    memory — the fork is the point: the children read ``shared`` (a lazy tree, the kernels of a file) as the parent
    holds it, never pickled, and send back only results. A child runs on one worker
    (``config.set_workers``), so a compile it runs draws in-process. One worker runs the jobs here, and so does a
    daemonic process, which may not start children (a vLLM worker compiling a kernel with no evidence draws its
    cold pool in place). The workers are also capped by memory (:func:`_copies_that_fit`)."""
    global _SHARED  # noqa: PLW0603 — the fork seam, set and restored here
    workers = min(workers, len(jobs), _copies_that_fit())
    if workers <= 1 or current_process().daemon:
        return [fn(shared, job) for job in jobs]
    previous, _SHARED = _SHARED, shared
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*fork.*", category=DeprecationWarning)
            context = get_context("fork")
            with ProcessPoolExecutor(workers, mp_context=context, initializer=config.set_workers, initargs=(1,)) as pool:
                return list(pool.map(partial(_apply, fn), jobs))
    finally:
        _SHARED = previous


def _copies_that_fit() -> int:
    """How many forked copies of this process the available memory holds: the machine's, or what the memory limit
    of the control group the process runs in leaves, whichever is less (:func:`_room_in_cgroup`). A child shares the
    parent's pages until it writes one, and over a long job Python's reference counts write most of them, so each
    child is counted at the parent's private resident memory (file-backed pages, the shared libraries, stay
    shared)."""
    try:
        meminfo = Path("/proc/meminfo").read_text()
        available = int(re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.MULTILINE)[1]) * 1024
        _, resident, shared, *_ = (int(pages) * os.sysconf("SC_PAGE_SIZE") for pages in Path("/proc/self/statm").read_text().split())
    except (OSError, TypeError, ValueError):  # no /proc: not Linux
        return os.cpu_count() or 1
    room = _room_in_cgroup()
    return max(1, (available if room is None else min(available, room)) // max(resident - shared, 1))


def _room_in_cgroup(root: Path = Path("/sys/fs/cgroup"), membership: Path = Path("/proc/self/cgroup")) -> int | None:
    """What the memory limits of this process's control group and of each group above it leave, the least of them
    (cgroup v2's ``memory.max`` less ``memory.current``); ``None`` where no group sets one. A job under a limit (a
    CI runner's service, a systemd scope) sees the whole machine's memory in ``/proc/meminfo``."""
    try:
        group = next(line[3:] for line in membership.read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    room = None
    for path in (root / group.lstrip("/"), *(root / group.lstrip("/")).parents):
        try:
            limit = (path / "memory.max").read_text().strip()
            if limit != "max":
                left = int(limit) - int((path / "memory.current").read_text())
                room = left if room is None else min(room, left)
        except (OSError, ValueError):
            pass
        if path == root:
            break
    return room


#: The facts of a kernel an arm leaves that the pick reads of every arm — its derived body, its exact identity and
#: its ``S_*`` stamps — named by the ``__dict__`` entries that memoize them on the kernel. ``TileOp.__getstate__``
#: pickles stored fields only, so a worker sends them back beside the arm and the parent puts them where the
#: kernel's own computation would.
_PIECE_FACTS = ("loop_body", "_typed_identity", "_stamps")


def _piece_facts(built: object, identities: bool) -> dict[str, dict]:
    """The :data:`_PIECE_FACTS` of every kernel the built arm leaves, computed where the arm is built: a kernel-set
    pick over a hundred arms featurizes each arm's pieces and, with a measurement in scope (``identities``), prices
    and checks them by exact identity, and each of those lowers the piece again when it runs on the one parent
    process. With none in scope only the arm the pick takes is ever asked its identities, so none is computed here."""
    from emmy.compiler.graph import Graph  # noqa: PLC0415
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline.search.features import stamps  # noqa: PLC0415
    from emmy.compiler.wire import kernel_identity  # noqa: PLC0415

    if not isinstance(built, Graph):
        return {}
    facts = {}
    for node_id, node in built.nodes.items():
        if isinstance(node.op, TileOp):
            # The piece bound to the fragment's buffers, as every reader binds it: a minted piece carries no io, and
            # the refresh is a copy, so the facts live on the bound op the node now holds and a reader's own
            # refresh returns it unchanged.
            node.op = node.op.with_io(built, node)
            stamps(node.op)
            if identities:
                kernel_identity(node.op)
            facts[node_id] = {name: node.op.__dict__[name] for name in _PIECE_FACTS if name in node.op.__dict__}
    return facts


class ArmLeftOut(UserWarning):
    """An offered arm could not be built and is no candidate. That is a fault of the compiler, so the suite turns this
    warning into an error (``pyproject.toml``); a user's compile goes on with the other arms."""


def left_out(kernel: str, knobs: Mapping, refused: Exception | str) -> None:
    """Warn that the arm ``knobs`` of the kernel named ``kernel`` cannot be built, for the reason ``refused``."""
    taken = " ".join(f"{key}={value}" for key, value in knobs.items() if value != "fuse")
    warnings.warn(ArmLeftOut(f"{kernel}: {taken} is left out, its kernels cannot be built: {refused}"), stacklevel=2)


def _expand_arm(shared: tuple[Sequence[DeferredFork], bool], index: int) -> tuple[Op | Graph | Fork | None, dict[str, dict] | str]:
    from emmy.compiler.ir.loop.assembly import NotSupported  # noqa: PLC0415

    arms, identities = shared
    try:
        built = arms[index].expand()[0]
        return built, _piece_facts(built, identities)
    except (NotSupported, ValueError) as refused:
        return None, str(refused)


def parallel_expand(arms: Sequence[DeferredFork], *, workers: int = 1, identities: bool = True, kernel: str = "") -> list[DeferredFork]:
    """Build every unbuilt arm of ``arms`` — a kernel-set fork's cuts, each a splice of the parent ``kernel`` — and
    return those that can be built: one the compiler refuses is left out with a warning (:class:`ArmLeftOut`), once. An
    arm a pin took is the only one of its fork and is not ranked, so its refusal stops the compile where it is applied.
    They are built on up to ``workers`` forked processes, so a pick that ranks them all pays one arm's wall time per worker
    rather than their sum. A worker returns what the arm's own expansion builds, with the facts of the kernels it leaves
    (:func:`_piece_facts`; their exact identities only where the caller reads every arm's, ``identities``), and the
    parent memoizes both exactly where :meth:`DeferredFork.expand` and the kernels' own computations would, so every
    later reader finds them. Nothing else crosses back: what the arm's splice needs besides the fragment rides the
    arm (:attr:`DeferredFork.output`)."""
    pending = [index for index, arm in enumerate(arms) if not arm.__dict__.keys() & {"_built", "_left_out"}]
    built = forked(_expand_arm, pending, workers, shared=(arms, identities))
    for index, (value, facts) in zip(pending, built, strict=True):
        if value is None:
            object.__setattr__(arms[index], "_left_out", True)
            left_out(kernel, arms[index].knobs, facts)
            continue
        object.__setattr__(arms[index], "_built", value)
        for node_id, known in facts.items():
            value.nodes[node_id].op.__dict__.update(known)
    return [arm for arm in arms if "_built" in arm.__dict__]


def iter_leaves(options: Iterable[Op | Graph | Fork]) -> Iterator[Op | Graph | Fork]:
    """Yield complete leaves depth-first without retaining the expanded tree or Python stack."""
    stack = [iter(options)]
    while stack:
        try:
            option = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(option, Fork) and not option.is_leaf:
            stack.append(iter(option.expand()))
        else:
            yield option


#: The pieces a parallel walk is cut into before it forks: enough that uneven subtrees still fill every worker.
_WALK_PIECES = 256


def _walk_piece(trees: Sequence[Op | Graph | Fork], piece: range) -> list[dict]:
    return [leaf_knobs(leaf) for leaf in iter_leaves(trees[piece.start : piece.stop])]


def parallel_leaf_rows(options: Iterable[Op | Graph | Fork], *, workers: int = 1) -> list[dict]:
    """The knob rows of every leaf, in :func:`iter_leaves` order, walked on up to ``workers`` forked processes. The
    tree is expanded level by level here, each fork replaced in place by its children so the order holds, until
    it is at least :data:`_WALK_PIECES` subtrees wide; they are cut into that many runs, each walked whole by one
    worker. A worker returns rows, not leaves, as a draw does (:func:`parallel_descent_rows`)."""
    trees = list(options)
    while len(trees) < _WALK_PIECES and any(isinstance(o, Fork) and not o.is_leaf for o in trees):
        trees = [child for o in trees for child in (o.expand() if isinstance(o, Fork) and not o.is_leaf else [o])]
    run = -(-len(trees) // _WALK_PIECES) or 1
    chunks = forked(_walk_piece, [range(i, min(i + run, len(trees))) for i in range(0, len(trees), run)], workers, shared=trees)
    return [row for chunk in chunks for row in chunk]


def leaf_for(options: Sequence[Op | Graph | Fork], row: Mapping, *, skip: Callable[[dict], bool] | None = None):
    """The first leaf a (possibly partial) knob ``row`` vouches for, as ``(leaf, its knobs)``, or
    ``None``. A schedule root is first narrowed to the row (:meth:`Fork.narrow`), so its
    enumeration offers the row's values at the sites the row names and the descent below it is
    one path; every branch is descended only when it admits the row (:meth:`Fork.admits`).
    ``skip`` drops a leaf by its knobs (a blocklisted tile). The one descent the evidence pick,
    the decision memo's replay and the golden replay share."""
    for option in options:
        if isinstance(option, Fork) and not option.is_leaf:
            if option.admits(row):
                found = leaf_for(option.narrow(row).expand(), row, skip=skip)
                if found is not None:
                    return found
            continue
        knobs = leaf_knobs(option)
        if skip is not None and skip(knobs):
            continue
        if evidence_row_vouches({key: str(value) for key, value in knobs.items()}, row):
            return option, knobs
    return None


def leaf_knobs(leaf: Op | Graph | Fork) -> dict:
    """A leaf's complete knob row: a leaf ``Fork`` carries it as ``knobs``; a concrete ``Op``
    carries its own; a ``Graph`` splice has no single row (scored structurally, never by knobs) —
    empty."""
    from emmy.compiler.graph import Graph  # noqa: PLC0415

    if isinstance(leaf, Fork):
        return dict(leaf.knobs)
    return dict(getattr(leaf, "knobs", None) or {}) if not isinstance(leaf, Graph) else {}
