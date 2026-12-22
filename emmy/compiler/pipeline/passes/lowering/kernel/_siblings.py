"""The statements of one scope, read by their ordering constraints rather than their positions.

Where two statements stand tells a pass little about whether it may bring them together: an unrolled body interleaves
each element's load with its arithmetic, and the optimization every kernel body takes can move a value between them.
A pass that fuses statements asks the scope instead. Statements can become one when no other statement must stand between
them under the scope's ordering constraints (:func:`~emmy.compiler.ir.stmt.ordering_constraints`); the fused scope is written back
in an order that keeps every constraint: each statement as early as its constraints allow, in its old order.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Collection, Iterable

from emmy.compiler.ir.kernel.ir import Sync
from emmy.compiler.ir.stmt import Body, Loop, Statement, ordering_constraints
from emmy.compiler.pipeline.passes.tile._fromloop import same_position


def with_barriers(stmts: Iterable[Statement], spread: Callable[[Statement], bool], buffers: Collection[str]) -> list[Statement]:
    """``stmts``, the statements of one scope every thread of a block runs, with a barrier ahead of each one that
    reads one of ``buffers`` (:func:`own_buffers`) an earlier statement ``spread`` over the block's threads wrote:
    another thread may have written the cell it reads. A kernel that keeps a value stores a buffer in one loop and
    loads it in the next. A loop whose rounds run in order is fenced inside too."""
    out: list[Statement] = []
    written: set[str] = set()
    for stmt in stmts:
        if in_order(stmt):
            # Every thread runs every round. A round's statements are fenced like the scope's, and a barrier ends
            # the round, since the next one loads what any thread stored in this one.
            stmt = stmt.with_bodies((Body((*with_barriers(stmt.body, spread, buffers), Sync())),))
        if written & loaded(stmt):
            out.append(Sync())
            written.clear()
        out.append(stmt)
        if spread(stmt):
            written |= stored(stmt) & set(buffers)
    return out


def own_buffers(stmts: Iterable[Statement], outputs: Iterable[str]) -> tuple[str, ...]:
    """The buffers of ``outputs``, in their order, that ``stmts`` store and load again: each a buffer of the kernel's
    own (``TileOp.own_buffers`` on the term), a value it keeps or a state whose steps it runs itself. A shared-memory
    slab is no output: the tier that stages into it places its own barriers."""
    stmts = tuple(stmts)
    written, read = set().union(*map(stored, stmts)), set().union(*map(loaded, stmts))
    return tuple(name for name in outputs if name in written and name in read)


def in_order(stmt: Statement) -> bool:
    """Whether ``stmt`` is a loop whose rounds run in order: a state stored at one round and loaded at the next
    (``Loop.reads_back``), or the loop around a state's steps where a round loads what another stored (each column's
    steps read column 0). No thread of a block may take a round for itself: every thread runs every round."""
    return isinstance(stmt, Loop) and (stmt.reads_back or not _steps_apart(stmt))


def _steps_apart(loop: Loop) -> bool:
    """Whether each round of ``loop`` runs the steps of its states alone: every load of a state is at the position the
    steps store it at, wherever that position names the loop."""
    axis, body = {loop.axis.name}, Body(loop.body)
    stores = [write for steps in body.iter_of_type(Loop) if steps.reads_back for write in Body(steps.body).writes]
    return all(same_position(write.index, load.index, axis) for write in stores for load in body.loads if load.input == write.output)


def over_rounds(stmts: Iterable[Statement], share: Callable[[Statement], Statement]) -> list[Statement]:
    """``stmts`` with each one shared out over the threads of a block by ``share``, a loop whose rounds run in order
    left whole and the statements of its rounds shared out the same way."""
    return [stmt.with_bodies((Body(over_rounds(stmt.body, share)),)) if in_order(stmt) else share(stmt) for stmt in stmts]


def loaded(stmt: Statement) -> set[str]:
    """The buffers ``stmt`` reads, at any depth."""
    return {name for inner in Body((stmt,)).iter() for name in inner.external_reads()}


def stored(stmt: Statement) -> set[str]:
    """The buffers ``stmt`` writes, at any depth."""
    return {name for inner in Body((stmt,)).iter() for name in inner.external_writes()}


class Siblings:
    """One scope's statements and the constraints between them. A statement is named by the position it had when
    the scope was read; a fused statement keeps its first member's."""

    def __init__(self, stmts: Iterable[Statement]) -> None:
        self._stmts: dict[int, Statement] = dict(enumerate(stmts))
        self._before: dict[int, set[int]] = dict(enumerate(map(set, ordering_constraints(Body(tuple(self._stmts.values())), effects=True))))
        self._reach: dict[int, int] | None = None

    def __getitem__(self, position: int) -> Statement:
        return self._stmts[position]

    def fusable(self, members: Iterable[int]) -> bool:
        """Whether ``members`` can become one statement: no statement outside them must follow one member and precede
        another. Members a constraint orders directly (the writes of one buffer) stay fusable."""
        reach = self._reaching()
        inside = 0
        before = 0
        for position in members:
            inside |= 1 << position
            before |= reach[position]
        between = before & ~inside
        while between:
            low = between & -between
            if reach[low.bit_length() - 1] & inside:
                return False
            between ^= low
        return True

    def fuse(self, members: list[int], fused: Statement) -> None:
        """Replace ``members`` (:meth:`fusable`) with ``fused``, which stands where the earliest of them stood unless
        a constraint puts it later."""
        kept = min(members)
        gone = set(members) - {kept}
        self._stmts[kept] = fused
        for position in gone:
            self._before[kept] |= self._before.pop(position)
            del self._stmts[position]
        self._before[kept] -= gone | {kept}
        for sources in self._before.values():
            if sources & gone:
                sources -= gone
                sources.add(kept)
        self._before[kept].discard(kept)
        self._reach = None

    def ordered(self) -> list[Statement]:
        """The statements in the order closest to the one they were read in that keeps every constraint."""
        waiting = {position: len(sources) for position, sources in self._before.items()}
        after: dict[int, list[int]] = {}
        for position, sources in self._before.items():
            for source in sources:
                after.setdefault(source, []).append(position)
        ready = [position for position, count in waiting.items() if not count]
        heapq.heapify(ready)
        out: list[Statement] = []
        while ready:
            position = heapq.heappop(ready)
            out.append(self._stmts[position])
            for follower in after.get(position, ()):
                waiting[follower] -= 1
                if not waiting[follower]:
                    heapq.heappush(ready, follower)
        assert len(out) == len(self._stmts), "fused statements were ordered by a constraint"
        return out

    def _reaching(self) -> dict[int, int]:
        """Per statement, the bit set of every statement a path of constraints leads from."""
        if self._reach is None:
            reach: dict[int, int] = {}

            def visit(position: int) -> int:
                if position not in reach:
                    reach[position] = 0  # constraints are acyclic; the entry only guards re-entry
                    bits = 0
                    for source in self._before[position]:
                        bits |= 1 << source | visit(source)
                    reach[position] = bits
                return reach[position]

            for position in self._stmts:
                visit(position)
            self._reach = reach
        return self._reach
