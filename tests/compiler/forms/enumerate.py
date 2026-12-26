"""The enumeration: every small kernel of the opset, listed so that kernels of one computation are met by exhaustion.

:func:`kernels` lists the kernels up to a size. The size of a kernel is the number of its statements, a loop counted as
one, plus the number of its indices and ranges that hold an operation: ``out[i] = v`` is 1, ``x = load X[2 * i + j]``
is 2, and so is ``for j in 0..i + 1 of 3:``. A size holds **every** kernel of that size built from these parts:

- **Loops** over 2 or 3 trips, at most two deep. The inner of two loops may have the range ``0..i + 1`` over the outer
  coordinate ``i``, where that fits its trips. A loop may hold stores, reductions and loops together.
- **Buffers** of one dimension: the inputs ``X`` and ``Y``, ``Y`` only beside ``X``, and the output ``out``.
- **Indices**, of a load and of a store: ``0``, ``1`` and ``2``; of one coordinate ``i`` over ``n`` trips ``i``,
  ``i + 1``, ``2 * i``, ``i / 2``, ``i % 2`` and ``n - 1 - i``; of both coordinates ``n * i + j``, over the ``n`` trips
  of ``j``, and ``i + m * j``, over the ``m`` trips of ``i``.
- **Values**, one operation a statement: ``x + y``, ``x * y``, ``maximum(x, y)``, ``2.0 * x`` and ``exp(x)``, which
  stands for every opaque operation. The two operands may be one value. A value is computed in any block that can read
  its operands, inside a loop or ahead of it.
- **Reductions** by ``add`` and ``maximum`` of any value that can be read, over the loop around, or over both loops at
  once (``seed=false`` on the inner one).

A kernel is listed where all of this holds:

- Its stores write the cells ``0..n`` of ``out``, each once, for some ``n``. A range holds no store.
- It loads the first cell of every input it loads. So a kernel is not listed again for each place it could start from.
  An input of nine cells holds every load.
- Every value is read, and every loop stores or reduces.
- No block computes one value twice. A loop may compute again what a block around it holds.

Each kernel is listed once. Two that differ by names, by the order of statements that do not wait on each other, or by
the order of the operands of one operation are one kernel here. ``X`` and ``Y`` exchanged is another kernel: it has
another table.

Not listed: a literal as a value (a ``Let``), subtraction and division, an expression of several operations in one
statement, and buffers of two dimensions.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, combinations_with_replacement, count, product

from emmy.compiler.ir.stmt import Body, parse_body

_COORDINATES = "ij"
_NONE: frozenset = frozenset()


@dataclass(frozen=True, slots=True)
class _Step:
    """A statement with no names. A value is told by its key: the depth of the block it can be read in, and what it is.
    So two orders of one block hold the same steps."""

    #: The text, with a place for the name of each of ``values``.
    text: str
    values: tuple[str, ...]
    #: The statement as text, its values by their keys.
    key: str
    #: The values it reads of the statements ahead of it.
    reads: frozenset[str] = _NONE
    #: The values that can be read behind it.
    defines: frozenset[str] = _NONE
    #: The reductions it adds to, which can be read behind a loop around it.
    folds: frozenset[str] = _NONE
    #: The cells of the inputs it loads, and those of the output it stores.
    loads: frozenset[tuple[str, int]] = _NONE
    stores: frozenset[int] = _NONE
    body: tuple[_Step, ...] = ()


@dataclass(frozen=True, eq=False)
class _Loops:
    """The loops around a block."""

    #: The size of the inner loop alone.
    size: int = 0
    extents: tuple[int, ...] = ()
    #: The trips of each loop, as text.
    trips: tuple[str, ...] = ()
    #: How many of the loops a reduction in the block folds.
    folded: int = 0
    #: The coordinates at every trip.
    places: tuple[tuple[int, ...], ...] = ((),)

    @property
    def depth(self) -> int:
        return len(self.extents)

    @cached_property
    def inner(self) -> list[_Loops]:
        """These loops with one more inside, for every loop there is."""
        if self.depth == len(_COORDINATES):
            return []
        nests = []
        for extent, folded in product((2, 3), (1, 2) if self.depth else (1,)):
            places = tuple((*at, trip) for at in self.places for trip in range(extent))
            nests.append(_Loops(1, (*self.extents, extent), (*self.trips, f"0..{extent}"), folded, places))
            if self.depth and self.extents[0] <= extent:
                under = tuple(at for at in places if at[1] <= at[0])
                nests.append(_Loops(2, (*self.extents, extent), (*self.trips, f"0..i + 1 of {extent}"), folded, under))
        return nests

    @cached_property
    def indices(self) -> list[tuple[str, int, list[int]]]:
        """Every index of the coordinates, with its size and its value at each trip."""
        spelled = ["0", "1", "2"]
        for name, extent in zip(_COORDINATES, self.extents, strict=False):
            spelled += [name, f"{name} + 1", f"2 * {name}", f"{name} / 2", f"{name} % 2", f"{extent - 1} - {name}"]
        if self.depth == 2:
            spelled += [f"{self.extents[1]} * i + j", f"i + {self.extents[0]} * j"]
        values = {index: eval(f"lambda i=0, j=0: {index.replace('/', '//')}") for index in spelled}
        return [(index, len(index) > 1, [value(*at) for at in self.places]) for index, value in values.items()]


def _simple(loops: _Loops, size: int, readable: frozenset[str], last: bool) -> Iterator[_Step]:
    """Every statement of ``size`` that is no loop, in a block that can read the values ``readable``. The ``last`` of a
    block computes no value: nothing would read it."""
    values = sorted(readable)

    def step(text: str, *values: str, **facts: frozenset) -> _Step:
        return _Step(text, values, text.format(*values), **facts)

    def computed(spelled: str, *operands: str) -> _Step:
        value = f"({loops.depth} {spelled.format(*operands)})"
        return step("{} = " + spelled, value, *operands, reads=frozenset(operands), defines=frozenset({value}))

    for index, operations, cells in loops.indices:
        if size != 1 + operations:
            continue
        for buffer in "XY" if not last else "":
            value = f"({loops.depth} {buffer}[{index}])"
            met = frozenset((buffer, cell) for cell in cells)
            yield step(f"f32 {{}} = load {buffer}[{index}]", value, defines=frozenset({value}), loads=met)
        # A loop with a range, of size 2, holds no store, and no cell is stored twice.
        if loops.size != 2 and len(set(cells)) == len(cells):
            for value in values:
                yield step(f"out[{index}] = {{}}", value, reads=frozenset({value}), stores=frozenset(cells))
    if size != 1:
        return
    if not last:
        for x in values:
            yield computed("2.0 * {}", x)
            yield computed("exp({})", x)
        for x, y in combinations_with_replacement(values, 2):
            yield computed("{} + {}", x, y)
            yield computed("{} * {}", x, y)
            yield computed("maximum({}, {})", x, y)
    if loops.folded:
        around = loops.depth - loops.folded
        over = ", ".join(_COORDINATES[around : loops.depth])
        for x in values:
            for op in ("add", "maximum"):
                total = f"({around} {op} of {x} over {', '.join(loops.trips[around:])})"
                yield step(f"{{0}} <- {op}({{0}}, {{1}}) over {over}", total, x, reads=frozenset({x}), folds=frozenset({total}))


def _nests(loops: _Loops, size: int, readable: frozenset[str]) -> Iterator[_Step]:
    """Every loop of ``size`` in a block that can read the values ``readable``."""
    for inside in loops.inner:
        text = f"for {_COORDINATES[loops.depth]} in {inside.trips[-1]}{' seed=false' if inside.folded == 2 else ''}:"
        for body in _blocks(inside, size - inside.size, readable):
            folds = _all(step.folds for step in body)
            stores = _all(step.stores for step in body)
            started = frozenset(total for total in folds if total.startswith(f"({loops.depth} "))
            # A loop does something, and one that starts no reduction goes on with one.
            if not (folds or stores) or (inside.folded == 2 and not folds):
                continue
            yield _Step(
                text,
                (),
                f"{text} {{{'; '.join(step.key for step in body)}}}",
                reads=_all(step.reads for step in body) & readable,
                defines=started,
                folds=folds - started,
                loads=_all(step.loads for step in body),
                stores=stores,
                body=body,
            )


def _all(parts: Iterable[frozenset]) -> frozenset:
    return frozenset().union(*parts)


def _blocks(loops: _Loops, size: int, readable: frozenset[str], ahead: tuple[_Step, ...] = ()) -> Iterator[tuple[_Step, ...]]:
    """Every block that goes on from the steps ``ahead`` with statements of ``size``, in a block that can read the
    values ``readable`` of the blocks around it."""
    if size <= 0:
        if size == 0:
            yield ahead
        return
    defined = _all(step.defines for step in ahead)
    unread = defined - _all(step.reads for step in ahead)
    made = defined | _all(step.folds for step in ahead)
    stored = _all(step.stores for step in ahead)
    for part in range(1, size + 1):
        for step in chain(_simple(loops, part, readable | defined, part == size), _nests(loops, part, readable | defined)):
            # A statement leaves at most one value less to be read.
            if len(unread - step.reads) + len(step.defines) > size - part:
                continue
            if not (made & (step.defines | step.folds) or stored & step.stores or _moves_ahead(step, ahead)):
                yield from _blocks(loops, size - part, readable, (*ahead, step))


def _moves_ahead(step: _Step, ahead: tuple[_Step, ...]) -> bool:
    """Whether the block is another order of one that is listed: ``step`` waits on none of the last statements ahead
    of it, and comes before one of them by its key. Of all orders of one block exactly one passes, the first by its
    keys."""
    for before in reversed(ahead):
        if step.reads & before.defines:
            return False
        if step.key < before.key:
            return True
    return False


def _spelled(block: tuple[_Step, ...], names: dict[str, str], fresh: Iterator[int], indent: str = "") -> Iterator[str]:
    """The lines of ``block``. Its values are named as they are met."""
    for step in block:
        for value in step.defines | step.folds if not step.body else ():
            names[value] = f"v{next(fresh)}"
        yield indent + step.text.format(*(names[value] for value in step.values))
        yield from _spelled(step.body, names, fresh, indent + "  ")


def kernels(size: int) -> Iterator[Body]:
    """Every kernel up to ``size``, each once, the smallest first."""
    for exactly in range(1, size + 1):
        for block in _blocks(_Loops(), exactly, _NONE):
            loaded = _all(step.loads for step in block)
            stored = _all(step.stores for step in block)
            # ``Y`` is loaded only beside ``X``, and each from its first cell on.
            if stored == set(range(len(stored))) and ("X", 0) in loaded and all((buffer, 0) in loaded for buffer, _ in loaded):
                yield parse_body("\n".join(_spelled(block, {}, count())))
