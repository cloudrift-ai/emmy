"""Respellers of loops: each writes a kernel with other loops, and the kernel still computes the same table.

A respeller takes a body and a random number generator and gives another body, or ``None`` where the rewrite applies
nowhere in it. Where it applies at several places the generator picks one, so one seed number gives one spelling.

Each rests on one of two facts. A loop that folds nothing is a list of trips no two of which store one cell, so its
trips can be numbered, ordered and grouped in any way. And a value depends only on what it reads, so it can be computed
wherever that can be read.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from functools import wraps
from random import Random

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Expression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Body, Loop, Statement, Write, exposed_defines, free_names

Respeller = Callable[[Body, Random], Body | None]
#: Gives a name the kernel does not hold, made from the name it is given.
Fresh = Callable[[str], str]
#: Where a rewrite applies among the statements of one body: positions in it.
Place = tuple[int, ...]

RESPELLERS: list[Respeller] = []


# --- what the respellers are made of ---------------------------------------------------------------------------------


def _respeller(places: Callable[[Body], Iterable[Place]]) -> Callable:
    """Makes a respeller of a function that rewrites the statements of one body at one of the ``places`` in it."""

    def made(rewrite: Callable[[Body, Place, Random, Fresh], Iterable[Statement]]) -> Respeller:
        @wraps(rewrite)
        def respell(body: Body, rng: Random) -> Body | None:
            found = [(path, here, place) for path, here in _bodies(body) for place in places(here)]
            if not found:
                return None
            path, here, place = rng.choice(found)
            return _with(body, path, Body(rewrite(here, place, rng, _fresh_names(body))))

        RESPELLERS.append(respell)
        return respell

    return made


def _bodies(body: Body, path: Place = ()) -> Iterator[tuple[Place, Body]]:
    """``body`` and the body of each loop in it, each with the positions of the loops that lead to it."""
    yield path, body
    for at, stmt in enumerate(body):
        if isinstance(stmt, Loop):
            yield from _bodies(stmt.body, (*path, at))


def _with(body: Body, path: Place, inside: Body) -> Body:
    """``body`` with ``inside`` for the body that ``path`` leads to."""
    if not path:
        return inside
    loop = body[path[0]]
    return Body((*body[: path[0]], loop.replace(body=_with(loop.body, path[1:], inside)), *body[path[0] + 1 :]))


def _fresh_names(body: Body) -> Fresh:
    taken = set(re.findall(r"\w+", str(body)))

    def fresh(name: str) -> str:
        stem = name.rstrip("0123456789") or name
        number = next(number for number in range(len(taken) + 1) if f"{stem}{number}" not in taken)
        taken.add(f"{stem}{number}")
        return f"{stem}{number}"

    return fresh


def _bound(stmt: Statement) -> list[str]:
    """The names ``stmt`` binds at any depth, values and coordinates."""
    within = Body((stmt,))
    return sorted(within.defined | within.axis_names)


def _renamed_inside(stmt: Statement, fresh: Fresh) -> Statement:
    """``stmt`` with a fresh name for each name it binds that nothing after it reads, so it can stand anywhere."""
    seen = exposed_defines(stmt)
    return stmt.rename({name: fresh(name) for name in _bound(stmt) if name not in seen})


def _read_at(body: Iterable[Statement], name: str, index: Expression) -> tuple[Statement, ...]:
    """``body`` with ``index`` for the coordinate ``name``. A reduction names the loops it folds and reads values, so it
    stands as it is: a substitution would name the coordinates of ``index`` among those loops."""

    def read(stmt: Statement) -> Statement:
        if isinstance(stmt, Accum):
            return stmt
        if isinstance(stmt, Loop):
            ends = stmt.range and tuple(end.substitute({name: index}) for end in stmt.range)
            return stmt.replace(range=ends, body=_read_at(stmt.body, name, index))
        return stmt.substitute({name: index})

    return tuple(map(read, body))


def _op(op: str, left: Expression | int, right: Expression | int) -> Expression:
    return BinaryExpression(op, *(Literal(side, "int") if isinstance(side, int) else side for side in (left, right)))


def _extent(loop: Loop) -> int:
    return loop.axis.extent.as_static()


def _folds_nothing(stmt: Statement) -> bool:
    """Whether ``stmt`` is a loop over a whole axis that no reduction folds."""
    return (
        isinstance(stmt, Loop)
        and stmt.range is None
        and not any(stmt.axis.name in inner.axes for inner in stmt.body.iter() if isinstance(inner, Accum))
    )


def _stores(stmt: Statement) -> list[Write]:
    return [inner for inner in Body((stmt,)).iter() if isinstance(inner, Write)]


def _is_whole_value(stmt: Statement) -> bool:
    """Whether ``stmt`` computes values and does nothing else: no store, and no part of a reduction around it."""
    return not (isinstance(stmt, Accum) or (isinstance(stmt, Loop) and not stmt.seed) or _stores(stmt))


# --- one loop and two nested loops -----------------------------------------------------------------------------------


def _loops_with_digits(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if _folds_nothing(stmt) and _divisors(_extent(stmt)):
            yield (at,)


def _divisors(extent: int) -> list[int]:
    return [divisor for divisor in range(2, extent) if extent % divisor == 0]


@_respeller(_loops_with_digits)
def cut_a_loop_into_digits(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """``for i in 0..24`` is ``for a in 0..4`` over ``for b in 0..6``, and ``i`` is read as ``6 * a + b``."""
    (at,) = place
    loop, name = here[at], here[at].axis.name
    low = rng.choice(_divisors(_extent(loop)))
    a, b = fresh(name), fresh(name)
    inner = loop.replace(axis=Axis(b, low), body=_read_at(loop.body, name, _op("+", _op("*", low, Var(a)), Var(b))))
    yield from here[:at]
    yield loop.replace(axis=Axis(a, _extent(loop) // low), body=(inner,))
    yield from here[at + 1 :]


def _pairs_of_nested_loops(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if _folds_nothing(stmt) and len(stmt.body) == 1 and _folds_nothing(stmt.body[0]):
            yield (at,)


@_respeller(_pairs_of_nested_loops)
def join_two_nested_loops(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """``for a in 0..4`` over ``for b in 0..6`` is ``for i in 0..24``; ``a`` is read as ``i / 6`` and ``b`` as ``i % 6``."""
    (at,) = place
    outer, inner = here[at], here[at].body[0]
    name, low = fresh(outer.axis.name), _extent(inner)
    body = _read_at(inner.body, inner.axis.name, _op("%", Var(name), low))
    yield from here[:at]
    yield outer.replace(axis=Axis(name, _extent(outer) * low), body=_read_at(body, outer.axis.name, _op("/", Var(name), low)))
    yield from here[at + 1 :]


@_respeller(_pairs_of_nested_loops)
def swap_two_nested_loops(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """``for a`` over ``for b`` is ``for b`` over ``for a``."""
    (at,) = place
    outer, inner = here[at], here[at].body[0]
    yield from here[:at]
    yield inner.replace(body=(outer.replace(body=inner.body),))
    yield from here[at + 1 :]


# --- one loop and two loops side by side -----------------------------------------------------------------------------


def _loops_of_two_trips(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if _folds_nothing(stmt) and _extent(stmt) > 1:
            yield (at,)


@_respeller(_loops_of_two_trips)
def split_a_loop_in_two(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """``for i in 0..8`` is ``for i in 0..n`` and then ``for i in 0..8 - n``, which reads ``i + n``."""
    (at,) = place
    loop, name = here[at], here[at].axis.name
    first = rng.randrange(1, _extent(loop))
    rest = loop.replace(axis=Axis(name, _extent(loop) - first), body=_read_at(loop.body, name, _op("+", Var(name), first)))
    yield from here[:at]
    yield loop.replace(axis=Axis(name, first))
    yield _renamed_inside(rest, fresh)
    yield from here[at + 1 :]


def _loops_of_two_stores(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if _folds_nothing(stmt) and len(_stores(stmt)) > 1:
            yield (at,)


@_respeller(_loops_of_two_stores)
def give_the_stores_of_a_loop_two_loops(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """One loop that stores ``u`` and ``v`` is a loop that stores ``u`` and a loop that stores ``v``. Each computes
    what its own stores read."""
    (at,) = place
    count = len(_stores(here[at]))
    first = set(rng.sample(range(count), rng.randrange(1, count)))
    yield from here[:at]
    yield _with_stores(here[at], first)
    yield _renamed_inside(_with_stores(here[at], set(range(count)) - first), fresh)
    yield from here[at + 1 :]


def _with_stores(loop: Loop, kept: set[int]) -> Statement:
    """``loop`` with those of its stores that ``kept`` counts, and what they read."""
    count = iter(range(len(_stores(loop))))

    def cut(body: Body) -> Iterator[Statement]:
        for stmt in body:
            if isinstance(stmt, Loop):
                yield stmt.replace(body=tuple(cut(stmt.body)))
            elif not isinstance(stmt, Write) or next(count) in kept:
                yield stmt

    (alone,) = Body(tuple(cut(Body((loop,))))).pruned(())
    return alone


def _pairs_of_like_loops(here: Body) -> Iterator[Place]:
    loops = [at for at, stmt in enumerate(here) if isinstance(stmt, Loop)]
    for first in loops:
        for second in loops:
            one, other = here[first], here[second]
            if (
                first < second
                and (_extent(one), one.range, one.seed) == (_extent(other), other.range, other.seed)
                and not exposed_defines(one) & exposed_defines(other)
                and (_can_wait(here, first, second) or _can_be_early(here, first, second))
            ):
                yield first, second


def _can_wait(here: Body, first: int, second: int) -> bool:
    """Whether nothing behind the statement ``first``, up to ``second`` and with it, reads what it computes."""
    return not any(exposed_defines(here[first]) & free_names(stmt) for stmt in here[first + 1 : second + 1])


def _can_be_early(here: Body, first: int, second: int) -> bool:
    """Whether the statement ``second`` reads nothing computed from ``first`` on."""
    return not any(exposed_defines(stmt) & free_names(here[second]) for stmt in here[first:second])


@_respeller(_pairs_of_like_loops)
def give_two_loops_one_loop(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """Two loops side by side over one range are one loop, where neither waits on the other. The two may store, or be
    reductions."""
    first, second = place
    one, other = here[first], _renamed_inside(here[second], fresh)
    shared = one.replace(body=(*one.body, *(stmt.rename({other.axis.name: one.axis.name}) for stmt in other.body)))
    at = second if _can_wait(here, first, second) else first
    for position, stmt in enumerate(here):
        if position == at:
            yield shared
        elif position not in place:
            yield stmt


# --- the order of the trips, and their number ------------------------------------------------------------------------


def _backwards(loop: Loop) -> Loop:
    end = Literal(_extent(loop), "int") if loop.range is None else loop.range[1]
    return loop.replace(body=_read_at(loop.body, loop.axis.name, _op("-", _op("-", end, 1), Var(loop.axis.name))))


def _loops_that_fold_nothing(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if _folds_nothing(stmt):
            yield (at,)


@_respeller(_loops_that_fold_nothing)
def run_a_loop_backwards(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """Every read of ``i`` in ``for i in 0..8`` is ``8 - 1 - i``."""
    (at,) = place
    yield from (*here[:at], _backwards(here[at]), *here[at + 1 :])


def _loops_that_fold(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if isinstance(stmt, Loop) and not _folds_nothing(stmt):
            yield (at,)


@_respeller(_loops_that_fold)
def run_a_reduction_backwards(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """Every read of ``j`` in the reduction ``for j in 0..i + 1`` is ``i + 1 - 1 - j``: its operation has no order."""
    (at,) = place
    yield from (*here[:at], _backwards(here[at]), *here[at + 1 :])


def _statements_nothing_reads(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        if not exposed_defines(stmt):
            yield (at,)


@_respeller(_statements_nothing_reads)
def add_a_loop_of_one_trip(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """A loop or a store stands in ``for one in 0..1``, as under a batch of one."""
    (at,) = place
    yield from (*here[:at], Loop(axis=Axis(fresh("one"), 1), body=(here[at],)), *here[at + 1 :])


# --- a value inside a loop or ahead of it ----------------------------------------------------------------------------


def _values_one_loop_reads(here: Body) -> Iterator[Place]:
    for at, stmt in enumerate(here):
        readers = [reader for reader in range(at + 1, len(here)) if exposed_defines(stmt) & free_names(here[reader])]
        if _is_whole_value(stmt) and len(readers) == 1 and isinstance(here[readers[0]], Loop):
            yield at, readers[0]


@_respeller(_values_one_loop_reads)
def compute_a_value_in_the_loop_that_reads_it(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """A value ahead of a loop, a whole reduction or one statement, is computed at each trip of the loop."""
    at, reader = place
    loop = here[reader]
    yield from here[:at]
    yield from here[at + 1 : reader]
    yield loop.replace(body=(_renamed_inside(here[at], fresh), *loop.body))
    yield from here[reader + 1 :]


def _values_a_loop_repeats(here: Body) -> Iterator[Place]:
    for at, loop in enumerate(here):
        if isinstance(loop, Loop) and loop.range is None:
            own = {loop.axis.name}.union(*map(exposed_defines, loop.body))
            for inside, stmt in enumerate(loop.body):
                if _is_whole_value(stmt) and not free_names(stmt) & own:
                    yield at, inside


@_respeller(_values_a_loop_repeats)
def compute_a_value_ahead_of_its_loop(here: Body, place: Place, rng: Random, fresh: Fresh) -> Iterator[Statement]:
    """A value that is one at every trip of a loop is computed once, ahead of the loop."""
    at, inside = place
    loop = here[at].rename({name: fresh(name) for name in _bound(here[at].body[inside])})
    yield from here[:at]
    yield loop.body[inside]
    yield loop.replace(body=(*loop.body[:inside], *loop.body[inside + 1 :]))
    yield from here[at + 1 :]
