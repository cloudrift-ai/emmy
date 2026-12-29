"""What makes a written kernel wrong, and the smallest kernel a failure shows on.

``test_one_table_one_form.py`` holds the normal form and the key to what a kernel computes, its table. Where that fails,
two things here make the failure readable:

- :func:`law_of` names what a form with another table did to it.
- :func:`smallest` makes a kernel smaller for as long as it still fails in the same way.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from functools import reduce
from itertools import combinations

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Expression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Assign, Body, Load, Loop, Statement, Write
from tests.compiler.forms import unroll
from tests.compiler.forms.respell.loops import _read_at
from tests.compiler.forms.unroll import Applied, OutsideOpset, Term, form, table

Block = tuple[Statement, ...]


class Refused(Exception):
    """The normalizer gives a kernel no form: it raises or panics."""

    def __init__(self, kernel: Body, error: BaseException):
        super().__init__(f"{type(error).__name__}: {str(error)[:80]}")
        self.kernel = str(kernel)


def formed(kernel: Body) -> str:
    """The form of ``kernel``, or :class:`Refused`."""
    try:
        return form(kernel)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a panic of the extension is no Exception
        raise Refused(kernel, error) from error


def _each(block: Iterable[Statement], change: Callable[[Statement], Statement]) -> Body:
    """The statements with ``change`` applied to every one that is no loop."""
    return Body(stmt.replace(body=_each(stmt.body, change)) if isinstance(stmt, Loop) else change(stmt) for stmt in block)


def _totals(loop: Loop) -> list[Accum]:
    """The reductions ``loop`` folds."""
    return [stmt for stmt in loop.body.iter() if isinstance(stmt, Accum) and loop.axis.name in stmt.axes]


def _trips(loop: Loop) -> int | None:
    """How many trips ``loop`` takes, where every row takes as many."""
    if loop.range is None:
        return loop.axis.extent.as_static()
    return None if loop.range[1].free_vars() else int(loop.range[1].eval({}))


def loses_a_start(normal: Body) -> bool:
    """Whether a loop goes on with a reduction that no loop around it starts."""
    return any(isinstance(loop, Loop) and not loop.seed and any(len(total.axes) == 1 for total in _totals(loop)) for loop in normal.iter())


# --- a form with another table ---------------------------------------------------------------------------------------


def _by(laws: frozenset[str], term: Term, seen: dict[Term, Term]) -> Term:
    """``term``, by more ``laws`` than a table is compared by."""
    if term in seen:
        return seen[term]
    parts: list[tuple[unroll.Exact, Term]] = [(term.constant, unroll._number(1))]
    for atom, coefficient in term.atoms.items():
        if isinstance(atom, Applied):
            operands = [_by(laws, operand, seen) for operand in atom.operands]
            if atom.operation in ("multiply", "maximum"):
                value = reduce(unroll._OPERATIONS[atom.operation], operands)
            else:
                value = unroll._OPERATIONS[atom.operation](*operands)
        else:
            value = Term(type(term.atoms)({atom: Fraction(1)}))
        parts.append((coefficient, value))
    value = unroll._sum(parts)
    if "decimals" in laws:
        numbers = {atom: _rounded(coefficient) for atom, coefficient in value.atoms.items()}
        value = Term(type(term.atoms)(numbers), _rounded(value.constant))
    return seen.setdefault(term, value)


def _rounded(value: unroll.Exact) -> unroll.Exact:
    return value if isinstance(value, float) else Fraction(f"{float(value):.5g}")


#: What a normal form does to a table that no law of it says.
LAWS = ("decimals",)


def law_of(given: Body, normal: Body) -> str | None:
    """What makes the table of ``normal`` another one than the table of ``given``, or ``None`` where nothing known does."""
    want, got = table(given), table(normal)
    for size in range(1, len(LAWS) + 1):
        for laws in map(frozenset, combinations(LAWS, size)):
            seen: dict[Term, Term] = {}
            if want.keys() == got.keys() and all(_by(laws, want[cell], seen) == _by(laws, got[cell], seen) for cell in want):
                return ", ".join(sorted(laws))
    return None


# --- the smallest kernel ---------------------------------------------------------------------------------------------


def smallest(given: Body, fails: Callable[[Body], bool]) -> Body:
    """The kernel of which no smaller one ``fails``, one step at a time. A kernel is smaller by its statements, then by
    its trips, then by its text."""

    def still(body: Body) -> bool:
        try:
            table(body)
            return fails(body)
        except (OutsideOpset, KeyError, Refused):
            return False

    while found := next((body for body in _smaller(given) if _measure(body) < _measure(given) and still(body)), None):
        given = found
    return given


def _measure(body: Body) -> tuple[int, int, int, str]:
    text = str(body)
    trips = sum(stmt.axis.extent.as_static() for stmt in body.iter() if isinstance(stmt, Loop))
    return len(text.splitlines()), trips, len(text), text


def _smaller(body: Body) -> Iterator[Body]:
    """The kernels one step smaller. They need not compute what ``body`` does."""

    def at_each(block: Body) -> Iterator[tuple[Statement, Callable[[Block], Body]]]:
        """Each statement, with what puts others in its place."""
        for at, stmt in enumerate(block):
            yield stmt, lambda stmts, at=at: Body((*block[:at], *stmts, *block[at + 1 :]))
            if isinstance(stmt, Loop):
                for inner, put in at_each(stmt.body):
                    yield (
                        inner,
                        lambda stmts, at=at, stmt=stmt, put=put: Body((*block[:at], stmt.replace(body=put(stmts)), *block[at + 1 :])),
                    )

    stores = sum(isinstance(stmt, Write) for stmt in body.iter())
    for stmt, put in at_each(body):
        own = sum(isinstance(inner, Write) for inner in Body((stmt,)).iter())
        if 0 < own < stores:
            yield put(()).pruned(())
        if isinstance(stmt, Loop):
            yield from (put(_one_trip(stmt, trip)) for trip in (0, 1))
            if stmt.range is not None:
                ends = [stmt.axis.extent.as_static(), *([_trips(stmt)] if _trips(stmt) else [])]
                yield from (put((stmt.replace(range=None, axis=Axis(stmt.axis.name, end)),)) for end in ends)
            else:
                yield from (put((stmt.replace(axis=Axis(stmt.axis.name, trips)),)) for trips in range(2, stmt.axis.extent.as_static()))
        elif isinstance(stmt, (Assign, Accum)):
            yield from (put((stmt.replace(value=part),)).pruned(()) for part in _below(stmt.value))
            yield from (put((stmt.replace(value=other),)) for other in _with_plain_numbers(stmt.value))
            if isinstance(stmt, Assign) and isinstance(stmt.value, Var):
                yield Body(other.rename({stmt.name: stmt.value.name}) for other in put(())).pruned(())
        elif isinstance(stmt, (Load, Write)):
            for at, index in enumerate(stmt.index):
                for part in (*_below(index), Literal(0, "int")):
                    if part.free_vars() == index.free_vars():
                        yield put((stmt.replace(index=(*stmt.index[:at], part, *stmt.index[at + 1 :])),))
    yield from _with_a_dimension_less(body)


def _below(e: Expression) -> Iterator[Expression]:
    return (part for part in dict.fromkeys(e.subterms()) if part != e)


def _with_plain_numbers(e: Expression) -> Iterator[Expression]:
    """``e`` with ``2.0`` for one of its numbers."""
    if isinstance(e, Literal) and e.dtype == "float" and math.isfinite(e.value):
        yield Literal(2.0)
    for at, operand in enumerate(e.operands):
        yield from (e.with_children([*e.operands[:at], other, *e.operands[at + 1 :]]) for other in _with_plain_numbers(operand))


def _one_trip(loop: Loop, trip: int) -> Block:
    """The body of ``loop`` at one trip. A reduction it folds is the value of that trip, or is folded by the other loop."""
    name = loop.axis.name

    def cut(stmt: Statement) -> Statement:
        if isinstance(stmt, Loop):
            inner = stmt.replace(body=tuple(map(cut, stmt.body)))
            return inner.replace(seed=True) if all(len(total.axes) == 1 for total in _totals(inner)) else inner
        if not isinstance(stmt, Accum) or name not in stmt.axes:
            return stmt
        axes = tuple(axis for axis in stmt.axes if axis != name)
        return stmt.replace(axes=axes) if axes else Assign(stmt.name, stmt.value)

    return tuple(map(cut, _read_at(loop.body, name, Literal(trip, "int"))))


def _with_a_dimension_less(body: Body) -> Iterator[Body]:
    """``body`` with a dimension less in one of its buffers, where each coordinate in it stands in another one too."""

    def buffer(stmt: Statement) -> str | None:
        return stmt.input if isinstance(stmt, Load) else stmt.output if isinstance(stmt, Write) else None

    indices: dict[str, list[tuple[Expression, ...]]] = {}
    for stmt in body.iter():
        if name := buffer(stmt):
            indices.setdefault(name, []).append(stmt.index)
    for name, met in indices.items():
        for at in range(len(met[0]) if len(met[0]) > 1 else 0):
            if all(index[at].free_vars() <= set().union(*(e.free_vars() for e in (*index[:at], *index[at + 1 :]))) for index in met):
                yield _each(
                    body,
                    lambda stmt, name=name, at=at: (
                        stmt.replace(index=(*stmt.index[:at], *stmt.index[at + 1 :])) if buffer(stmt) == name else stmt
                    ),
                )
