"""The name of a cut: the key of the value it cuts at.

A cut leaves a kernel that stores a value, so the value has the key of a kernel (``emmy_ir.labelled_key``), and that is
its name: ``v_<12 hex>``. The name says what the value computes. It follows no buffer's name, no order of statements and
no subroutine the kernel keeps, so one computation offers its cuts under one name however its body is written. A stored
decision, whose pieces are kernels, is named from them by the same function (``_piece_arm``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

from emmy import emmy_ir
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import buffer_types
from emmy.compiler.ir.expression import BinaryExpression, Expression, Literal, Var
from emmy.compiler.ir.loop.assembly import clamped, storing_value
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Assign, Body, Call, Load, Loop, Statement, Subroutine, Write, expand_calls, written_out
from emmy.compiler.pipeline.search.dataset.kernel import KEY_LIMIT, identity_body

logger = logging.getLogger(__name__)

#: What the name of a value by its key starts with. A value with no key keeps its subroutine's name, ``s_<12 hex>``.
VALUE = "v_"

#: What the name of an output region by its kernel's key starts with (``region_name``).
REGION = "store.b"

_ZERO = Literal(0, "int")
_STORED, _VALUE, _MARKS, _MARKED = "__cut_value", "__cut_v", "__cut_marks", "__cut_marked"


@dataclass(frozen=True)
class Buffers:
    """The type and the extents of each buffer a value reads: what its key and its clamped reads are taken with."""

    types: tuple[tuple[str, str], ...]
    shapes: tuple[tuple[str, tuple[Expression, ...]], ...]

    @classmethod
    def of(cls, op) -> Buffers:
        types = {name: dtype for name, (dtype, _) in buffer_types(op, identity_body(op)).items()}
        shapes = {name: tuple(dim.expression for dim in tensor.shape) for name, tensor in op.inputs.items()}
        return cls(tuple(sorted(types.items())), tuple(sorted(shapes.items())))

    def with_those_of(self, others: Sequence[Buffers]) -> Buffers:
        types, shapes = dict(self.types), dict(self.shapes)
        for other in others:
            types.update(other.types)
            shapes.update(other.shapes)
        return Buffers(tuple(sorted(types.items())), tuple(sorted(shapes.items())))


@dataclass(frozen=True)
class Named:
    """A value's name by its key, and the buffers it reads in the order the key places them."""

    name: str
    buffers: tuple[str, ...]


@lru_cache(maxsize=4096)
def value_name(value: Subroutine, buffers: Buffers, last: bool = False) -> Named | None:
    """The name of ``value`` by its key: the key of the kernel that stores it, one cell for each value of its
    coordinates, or ``None`` where that kernel has none. With ``last``, ``value`` is a recurrence whose last step alone
    a cut stores, and the name is that step's.

    A parameter of a subroutine is a spelling: one body reads two of them as the digits of one, or one by its digits,
    and their order is its own. So the kernel is taken over the coordinates the value itself reads
    (:func:`_coordinates`), in an order the value gives them (:func:`_ordered`). The buffer it is stored in is no part
    of the name, nor is its type. The reads are clamped into their buffers as those of the piece are."""
    if value.open:
        return None
    try:
        axes, cell = _coordinates(_stored(value, buffers, last))
        types = dict(buffers.types)
        axes = _ordered(axes, cell, types)
        found, _, labels, _ = emmy_ir.labelled_key(_nest(axes, _at(cell, tuple(Var(axis.name) for axis in axes))), KEY_LIMIT, types)
    except emmy_ir.NotTold as refused:
        logger.info("the value %s has no key, and its cut keeps the name of its text: %s", value.name, refused)
        return None
    placed = sorted((label, name) for name, label in labels.items() if label is not None and name != _STORED)
    return Named(f"{VALUE}{found[:12]}", tuple(name for _, name in placed))


def _stored(value: Subroutine, buffers: Buffers, last: bool) -> Subroutine:
    """``value`` as its piece computes it: a recurrence at its last step, where ``last``, and every load inside its
    buffer (``clamped``)."""
    if last:
        step, *cells = value.axes
        at = (BinaryExpression("-", step.extent.expression, Literal(1, "int")), *(Var(axis.name) for axis in cells))
        value = Subroutine(value.name, tuple(cells), expand_calls(Body((Call(_VALUE, value, at),))), _VALUE)
    nest = storing_value(value, _STORED)
    inside = clamped(nest, dict(buffers.shapes), (_STORED,))
    if inside == nest:
        return value
    stmts = inside
    for _ in value.axes:
        (loop,) = stmts
        stmts = loop.body
    *computed, write = stmts
    return Subroutine(value.name, value.axes, Body(tuple(computed)), write.values[0])


def _nest(axes: Sequence[Axis], stmts: tuple[Statement, ...]) -> Body:
    for axis in reversed(axes):
        stmts = (Loop(axis, stmts),)
    return Body(stmts)


def _at(cell: tuple[Statement, ...], index: tuple[Expression, ...]) -> tuple[Statement, ...]:
    """The statements ``cell`` with what they store stored at ``index``."""
    return tuple(stmt.replace(index=index or (_ZERO,)) if isinstance(stmt, Write) else stmt for stmt in cell)


def _written(value: Subroutine, axes: Sequence[Axis], args: tuple[Expression, ...]) -> tuple[Statement, ...]:
    """The statements that compute ``value`` at ``args`` and store it, for one trip of the loops over ``axes``. They are
    written out under those loops, whose ranges fold what they settle, and then taken out of them. The calls are expanded
    first: a chain of subroutines would be rolled, and the same value spelled by statements would not."""
    names = {axis.name for axis in axes}
    index = tuple(Var(axis.name) for axis in axes) or (_ZERO,)
    body = written_out(expand_calls(_nest(axes, (Call(_VALUE, value, args), Write(_STORED, index, (_VALUE,))))))
    return tuple(body.map(lambda stmt: tuple(stmt.body) if isinstance(stmt, Loop) and stmt.axis.name in names else stmt))


def _coordinates(value: Subroutine) -> tuple[list[Axis], tuple[Statement, ...]]:
    """The coordinates ``value`` reads, and the statements of one cell over them (:func:`_written`). A parameter of
    extent one is no coordinate. One the value reads by quotients and remainders is the digits those name, and two that
    it reads in ``n * a + b`` alone, ``b`` below ``n``, are one."""
    axes = [Axis(f"__c{at}", axis.extent) for at, axis in enumerate(value.axes) if axis.extent != 1]
    held = {axis.name: Var(axis.name) for axis in axes}
    args = tuple(held.get(f"__c{at}", _ZERO) for at in range(len(value.axes)))
    cell = _written(value, axes, args)

    divisors: dict[str, set[int]] = {}
    for name, divisor in _divided(cell):
        divisors.setdefault(name, set()).add(divisor)
    digits: dict[str, Expression] = {}
    split: list[Axis] = []
    for axis in axes:
        places = [1, *sorted(divisors.get(axis.name, ()))]
        extent = axis.extent.as_static() if axis.extent.is_static else 0
        if len(places) == 1 or not extent or any(high % low for low, high in zip(places, (*places[1:], extent), strict=True)):
            split.append(axis)
            continue
        parts = [Axis(f"{axis.name}_{low}", high // low) for low, high in zip(places, (*places[1:], extent), strict=True) if high != low]
        split.extend(parts)
        digits[axis.name] = _summed([(int(part.name.rpartition("_")[2]), part.name) for part in parts])
    if digits:
        axes, args = split, _placed(args, digits)
        cell = _written(value, axes, args)

    while (joined := _two_as_one(value, axes, args, cell)) is not None:
        axes, args, cell = joined
    return axes, cell


def _placed(args: tuple[Expression, ...], at: dict[str, Expression]) -> tuple[Expression, ...]:
    return tuple(arg.substitute(Sigma(at)) for arg in args)


def _summed(terms: list[tuple[int, str]]) -> Expression:
    parts = [Var(name) if by == 1 else BinaryExpression("*", Literal(by, "int"), Var(name)) for by, name in terms]
    out = parts[0]
    for part in parts[1:]:
        out = BinaryExpression("+", out, part)
    return out


def _quotients(cell: tuple[Statement, ...]) -> Iterator[Expression]:
    """Every quotient and remainder an expression of ``cell`` takes."""
    for stmt in Body(cell).iter():
        for expression in stmt.expressions():
            yield from (term for term in expression.subterms() if getattr(term, "op", None) in ("/", "//", "%"))


def _divided(cell: tuple[Statement, ...]) -> Iterator[tuple[str, int]]:
    """Each name ``cell`` takes a quotient or a remainder of alone, with the number it divides by."""
    for term in _quotients(cell):
        if isinstance(term.left, Var) and isinstance(term.right, Literal) and isinstance(term.right.value, int) and term.right.value > 1:
            yield term.left.name, term.right.value


def _two_as_one(value: Subroutine, axes: list[Axis], args: tuple[Expression, ...], cell: tuple[Statement, ...]):
    """``axes``, ``args`` and the ``cell`` over them with two coordinates that ``value`` reads in one sum alone as one,
    or ``None`` where it reads none so. The two are written as the digits of one, and are one where no digit is left to
    read."""
    reading = (stmt for stmt in Body(cell).iter() if not isinstance(stmt, Write))
    together = [expression.free_vars() for stmt in reading for expression in stmt.expressions()]
    for high, low in permutations(axes, 2):
        pair = {high.name, low.name}
        apart = any(len(pair & names) == 1 for names in together) or not any(pair <= names for names in together)
        if apart or not (high.extent.is_static and low.extent.is_static):
            continue
        by = low.extent.as_static()
        one = Axis(f"{high.name}{low.name}", high.extent.as_static() * by)
        digits = {name: BinaryExpression(op, Var(one.name), Literal(by, "int")) for name, op in ((high.name, "//"), (low.name, "%"))}
        held = [*(axis for axis in axes if axis is not high and axis is not low), one]
        placed = _placed(args, digits)
        taken = _written(value, held, placed)
        if not any(one.name in term.free_vars() for term in _quotients(taken)):
            return held, placed, taken
    return None


def _ordered(axes: list[Axis], cell: tuple[Statement, ...], types: dict[str, str]) -> list[Axis]:
    """``axes`` in an order that follows no name and no order of the value's own. The key puts the named sizes of a
    kernel in such an order. So the ``cell`` is stored once with a named size in the place of each coordinate, beside a
    mark that says how long each coordinate is, and the sizes are read in the key's order."""
    if len(axes) < 2:
        return axes
    marks: list[Statement] = []
    for at, axis in enumerate(axes):
        marks.append(Load((f"{_MARKS}_{at}",), _MARKS, (Var(axis.name), axis.extent.expression)))
        if at:
            marks.append(Assign(f"{_MARKED}_{at}", BinaryExpression("+", Var(marks[-2].defines()[0]), Var(f"{_MARKS}_{at}"))))
    body = Body((*marks, *_at(cell, (_ZERO,)), Write(_MARKED, (_ZERO,), (marks[-1].defines()[0],))))
    _, _, _, sizes = emmy_ir.labelled_key(body, KEY_LIMIT, {**types, _MARKS: "i64"})
    return sorted(axes, key=lambda axis: sizes.index(axis.name))


def named_by_key(key: str) -> bool:
    """Whether the ``PLACE`` key ``key`` is a name by a key, a value's or an output region's: one that means the same cut
    on every kernel of the parent's key, whatever the order of its body."""
    return key.startswith("PLACE@") and all(half.startswith((VALUE, REGION)) for half in key.partition("@")[2].split("+"))


def buffer_labels(op) -> dict[str, int]:
    """The number of each buffer of the kernel ``op`` in its key, which follows no name and no order of the body. Empty
    for a kernel with no key; a buffer no stored cell depends on has none."""
    return dict(_labels(identity_body(op), Buffers.of(op).types))


@lru_cache(maxsize=1024)
def _labels(body: Body, types: tuple[tuple[str, str], ...]) -> tuple[tuple[str, int], ...]:
    try:
        _, _, labels, _ = emmy_ir.labelled_key(body, KEY_LIMIT, dict(types))
    except emmy_ir.NotTold as refused:
        logger.info("a kernel has no key, and its output regions keep their numbers by role: %s", refused)
        return ()
    return tuple((name, label) for name, label in labels.items() if label is not None)
