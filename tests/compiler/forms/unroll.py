"""The unroll: what a Loop IR kernel computes, as one expression of the input cells for each cell it stores.

:func:`table` runs a kernel on symbols. The table has no loops, no names and no order of statements, so two kernels
compute the same thing exactly where their tables are equal. :func:`form` is the kernel's normal form written out. A
test holds the normal form to the claim that one table has one form.

A value of the table is a :class:`Term`: a sum of atoms with number coefficients, and a constant. An atom is an input
cell (:class:`Cell`) or an operation applied to terms (:class:`Applied`). Two terms are equal by these laws and no other:

- a sum has no order and merges like atoms, and a literal scale goes into it;
- ``multiply`` and ``maximum`` have no order, no nesting and a neutral value, ``1`` and ``-inf``;
- ``maximum`` holds an operand once: the maximum of a value and itself is the value;
- a reduction is its operation over its trips and over what its loop starts it from: zero for a sum, and ``-1e30``
  for a maximum, so a maximum over a loop is no maximum of its trips alone;
- an operation on literals is its value;
- a quotient by a number whose reciprocal is exact, a power of two, is the product by it;
- a quotient or a remainder in an index is computed;
- a value a kernel computes is finite, so zero over a value is zero and a sum that adds an infinity is that infinity.

So a product over a sum is not multiplied out, and a quotient by any other number or by a value is no product by a
reciprocal.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from hashlib import blake2b

import numpy as np
from frozendict import frozendict

from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import BinaryExpression, Expression, FunctionCallExpression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Assign, Body, Let, Load, Loop, Statement, Write, normalize_body, written_out
from tests.compiler.forms.kernels import STARTED, Run


class OutsideOpset(ValueError):
    """The kernel holds something the table is not defined for. The message names the statement and what is wrong."""

    def __init__(self, stmt: Statement, why: str) -> None:
        super().__init__(f"{str(stmt).splitlines()[0].removesuffix(':')}: {why}")


# --- terms -----------------------------------------------------------------------------------------------------------

#: A coefficient or a constant: exact, or an infinity, which only a constant may be.
Exact = Fraction | float


class _ByContent:
    """Equal to another of its class with the same content. The content is compared by its digest, since a term of a
    whole attention holds one operand at very many places."""

    def _content(self) -> tuple:
        raise NotImplementedError

    @cached_property
    def digest(self) -> str:
        return blake2b(repr((type(self).__name__, self._content())).encode(), digest_size=32).hexdigest()

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.digest == other.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True, eq=False, repr=False)
class Cell(_ByContent):
    """The cell of an input buffer at a place."""

    buffer: str
    place: tuple[int, ...]

    def _content(self) -> tuple:
        return self.buffer, self.place

    def __str__(self) -> str:
        return f"{self.buffer}[{','.join(map(str, self.place))}]"


@dataclass(frozen=True, eq=False, repr=False)
class Applied(_ByContent):
    """An operation applied to terms. The operands of ``multiply`` and ``maximum`` stand in the order of their digests
    and hold no operand of the same operation; those of ``multiply`` have the leading coefficient 1."""

    operation: str
    operands: tuple[Term, ...]

    def _content(self) -> tuple:
        return self.operation, tuple(operand.digest for operand in self.operands)

    def __str__(self) -> str:
        if self.operation == "multiply":
            return "*".join(sorted(f"({term})" if len(term.atoms) > 1 or term.constant else str(term) for term in self.operands))
        spelled = [str(operand) for operand in self.operands]
        return f"{self.operation}({', '.join(sorted(spelled) if self.operation == 'maximum' else spelled)})"


Atom = Cell | Applied


@dataclass(frozen=True, eq=False, repr=False)
class Term(_ByContent):
    """A sum: each atom by its coefficient, which is not zero, and a constant."""

    atoms: frozendict[Atom, Fraction]
    constant: Exact = Fraction(0)

    def _content(self) -> tuple:
        return sorted((atom.digest, str(coefficient)) for atom, coefficient in self.atoms.items()), str(self.constant)

    @property
    def atom(self) -> Atom | None:
        """The one atom the term is, where it is one."""
        if len(self.atoms) == 1 and self.constant == 0:
            ((atom, coefficient),) = self.atoms.items()
            return atom if coefficient == 1 else None
        return None

    def __str__(self) -> str:
        parts = [(coefficient, str(atom)) for atom, coefficient in sorted(self.atoms.items(), key=lambda item: str(item[0]))]
        parts = [(value, text if abs(value) == 1 else f"{_spelled(abs(value))}*{text}") for value, text in parts]
        if self.constant or not parts:
            parts.append((self.constant, _spelled(abs(self.constant))))
        signed = "".join(f" {'-' if value < 0 else '+'} {text}" for value, text in parts)
        return signed.removeprefix(" + ") if signed.startswith(" + ") else f"-{signed.removeprefix(' - ')}"


def _spelled(value: Exact) -> str:
    if not isinstance(value, float) and value.denominator == 1 and abs(value) >= 10**16:
        return repr(float(value))
    whole = isinstance(value, float) or value.denominator == 1 or Fraction(float(value)) != value
    return str(value if whole else float(value))


def _number(value: Exact) -> Term:
    """The literal ``value``, held exactly."""
    if math.isnan(value):
        raise ArithmeticError("NaN")
    return Term(frozendict(), value if math.isinf(value) else Fraction(value))


def _sum(parts: Iterable[tuple[Exact, Term]]) -> Term:
    """The sum of the terms, each scaled by its literal."""
    atoms: dict[Atom, Fraction] = {}
    constant: Exact = Fraction(0)
    for scale, term in parts:
        if math.isinf(scale) and term.atoms:
            raise ArithmeticError("an infinity scales a value")
        for atom, coefficient in term.atoms.items():
            atoms[atom] = atoms.get(atom, 0) + scale * coefficient
        constant += scale * term.constant
    if math.isnan(constant):
        raise ArithmeticError("NaN")
    if math.isinf(constant):
        # A value a kernel computes is finite, so an infinity it adds is the sum.
        return Term(frozendict(), constant)
    return Term(frozendict({atom: coefficient for atom, coefficient in atoms.items() if coefficient}), constant)


def _product(one: Term, other: Term) -> Term:
    """A literal scales the other operand. Any other product is one atom, and the scale of each operand stands on it:
    ``(2 * x + 2 * y) * z`` is ``2 * ((x + y) * z)``, as a scale goes into a sum and a product has no nesting."""
    for scale, term in ((one, other), (other, one)):
        if not scale.atoms:
            return _sum([(scale.constant, term)])
    whole, operands = Fraction(1), []
    for term in (one, other):
        leading = term.atoms[min(term.atoms, key=lambda atom: atom.digest)]
        whole *= leading
        operands += _operands("multiply", _sum([(1 / leading, term)]))
    return _sum([(whole, _applied("multiply", operands))])


def _maximum(one: Term, other: Term) -> Term:
    """The largest of the literals stands as one operand, and ``-inf`` as none. An operand stands once: the maximum of a
    value and itself is the value."""
    operands = [*dict.fromkeys([*_operands("maximum", one), *_operands("maximum", other)])]
    literal = max((term.constant for term in operands if not term.atoms), default=-math.inf)
    operands = [term for term in operands if term.atoms]
    if literal != -math.inf or not operands:
        operands.append(_number(literal))
    return operands[0] if len(operands) == 1 else _applied("maximum", operands)


def _operands(operation: str, term: Term) -> tuple[Term, ...]:
    """The operands ``term`` brings to ``operation``, which has no nesting."""
    atom = term.atom
    return atom.operands if isinstance(atom, Applied) and atom.operation == operation else (term,)


def _applied(operation: str, operands: Iterable[Term]) -> Term:
    """The operation as an atom; its operands have no order."""
    ordered = tuple(sorted(operands, key=lambda term: term.digest))
    return Term(frozendict({Applied(operation, ordered): Fraction(1)}))


def _opaque(operation: str, operands: tuple[Term, ...]) -> Term:
    """An operation nothing is known of but its operands. On literals it is its value: a quotient is exact, any other
    the ``f32`` it computes. Two quotients are known: one by a number whose reciprocal is exact, a power of two, is the
    product by it, and zero over a value is zero, since a value a kernel computes is finite."""
    if operation == "divide" and operands[0].atoms and _exact_reciprocal(operands[1]):
        return _sum([(1 / operands[1].constant, operands[0])])
    if operation == "divide" and operands[0] == _number(0) and operands[1].atoms:
        return operands[0]
    if any(term.atoms for term in operands):
        return Term(frozendict({Applied(operation, operands): Fraction(1)}))
    if operation == "divide":
        return _number(operands[0].constant / operands[1].constant)
    with np.errstate(all="ignore"):
        return _number(float(ElementwiseImpl(operation)(*(np.float32(float(term.constant)) for term in operands))))


def _exact_reciprocal(term: Term) -> bool:
    """Whether ``term`` is a number whose reciprocal an ``f32`` holds exactly: ``2 ** k`` or its negative, for a whole
    ``k`` from -126 to 126. The test is on whole numbers: a logarithm rounds, and takes ``2 ** 53 - 1`` for a power."""
    if term.atoms or isinstance(term.constant, float) or term.constant == 0:
        return False
    size = abs(term.constant)
    whole = size.numerator if size.denominator == 1 else size.denominator if size.numerator == 1 else 0
    return whole > 0 and whole & (whole - 1) == 0 and whole.bit_length() <= 127


#: The operations of a value, by name.
_OPERATIONS = {
    "add": lambda a, b: _sum([(1, a), (1, b)]),
    "subtract": lambda a, b: _sum([(1, a), (-1, b)]),
    "negative": lambda a: _sum([(-1, a)]),
    "multiply": _product,
    "maximum": _maximum,
    **{name: lambda *operands, name=name: _opaque(name, operands) for name in ("divide", "exp", "rsqrt", "silu", "sin", "cos")},
}


# --- the opset -------------------------------------------------------------------------------------------------------

#: What each statement of the opset leaves at its default.
_PLAIN = {
    Loop: {"step": None, "unroll": False, "unrolled": False},
    Load: {"carried": ""},
    Assign: {},
    Let: {},
    Accum: {"base": None},
    Write: {"atomic": False, "swizzle": "NONE"},
}


def _is_whole(e: Expression) -> bool:
    return isinstance(e, Literal) and e.dtype == "int"


def _check_index(stmt: Statement, e: Expression, coordinates: frozenset[str]) -> None:
    """``e`` is a sum of coordinates and integers, and of quotients and remainders of such."""
    if _is_whole(e) or (isinstance(e, Var) and e.name in coordinates):
        return
    if isinstance(e, FunctionCallExpression) and e.name == "negative":
        return _check_index(stmt, e.args[0], coordinates)
    if not isinstance(e, BinaryExpression):
        raise OutsideOpset(stmt, f"{e} is no index of its loops")
    allowed = {
        "+": True,
        "-": True,
        "*": _is_whole(e.left) or _is_whole(e.right),
        "/": _is_whole(e.right) and e.right.value > 0,
        "%": _is_whole(e.right) and e.right.value > 0,
    }
    if not allowed.get(e.op, False):
        raise OutsideOpset(stmt, f"{e} is no operation of an index here")
    for operand in (e.left, e.right):
        _check_index(stmt, operand, coordinates)


def _check_value(stmt: Statement, e: Expression, values: set[str]) -> None:
    for part in e.subterms():
        if isinstance(part, Var):
            if part.name not in values:
                raise OutsideOpset(stmt, f"{part} is no value computed ahead of it")
        elif isinstance(part, (BinaryExpression, FunctionCallExpression)):
            if part.operation.name not in _OPERATIONS:
                raise OutsideOpset(stmt, f"{part.operation.name} is no operation of the opset")
        elif not isinstance(part, Literal) or part.dtype == "bool":
            raise OutsideOpset(stmt, f"{part} is no expression of the opset")


def _check(body: Body, coordinates: frozenset[str], folded: tuple[str, ...], values: set[str]) -> dict[str, str]:
    """Holds ``body`` to the opset, under loops over ``coordinates``, where ``values`` can be read. A reduction in it
    folds the loops ``folded``. Returns the reductions no loop of ``body`` starts, each with its operation: a loop
    around does, and only behind that loop can one be read."""
    running: dict[str, str] = {}
    for stmt in body:
        if type(stmt) not in _PLAIN:
            raise OutsideOpset(stmt, f"{type(stmt).__name__} is no statement of the opset")
        for field, plain in _PLAIN[type(stmt)].items():
            if getattr(stmt, field) != plain:
                raise OutsideOpset(stmt, f"it states {field}")
        dtype = getattr(stmt, "value_dtype" if isinstance(stmt, Write) else "dtype", None)
        if dtype is not None and dtype.name != "f32":
            raise OutsideOpset(stmt, "every value is f32")
        for index in getattr(stmt, "index", ()):
            _check_index(stmt, index, coordinates)
        bound = (stmt.axis.name,) if isinstance(stmt, Loop) else stmt.defines()
        if any(name in values or name in coordinates for name in bound):
            raise OutsideOpset(stmt, "it binds a name that is bound")

        if isinstance(stmt, Loop):
            inside = _check_loop(stmt, coordinates, folded, values)
            if stmt.seed:
                values |= inside.keys()
            else:
                running |= inside
        elif isinstance(stmt, Accum):
            _check_value(stmt, stmt.value, values)
            if stmt.op.name not in ("add", "maximum") or running.setdefault(stmt.name, stmt.op.name) != stmt.op.name:
                raise OutsideOpset(stmt, "it is no one reduction by add or maximum")
            if not folded or set(stmt.axes) != set(folded):
                raise OutsideOpset(stmt, f"the loops it folds are {', '.join(folded) or 'none'}")
        elif isinstance(stmt, Write):
            if len(stmt.values) != 1 or stmt.values[0] not in values:
                raise OutsideOpset(stmt, "it stores no one value computed ahead of it")
        else:
            if isinstance(stmt, Let) and not isinstance(stmt.value, Literal):
                raise OutsideOpset(stmt, "it binds no literal")
            if isinstance(stmt, (Assign, Let)):
                _check_value(stmt, stmt.value, values)
            if len(bound) != 1:
                raise OutsideOpset(stmt, "it binds more than one value")
            values |= set(bound)
    return running


def _check_loop(loop: Loop, coordinates: frozenset[str], folded: tuple[str, ...], values: set[str]) -> dict[str, str]:
    axis = loop.axis
    if axis.window is not None or not axis.extent.is_static:
        raise OutsideOpset(loop, "its size is no number")
    if loop.range is not None:
        start, end = loop.range
        if not (_is_whole(start) and start.value == 0) or any(isinstance(stmt, Write) for stmt in loop.body.iter()):
            raise OutsideOpset(loop, "a range is of a reduction, from zero")
        _check_index(loop, end, coordinates)
    inner = (axis.name,) if loop.seed else (*folded, axis.name)
    return _check(loop.body, coordinates | {axis.name}, inner, set(values))


# --- a kernel, run on symbols ----------------------------------------------------------------------------------------


class _Symbols(Run):
    """The run of a kernel of the opset with a :class:`Term` for each number: :class:`Run` walks the loops and starts
    the reductions."""

    def _body(self, kernel: Body, at: dict, types: dict, walk: None) -> None:
        for stmt in kernel:
            try:
                self._statement(stmt, at, types)
            except ArithmeticError as error:
                raise OutsideOpset(stmt, f"it computes no number ({error})") from error

    def _statement(self, stmt: Statement, at: dict, types: dict) -> None:
        if isinstance(stmt, Loop):
            if stmt.range is not None and stmt.range[1].eval(at) > stmt.axis.extent.as_static():
                raise OutsideOpset(stmt, "its range leaves its axis")
            self._trips(stmt, at, types, None)
        elif isinstance(stmt, Load):
            at[stmt.names[0]] = Term(frozendict({Cell(stmt.input, self._place(stmt, at)): Fraction(1)}))
        elif isinstance(stmt, (Assign, Let)):
            at[stmt.name] = self._value(stmt.value, at)
        elif isinstance(stmt, Accum):
            at[stmt.name] = _OPERATIONS[stmt.op.name](self._value(Var(stmt.name), at), self._value(stmt.value, at))
        elif isinstance(stmt, Write):
            cell = stmt.output, self._place(stmt, at)
            if cell in self.stored:
                raise OutsideOpset(stmt, f"it stores {Cell(*cell)} a second time")
            self.stored[cell] = self._value(Var(stmt.values[0]), at)

    @staticmethod
    def _place(stmt: Load | Write, at: dict) -> tuple[int, ...]:
        place = tuple(int(index.eval(at)) for index in stmt.index)
        if any(coordinate < 0 for coordinate in place):
            raise OutsideOpset(stmt, f"{place} is no cell")
        return place

    def _value(self, e: Expression, at: dict) -> Term:
        if isinstance(e, Var):
            held = at[e.name]
            if isinstance(held, Term):
                return held
            # A loop starts a reduction from a number: zero for a sum, and `-1e30` for a maximum, which is an operand
            # of the maximum like any other. A kernel holds it as an `f32`, and a kernel spells it `-1e30`: one number.
            return _number(math.copysign(1e30, held) if abs(held) >= STARTED else held)
        if isinstance(e, Literal):
            return _number(e.value)
        return _OPERATIONS[e.operation.name](*(self._value(operand, at) for operand in e.operands))


# --- the two readings of a kernel ------------------------------------------------------------------------------------


def table(body: Body) -> dict[tuple[str, tuple[int, ...]], Term]:
    """What ``body`` stores, by buffer and place, as terms of the input cells. Raises :class:`OutsideOpset` for a body
    outside the opset."""
    values: set[str] = set()
    for name in _check(body, frozenset(), (), values):
        raise OutsideOpset(next(s for s in body.iter() if isinstance(s, Accum) and s.name == name), "no loop starts it")
    loaded = {stmt.input for stmt in body.iter() if isinstance(stmt, Load)}
    for stmt in body.iter():
        if isinstance(stmt, Write) and stmt.output in loaded:
            raise OutsideOpset(stmt, "it stores a buffer the kernel loads")
    return _Symbols(body).stored


def form(body: Body) -> str:
    """The normal form of ``body`` written out: what a kernel's identity reads.

    ``written_out`` alone is one layer short of it. The normal form cuts a loop into its digits as its last step, so a
    body written out with no normal form taken keeps its loops as they were given."""
    return str(written_out(normalize_body(body)))
