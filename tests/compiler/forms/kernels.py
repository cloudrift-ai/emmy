"""Loop IR kernels run on the host, and random small kernels to run: what ``test_answers.py`` checks a normal form by.

Three parts. :class:`Run` runs a kernel over made-up buffers: the cell of one that is loaded is a number its name and
its place decide, so a kernel and its normal form read the same numbers wherever they read. :class:`Made` makes a
small kernel from a seed. :func:`checked` holds a kernel and its normal form to one answer.

A number is as an expression holds it: a Python ``int``, a ``float`` or a ``bool``. A dtype is its name.
"""

from __future__ import annotations

import math
import struct
from functools import cache

import emmy.emmy_ir as ir
import numpy as np

from emmy.compiler.ir.expression import BinaryExpression, Expression, FunctionCallExpression, Literal, TernaryExpression, Var
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Cond,
    Init,
    Let,
    Load,
    Loop,
    Recur,
    Select,
    Subroutine,
    Write,
    normalize_body,
    parse_body,
)
from tests.compiler.helpers import afresh, same_computation

Number = int | float | bool
Types = dict[str, str]

# --- numbers ---------------------------------------------------------------------------------------------------------

_FLOATS = frozenset({"f32", "f16", "bf16"})
_WHOLE = frozenset({"i16", "i32", "i64", "u8", "u16", "u32", "u64", "bool"})
#: The operations an expression spells between its two operands.
_INFIX = frozenset(
    "add subtract multiply divide floor_divide remainder left_shift right_shift bitwise_and bitwise_or bitwise_xor "
    "less greater less_equal greater_equal equal not_equal logical_and logical_or".split()
)

#: From this size on a number stands for an infinity: a maximum of nothing is what a kernel starts it from.
STARTED = 1e25


def _whole(value: Number) -> bool:
    """Whether ``value`` is an integer that is no truth value."""
    return type(value) is int


def _truthy(value: Number) -> bool:
    return float(value) != 0.0


def _as_int(value: Number) -> int:
    """``int(value)``: a float goes toward zero, and one that is no number has no integer."""
    return math.trunc(value)


def _wrapped(value: Number, bits: int, signed: bool) -> int:
    """``value`` as an integer of ``bits`` bits: a float goes toward zero, to the nearest number 128 bits hold."""
    number = float(value)
    if _whole(value):
        whole = value
    elif math.isnan(number):
        whole = 0
    else:
        whole = min(math.trunc(max(-(2.0**127), min(number, 2.0**127))), 2**127 - 1)
    low = whole % (1 << bits)
    return low - (1 << bits) if signed and low >= 1 << (bits - 1) else low


def converted(value: Number, dtype: str) -> Number:
    """``value`` as a number of ``dtype``. A 16-bit float is an infinity past its largest number, and is not rounded:
    a sum taken in another order rounds another way."""
    number = float(value)
    if dtype == "f16" and abs(number) >= 65520.0:
        return math.copysign(math.inf, number)
    if dtype in _FLOATS:
        return number
    if dtype == "bool":
        return int(_truthy(value))
    return _wrapped(value, 8, False) if dtype == "u8" else _wrapped(value, 32, True)


def _sum(a: float, b: float) -> float:
    """The sum of two numbers, and no number where two that stand for infinities cancel: what is left is what the
    order of the sum left."""
    total = a + b
    return math.nan if abs(a) >= STARTED and abs(total) < STARTED else total


_INTEGERS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    # Division over integers is the index quotient, which floors.
    "divide": lambda a, b: a // b,
    "floor_divide": lambda a, b: a // b,
    "remainder": lambda a, b: a % b,
}
_TESTS = {
    "less": lambda a, b: a < b,
    "less_equal": lambda a, b: a <= b,
    "greater": lambda a, b: a > b,
    "greater_equal": lambda a, b: a >= b,
    "equal": lambda a, b: a == b,
    "not_equal": lambda a, b: a != b,
}


def _operator(op: str, left: Number, right: Number) -> Number:
    """An operator over two numbers, as an expression evaluates it: integers stay integers, a quotient of two floors
    and of any other is the true one, a comparison compares the numbers, and a test reads truth values. The operators
    on bits are not run here: no kernel of these tests holds one."""
    if op == "divide" and (isinstance(left, float) or isinstance(right, float)):
        with np.errstate(all="ignore"):
            return float(np.float64(left) / np.float64(right))
    if op in _INTEGERS:
        value = _INTEGERS[op](_as_int(left), _as_int(right))
        if not -(2**63) <= value < 2**63:
            raise OverflowError("integer overflow")
        return value
    if op in _TESTS:
        return _TESTS[op](float(left), float(right))
    if op == "logical_and":
        return _truthy(left) and _truthy(right)
    if op == "logical_or":
        return _truthy(left) or _truthy(right)
    raise NotImplementedError(f"{op} is not run here")


def _applied(operation, args: list[Number]) -> Number:
    """``operation``, an ``ElementwiseImpl``, of numbers. Arithmetic is as a card does it: the simplifier's takes zero
    times an infinity for zero."""
    op, floats = operation.name, any(not _whole(arg) for arg in args)
    match op, args:
        case "add", [a, b] if floats:
            return _sum(float(a), float(b))
        case "subtract", [a, b] if floats:
            return _sum(float(a), -float(b))
        case "multiply", [a, b] if floats:
            return float(a) * float(b)
        case "negative", [x]:
            return -x if _whole(x) else 0.0 - float(x)
        case "where", [test, yes, no]:
            return yes if _truthy(test) else no
        case "minimum", [a, b] if not floats:
            return min(a, b)
        case "maximum", [a, b] if not floats:
            return max(a, b)
        case _, [a, b] if op in _INFIX:
            return _operator(op, a, b)
        case _, [_] | [_, _]:
            # Any other function computes on 32-bit floats, as NumPy does.
            with np.errstate(all="ignore"):
                return float(operation(*(np.float32(arg) for arg in args)))
    raise NotImplementedError(f"{op} is not run here")


# --- types -----------------------------------------------------------------------------------------------------------


def _whatever(types: Types, promotes) -> str | None:
    """What ``promotes``, a promotion over the types it asks of names, gives whatever the types are that ``types``
    does not hold: a promotion of one ``f32`` is ``f32``, and any other follows from every type in it."""
    missing = False

    def at(unknown: str) -> str:
        def of(name: str) -> str:
            nonlocal missing
            if name in types:
                return types[name]
            missing = True
            return unknown

        return promotes(of)

    half, integer = at("f16"), at("i32")
    return half if not missing or (half == "f32" and integer == "f32") else None


def _type_under(value: Expression, types: Types) -> str | None:
    """The type ``value`` computes at where its names have the types ``types``; ``None`` where one of them has none
    there and the type follows from it."""
    return _whatever(types, lambda of: ir.assigned_dtype(value, of))


def _literal_binding(stmt) -> bool:
    """Whether the statement ``stmt`` binds its name to a literal that reads through as itself: a float constant at the default
    precision, or an integer constant with no declared width."""
    if not isinstance(stmt, (Let, Assign)) or not isinstance(stmt.value, Literal):
        return False
    said = stmt.dtype and stmt.dtype.name
    return {"float": said in (None, "f32"), "int": said is None, "bool": False}[stmt.value.dtype]


def _returned(sub: Subroutine, made: dict) -> str | None:
    """The type of what ``sub`` returns, read once. A recurrence is its seed or what its step returns, so it has the
    promotion of the two, the step reading it at that type; none where no one type is both."""
    key = (sub, None)
    if key in made:
        return made[key]
    if sub.seed is None:
        return _returns(sub, None, made)
    seeded = _returned(sub.seed, made) if isinstance(sub.seed, Subroutine) else _type_under(sub.seed, {})

    def held(state: str) -> str | None:
        step = _returns(sub, state, made)
        return None if step is None else ir.dtype_promote("where", [state, step])

    dtype = None if seeded is None else held(seeded)
    if dtype is not None and held(dtype) != dtype:
        dtype = None
    made[key] = dtype
    return dtype


def _returns(sub: Subroutine, state: str | None, made: dict) -> str | None:
    """The type of what the body of ``sub`` returns where the recurrence it reads a step back has the type ``state``."""
    key = (sub, state)
    if key not in made:
        made[key] = value_types(sub.body, state, made).get(sub.result)
    return made[key]


def value_types(body: Body, state: str | None = None, made: dict | None = None) -> Types:
    """The type of each value ``body`` defines, at any depth: the one its statement says, else the one its operands
    give it together. A name the body only reads is a coordinate, an integer. A value whose operands do not all say
    their types has none here, but where the others decide it. ``state`` is the type of the recurrence the body reads
    a step back, where it is a step.

    The crate's ``types::value_types``, which the extension does not export."""
    made = {} if made is None else made
    types: Types = dict.fromkeys(body.axis_names | body.free, "i32")
    literals: dict[str, Expression] = {}

    def of(value: Expression) -> str | None:
        through = any(name in literals for name in value.free_vars())
        return _type_under(value.substitute(literals) if through else value, types)

    def given(stmt) -> str | None:
        """The type the operands of the statement ``stmt`` give it."""
        if isinstance(stmt, Call) and stmt.target.open:
            # A value of a step reads the recurrence the call names, or the one whose step holds the call.
            return _returns(stmt.target, state if stmt.recur is None else _returned(stmt.recur, made), made)
        if isinstance(stmt, Call):
            return _returned(stmt.target, made)
        if isinstance(stmt, Recur):
            return state
        if isinstance(stmt, (Assign, Let)):
            return of(stmt.value)
        if isinstance(stmt, Accum):
            value = of(stmt.value)
            if value is None:
                return None if stmt.op.selecting else "f32"
            return ir.folded_dtype(stmt.op.name, value)
        if isinstance(stmt, Select):
            return _whatever(types, lambda of: ir.dtype_promote("where", [of(branch.value) for branch in stmt.branches]))
        return None

    for stmt in body.iter():
        if _literal_binding(stmt):
            literals[stmt.name] = stmt.value
        said = getattr(stmt, "dtype", None)
        dtype = given(stmt) if said is None else said.name
        if dtype is not None:
            types.update(dict.fromkeys(stmt.defines(), dtype))
    return types


# --- a kernel, run ---------------------------------------------------------------------------------------------------

_MASK = (1 << 64) - 1


def _hashed(data: bytes) -> int:
    """SipHash-1-3 of ``data`` under a zero key: what Rust's ``DefaultHasher`` gives of the bytes written to it."""
    v = [0x736F6D6570736575, 0x646F72616E646F6D, 0x6C7967656E657261, 0x7465646279746573]

    def rotated(x: int, by: int) -> int:
        return ((x << by) | (x >> (64 - by))) & _MASK

    def round_() -> None:
        v[0] = (v[0] + v[1]) & _MASK
        v[1] = rotated(v[1], 13) ^ v[0]
        v[0] = rotated(v[0], 32)
        v[2] = (v[2] + v[3]) & _MASK
        v[3] = rotated(v[3], 16) ^ v[2]
        v[0] = (v[0] + v[3]) & _MASK
        v[3] = rotated(v[3], 21) ^ v[0]
        v[2] = (v[2] + v[1]) & _MASK
        v[1] = rotated(v[1], 17) ^ v[2]
        v[2] = rotated(v[2], 32)

    whole = len(data) - len(data) % 8
    words = [int.from_bytes(data[at : at + 8], "little") for at in range(0, whole, 8)]
    words.append(int.from_bytes(data[whole:], "little") | (len(data) & 0xFF) << 56)
    for word in words:
        v[3] ^= word
        round_()
        v[0] ^= word
    v[2] ^= 0xFF
    for _ in range(3):
        round_()
    return v[0] ^ v[1] ^ v[2] ^ v[3]


@cache
def cell(buffer: str, place: tuple[int, ...]) -> int:
    """The number, under 4001, the cell of ``buffer`` at ``place`` holds: the hash Rust gives the pair
    ``(&str, &Vec<i64>)``, which writes the name's bytes and ``0xff``, the count of the place and its integers."""
    return _hashed(buffer.encode() + b"\xff" + struct.pack(f"<Q{len(place)}q", len(place), *place)) % 4001


def _computed(e: Expression, at: dict[str, Number], types: Types) -> str:
    """The type ``e`` computes at: a name of no known type is a coordinate where it holds a whole number, and an
    ``f32``."""
    return ir.promoted_dtype(e, lambda name: types.get(name) or ("i32" if _whole(at.get(name)) else "f32"))


def evaluated(e: Expression, at: dict[str, Number], types: Types, stated: str | None = None) -> Number:
    """``e`` where the statement that computes it says ``stated``, each operation inside it at the type of its
    operands."""
    if isinstance(e, Var):
        value = at[e.name]
    elif isinstance(e, (BinaryExpression, FunctionCallExpression)):
        value = _applied(e.operation, [evaluated(arg, at, types) for arg in e.operands])
        # A place, or a test of one, is whole numbers throughout.
        if not any(name in types for name in e.free_vars()):
            return value if stated is None else converted(value, stated)
        dtype = _computed(e, at, types)
        # It computes at 32 bits where the statement says so.
        if not (dtype == "f16" and stated not in (None, "f16")):
            value = converted(value, dtype)
    elif isinstance(e, TernaryExpression):
        value = evaluated(e.if_true if _truthy(evaluated(e.cond, at, types)) else e.if_false, at, types)
    elif isinstance(e, Literal):
        value = e.value
    else:
        raise NotImplementedError(f"{e} is not run here")
    return value if stated is None else converted(value, stated)


def _place(index, at: dict[str, Number]) -> tuple[int, ...]:
    """The integers the expressions ``index`` hold."""
    return tuple(_as_int(evaluated(e, at, {})) for e in index)


def _escaping_states(body: Body) -> set[str]:
    """The accumulators a statement over ``body`` still binds after it closes: this scope's own, and those of a nested
    loop that does not seed its own or of either branch of a conditional."""
    out = {stmt.name for stmt in body if isinstance(stmt, Accum)}
    for stmt in body:
        if isinstance(stmt, Loop) and not stmt.seed:
            out |= _escaping_states(stmt.body)
        elif isinstance(stmt, Cond):
            out |= _escaping_states(stmt.body) | _escaping_states(stmt.else_body)
    return out


class Run:
    """A kernel run over made-up buffers: the cell of one that is loaded is a number its name and its place decide."""

    def __init__(self, kernel: Body) -> None:
        #: The least and the last place read of each dimension of each buffer.
        self.read: dict[tuple[str, int], tuple[int, int]] = {}
        self.stored: dict[tuple[str, tuple[int, ...]], float] = {}
        #: The values of the subroutines called so far, by the subroutine, the recurrence it reads, and the place.
        self._called: dict[tuple[Subroutine, Subroutine | None, tuple[int, ...]], Number] = {}
        self._types: dict[Subroutine, Types] = {}
        self._body(kernel, {}, value_types(kernel), None)

    def _call(self, sub: Subroutine, place: tuple[int, ...], walk: Subroutine | None) -> Number:
        """The value of ``sub`` at ``place``, where ``walk`` is the recurrence it reads if it is a value of a step."""
        if sub.seed is not None and place[0] < 0:
            return self._call(sub.seed, place[1:], None) if isinstance(sub.seed, Subroutine) else sub.seed.value
        walk = walk if sub.seed is None else sub
        key = (sub, walk, place)
        if key not in self._called:
            at: dict[str, Number] = dict(zip((axis.name for axis in sub.axes), place, strict=False))
            if sub not in self._types:
                self._types[sub] = value_types(sub.body)
            self._body(sub.body, at, self._types[sub], walk)
            self._called[key] = at[sub.result]
        return self._called[key]

    def _body(self, kernel: Body, at: dict[str, Number], types: Types, walk: Subroutine | None) -> None:
        """Runs ``kernel``, its values in ``at``."""
        for stmt in kernel:
            if isinstance(stmt, Loop):
                self._trips(stmt, at, types, walk)
            elif isinstance(stmt, Cond):
                self._body(stmt.body if _truthy(evaluated(stmt.cond, at, types)) else stmt.else_body, at, types, walk)
            elif isinstance(stmt, Load):
                place = _place(stmt.index, at)
                for dimension, here in enumerate(place):
                    least, last = self.read.get((stmt.input, dimension), (here, here))
                    self.read[stmt.input, dimension] = (min(least, here), max(last, here))
                number, dtype = cell(stmt.input, place), stmt.dtype and stmt.dtype.name
                if dtype == "f16":
                    at[stmt.names[0]] = number / 160.0 - 12.5
                elif dtype == "u8":
                    at[stmt.names[0]] = number % 256
                elif dtype in _WHOLE:
                    at[stmt.names[0]] = number % 41 - 20
                else:
                    at[stmt.names[0]] = number / 2000.0 - 1.0
            elif isinstance(stmt, (Assign, Let)):
                at[stmt.name] = evaluated(stmt.value, at, types, types.get(stmt.name))
            elif isinstance(stmt, Select):
                taken = at[next(branch for branch in stmt.branches if _truthy(evaluated(branch.select, at, {}))).value]
                at[stmt.name] = converted(taken, types[stmt.name]) if stmt.name in types else taken
            elif isinstance(stmt, Accum):
                term, held = evaluated(stmt.value, at, types), at[stmt.name]
                # An extremum keeps a NaN whichever of its terms comes first.
                total = math.nan if math.isnan(held) or math.isnan(term) else _applied(stmt.op, [float(held), float(term)])
                at[stmt.name] = converted(total, types[stmt.name]) if stmt.name in types else total
            elif isinstance(stmt, Write):
                self.stored[stmt.output, _place(stmt.index, at)] = float(at[stmt.values[0]])
            elif isinstance(stmt, Call):
                at[stmt.name] = self._call(stmt.target, _place(stmt.args, at), walk if stmt.recur is None else stmt.recur)
            elif isinstance(stmt, Recur):
                assert walk is not None, "a step reads a recurrence"
                at[stmt.name] = self._call(walk, _place(stmt.args, at), None)
            elif isinstance(stmt, Init):
                at[stmt.name] = float(stmt.identity)
            else:
                raise NotImplementedError(f"{type(stmt).__name__} is not run here")

    def _trips(self, loop: Loop, at: dict[str, Number], types: Types, walk: Subroutine | None) -> None:
        # A loop that seeds starts every reduction that escapes its body, each from what folding nothing gives.
        if loop.seed:
            started = _escaping_states(loop.body)
            for stmt in loop.body.iter():
                if isinstance(stmt, Accum) and stmt.name in started:
                    at[stmt.name] = float(np.float32(stmt.op.identity))
        extent = loop.axis.extent.as_static()
        first, last = (0, extent) if loop.range is None else _place(loop.range, at)
        assert (first >= 0 and last <= extent) or last <= first, "a range leaves its axis"
        for trip in range(first, last):
            at[loop.axis.name] = trip
            self._body(loop.body, at, types, walk)


# --- a kernel, made --------------------------------------------------------------------------------------------------

_INDEX_FORMS = (
    "@",
    "@",
    "@",
    "@ + 1",
    "@ + 2",
    "2 * @",
    "2 * @ + 2",
    "@ / 2",
    "@ % 2",
    "5 - @",
    "1",
    "1 <= @ ? @ - 1 : 0",
    "@ < 2 ? 0 : @ - 2",
    "(# + 3 * @) / 3",
    "2 * ((1 <= # ? @ : 0) / 2) + # % 2",
    "(0 == @ ? # + 2 * @ : 0) / 2",
    "(@ % 2 == 1 && # != #) ? @ : 0",
    "(# % 2 == 1 || @ != 1) ? @ : 0",
)
_GUARDS = ("@ < # + 1", "# <= @", "@ < 2", "1 <= @", "# < 2", "# - 3 <= @", "@ + # < 3")


class Made:
    """A kernel made from a seed: the same text for the same seed, wherever it is made."""

    def __init__(self, seed: int) -> None:
        self.state = (seed + 1) * 0x9E3779B97F4A7C15 & _MASK
        self.text = ""
        self.names = 0
        #: What a load says of its type, as the loads of a joined kernel do: the rules that read a type need it.
        self.typed = ""
        #: Whether the kernel reads buffers of other types than ``f32``, and states types beside them.
        self.mixed = False
        #: The values that are whole numbers.
        self.whole: set[str] = set()

    def pick(self, count: int) -> int:
        """One of ``count`` numbers (an xorshift generator)."""
        self.state ^= self.state << 13 & _MASK
        self.state ^= self.state >> 7
        self.state ^= self.state << 17 & _MASK
        return self.state % count

    def of(self, choices):
        """One of ``choices``."""
        return choices[self.pick(len(choices))]

    def line(self, depth: int, line: str) -> None:
        self.text += f"{'  ' * depth}{line}\n"

    def _name(self) -> str:
        self.names += 1
        return f"v{self.names}"

    def named(self, depth: int, spelled: str) -> str:
        """A value ``spelled``, named."""
        name = self._name()
        self.line(depth, f"{name} = {spelled}")
        return name

    def operation(self, depth: int, spelled: str, of: list[str]) -> str:
        """The operation ``spelled`` of the values ``of``, named, with a type of its own now and then. An integer is
        said of integers alone: a float may be no number an integer holds."""
        whole = all(value in self.whole for value in of)
        dtype = ""
        if self.mixed:
            dtype = self.of(("", "", "i32 ", "u8 ", "f32 ", "f16 ") if whole else ("", "", "f32 ", "f16 "))
        name = self._name()
        self.line(depth, f"{dtype}{name} = {spelled}")
        if whole and not dtype.startswith("f"):
            self.whole.add(name)
        return name

    def header(self, axes: list[str], axis: str) -> str:
        """The header of a loop over ``axis``, over a part of it now and then."""
        trips, around, way = self.of(("2", "3", "4")), self.of(axes), self.pick(8)
        if way == 0:
            return f"for {axis} in 0..{around} + 1 of 8:"
        if way == 1:
            return f"for {axis} in {around}..6 of 6:"
        if way == 2 and trips != "2":
            return f"for {axis} in 1..{trips} of 4:"
        return f"for {axis} in 0..{trips}:"

    def guarded(self, depth: int, axes: list[str], axis: str, op: str, term: str) -> str:
        """``term``, or what folds nothing under one or two tests of ``axis``."""
        if term in self.whole or self.pick(4) > 0:
            return term
        nothing = f"v{self.names}n"
        self.line(depth, f"let f32 {nothing} = {'0.0' if op == 'add' else '-inf'}")
        tests = []
        for _ in range(1 + self.pick(2)):
            around = self.of(axes)
            tests.append(self.of(_GUARDS).replace("@", axis).replace("#", around))
        test = self.of((" && ", " || ")).join(tests)
        one, other = (term, nothing) if self.pick(2) == 0 else (nothing, term)
        chosen = self.named(depth, "select:")
        self.line(depth + 1, f"{one} when {test}")
        self.line(depth + 1, f"{other} when true")
        return chosen

    def index(self, axes: list[str]) -> str:
        axis, other = self.of(axes), self.of(axes)
        return self.of(_INDEX_FORMS).replace("@", axis).replace("#", other)

    def load(self, depth: int, axes: list[str]) -> str:
        row, column = self.index(axes), self.index(axes)
        if self.mixed and self.pick(2) == 0:
            dtype, buffer = (("f16", "H"), ("f16", "H"), ("i32", "N"), ("u8", "U"))[self.pick(4)]
            name = self._name()
            self.line(depth, f"{dtype} {name} = load {buffer}[{row}, {column}]")
            if dtype != "f16":
                self.whole.add(name)
            return name
        buffer = self.of(("X", "X", "Y"))
        return self.loaded(depth, f"{buffer}[{row}, {column}]")

    def loaded(self, depth: int, cell: str) -> str:
        name = self._name()
        self.line(depth, f"{self.typed}{name} = load {cell}")
        return name

    def masking(self, depth: int) -> str:
        """What a mask puts in the place of a value, or adds to it."""
        name = self._name()
        self.line(depth, f"let f32 {name} = {self.of(('-inf', '-inf', '0.0', 'inf'))}")
        return name

    def value(self, depth: int, axes: list[str], left: int) -> str:
        if left == 0:
            return self.load(depth, axes)
        kind = self.pick(6)
        if kind == 0:
            value = self.value(depth, axes, left - 1)
            function = self.of(("exp", "tanh", "-"))
            return self.operation(depth, f"{function}({value})", [value])
        if kind == 1:
            one = self.value(depth, axes, left - 1)
            other = self.value(depth, axes, left - 1)
            op = self.of(("+", "-", "*"))
            if self.mixed and self.pick(4) == 0:
                by = self.of(("0.5", "3", "2.5", "200"))
                self.operation(depth, f"{one} {op} {by}", [one])
            return self.operation(depth, f"{one} {op} {other}", [one, other])
        if kind in (2, 3):
            return self._reduction(depth, axes, left)
        if kind == 4:
            one = self.value(depth, axes, left - 1)
            way = self.pick(3)
            if one in self.whole:
                other = one
            else:
                other = self.value(depth, axes, left - 1) if way == 0 else self.masking(depth)
            axis, other_axis = self.of(axes), self.of(axes)
            test = (f"{axis} < {other_axis} + 1", f"1 <= {axis}", f"{axis} < 2")[self.pick(3)]
            chosen = self.named(depth, "select:")
            self.line(depth + 1, f"{one} when {test}")
            self.line(depth + 1, f"{other} when true")
            return chosen
        # The taps of a window, each written out.
        row, column = self.of(axes), self.index(axes)
        taps = []
        for tap in range(2 + self.pick(3)):
            read = self.loaded(depth, f"X[{row} + {tap}, {column}]")
            weight = self.loaded(depth, f"W[{tap}]")
            taps.append(self.named(depth, f"{read} * {weight}"))
        return self.named(depth, " + ".join(taps))

    def _reduction(self, depth: int, axes: list[str], left: int) -> str:
        axis = ("k", "l", "m")[3 - min(left, 3)]
        total = f"t{self.names}"
        self.names += 1
        self.line(depth, self.header(axes, axis))
        inside = [*axes, axis]
        value = self.value(depth + 1, inside, left - 1)
        weight = self.load(depth + 1, [axes[0], axis])
        term = self.operation(depth + 1, f"{value} * {weight}", [value, weight])
        op = self.of(("add", "add", "maximum"))
        term = self.guarded(depth + 1, axes, axis, op, term)
        update = f"{total} <- {op}({total}, {term}) over {axis}"
        way = self.pick(8)
        if way != 1:
            self.line(depth + 1, update)
        if way == 2:
            # The total is stored while it runs.
            self.line(depth + 1, f"R{total}[{', '.join(inside)}] = {total}")
        elif way == 3:
            # A second statement folds it.
            more = self.load(depth + 1, inside)
            more = self.guarded(depth + 1, axes, axis, op, more)
            self.line(depth + 1, f"{total} <- {op}({total}, {more}) over {axis}")
        if way > 1:
            return total
        # Another reduction reads the total while it runs, behind its update or ahead of it.
        weight = self.load(depth + 1, [axis])
        term = self.named(depth + 1, f"{total} * {weight}")
        self.line(depth + 1, f"{total}r <- add({total}r, {term}) over {axis}")
        if way == 1:
            self.line(depth + 1, update)
        if self.pick(2) == 0:
            return f"{total}r"
        # The total itself is read too, under a test.
        other = self.load(depth, axes)
        chosen = self.named(depth, "select:")
        self.line(depth + 1, f"{total} when {self.of(axes)} < 2")
        self.line(depth + 1, f"{other} when true")
        return self.named(depth, f"{chosen} * {total}r")

    def walk(self, output: str) -> None:
        """A walk over two to five rows, each step a statement, of which some states are stored. Its step moves the
        state by a row; or reads the state of another walk, whose step is a function of the row it reads; or folds a
        sum of rows whose count moves by one or two rows a step, up or down."""
        self.line(0, "for j in 0..3:")
        state = self.loaded(1, "S[j]")
        steps = 2 + self.pick(4)
        function, every = self.of(("", "tanh")), 1 + self.pick(3)
        kind = self.pick(3)
        other = self.loaded(1, "B[0, j]")
        by = (-2, -1, 1, 2)[self.pick(4)]
        first = 1 + self.pick(2) - by * (steps - 1) if by < 0 else 1 + self.pick(3)
        op = self.of(("add", "maximum"))
        for step in range(steps):
            if kind == 0:
                scale = self.loaded(1, f"A[{step}, j]")
                add = self.loaded(1, f"B[{2 * step}, j]")
                moved = self.named(1, f"{function}({scale} * {state})")
                state = self.named(1, f"{moved} + {add}")
            elif kind == 1:
                read = self.loaded(1, f"C[{step}, j]")
                term = self.named(1, f"{read} * {other}")
                other = self.named(1, f"{self.of(('exp', 'tanh'))}({term})")
                state = self.named(1, f"{op}({state}, {term})")
            else:
                self.line(1, f"for a in 0..{first + by * step}:")
                read = self.loaded(2, f"D[{step}, a, j]")
                total = f"t{self.names}"
                self.names += 1
                self.line(2, f"{total} <- add({total}, {read}) over a")
                state = self.named(1, f"{op}({state}, {total})")
            if (steps - 1 - step) % every == 0:
                self.line(1, f"{output}[{step}, j] = {state}")

    def integer(self, left: int) -> str:
        """A sum, quotient or remainder of the coordinates ``i`` and ``j``."""
        axis = self.of(("i", "j"))
        by = self.of(("2", "3", "4"))
        if left == 0:
            offset = self.of(("1", "3", "5"))
            return (f"({axis} + {offset})", f"({offset} - {axis})", axis, axis)[self.pick(4)]
        one, other = self.integer(left - 1), self.integer(left - 1)
        return (
            f"({one} / {by})",
            f"({one} % {by})",
            f"({by} * {one})",
            f"({one} + {by} * {axis} / 4)",
            f"({one} - {other})",
            f"({one} + {other})",
        )[self.pick(6)]

    @staticmethod
    def test(seed: int) -> str:
        """A choice by a test of two such integers."""
        made = Made(seed)
        one, other = made.integer(3), made.integer(3)
        op = made.of(("==", "!=", "<", "<="))
        return (
            "for i in 0..5:\n  for j in 0..3:\n    x = load X[i, j]\n    y = load Y[i, j]\n    v = select:\n"
            f"      y when {one} {op} {other}\n      x when true\n    O[i, j] = v"
        )

    @staticmethod
    def kernel(seed: int) -> str:
        made = Made(seed)
        made.typed = ("", "f32 ")[made.pick(2)]
        made.mixed = made.pick(3) == 0
        # A load that says no type beside one that says its own leaves the type of what reads both to the buffers.
        if made.mixed:
            made.typed = "f32 "
        for output in ("O", "P")[: 1 + made.pick(2)]:
            if made.pick(4) == 0:
                made.walk(output)
                continue
            rows, columns = made.of(("2", "3", "4", "6")), made.of(("2", "4"))
            made.line(0, f"for i in 0..{rows}:")
            made.line(1, f"for j in 0..{columns}:")
            value = made.value(2, ["i", "j"], 3)
            if made.pick(4) == 0:
                # A total of the row, stored while it runs.
                made.line(2, f"{output}t <- add({output}t, {value}) over j")
                made.line(2, f"{output}[i, j] = {output}t")
            else:
                made.line(2, f"{output}[i, j] = {value}")
        return made.text.rstrip()


# --- a kernel, checked -----------------------------------------------------------------------------------------------


def read_while_running(kernel: Body) -> bool:
    """Whether a reduction's total is read while it runs. A subroutine then computes the total its end is read of, and
    that copy is turned and cut on its own: the form of such a kernel may differ from its own normal form."""
    for loop in kernel.iter():
        if not isinstance(loop, Loop):
            continue
        totals = {stmt.name for stmt in loop.body if isinstance(stmt, Accum)}
        for reader in loop.body:
            own = reader.name if isinstance(reader, Accum) else None
            if any(name != own and name in totals for name in reader.deps()):
                return True
    return False


def both_orders(kernel: str) -> tuple[str, str]:
    """``kernel`` with its two parts, each between two ``{part}`` lines, in the order written and in the other."""
    head, first, second, tail = kernel.split("{part}\n")
    return f"{head}{first}{second}{tail}", f"{head}{second}{first}{tail}"


def checked(given: str) -> str:
    """The text of the normal form of ``given``. It stores what ``given`` stores and reads no buffer outside what
    ``given`` reads, and formed again it is the same computation, but for what :func:`read_while_running` says."""
    normal = normalize_body(parse_body(given))
    want, got = Run(parse_body(given)), Run(normal)
    told = f"{given}\n\n{normal}"
    for buffer, (least, last) in got.read.items():
        start, end = want.read[buffer]
        assert least >= min(start, 0) and last <= end, f"{buffer} is read at {least}..={last}\n{told}"
    assert len(want.stored) == len(got.stored), told
    for place, value in want.stored.items():
        other = got.stored[place]
        finite = math.isfinite(value) and math.isfinite(other)
        near = abs(value - other) <= 1e-4 * max(abs(value), 1.0)
        started = max(abs(value), abs(other)) >= STARTED and finite
        assert value == other or (finite and near) or started or math.isnan(value), f"{place}: {value}, {other}\n{told}"
    again = afresh(str(normal))
    settled = again == normal or read_while_running(parse_body(given)) or same_computation(again, normal)
    assert settled, f"{told}\nagain:\n{again}"
    return str(normal)
