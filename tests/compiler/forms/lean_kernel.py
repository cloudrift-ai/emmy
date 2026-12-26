"""A Loop IR kernel as the Lean proof holds one, and the tables of the two sides in one spelling.

:func:`lean_kernel` writes a body as the JSON the program ``check`` of ``proofs/`` reads: the data type ``Kernel`` of
``proofs/NormalForm/Opset.lean``, as Lean derives its JSON. In it the names of loops, of values and of buffers are
numbers, every loop and every statement that defines a value has its own, and each buffer states its sizes. A Loop IR
kernel states no size, so a buffer ends at the last cell the kernel reads or stores.

:func:`of_python` and :func:`of_lean` spell a term of ``unroll.py`` and a term the program printed. The spelling applies
no law. It only fixes what each side is free to choose: the order of the operands of a sum, a product and a maximum, and
which operand of a sum has the coefficient 1 where the sum is a factor of a product.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from itertools import count

from emmy.compiler.ir.expression import Expression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Assign, Body, Let, Load, Loop, Statement, Write
from tests.compiler.forms.kernels import Run
from tests.compiler.forms.unroll import Cell, Exact, Term


class NoLeanWord(ValueError):
    """The kernel holds something the Lean opset has no word for. The message names the statement and what it is."""

    def __init__(self, stmt: Statement, why: str) -> None:
        super().__init__(f"{str(stmt).splitlines()[0].removesuffix(':')}: {why}")


# --- a kernel --------------------------------------------------------------------------------------------------------

_INDEX = {"add": "add", "subtract": "sub"}
_VALUE = {"add": "add", "subtract": "sub", "multiply": "mul", "maximum": "max", "divide": "div"}
_FUNCTIONS = ("exp", "rsqrt", "silu", "sin", "cos")


def lean_kernel(body: Body) -> tuple[dict, list[str]]:
    """``body``, a kernel ``table`` reads, as the program reads it, and the name of each buffer by its number. Raises
    :class:`NoLeanWord` where Lean has no word for it."""
    ran = _Ran(body)
    inputs: dict[str, list[int]] = {}
    for (buffer, _), (_, last) in ran.read.items():
        inputs.setdefault(buffer, []).append(last + 1)
    outputs = {
        buffer: [max(places) + 1 for places in zip(*(place for name, place in ran.stored if name == buffer), strict=True)]
        for buffer in sorted({name for name, _ in ran.stored})
    }
    names = [*inputs, *outputs]
    written = _Written(names)
    kernel = {
        "inputs": [[names.index(buffer), sizes] for buffer, sizes in inputs.items()],
        "outputs": [[names.index(buffer), sizes] for buffer, sizes in outputs.items()],
        "body": written.statements(body, {}, {})[0],
    }
    return kernel, names


class _Ran(Run):
    """The run that gives each buffer its sizes. A loop of a well-formed Lean kernel takes a trip wherever it stands."""

    def _trips(self, loop: Loop, at: dict, types: dict, walk: None) -> None:
        last = loop.axis.extent.as_static() if loop.range is None else loop.range[1].eval(at)
        if last < 1:
            raise NoLeanWord(loop, "it takes no trip")
        super()._trips(loop, at, types, walk)


class _Written:
    """The statements of one kernel, written out. It hands out the numbers that stand for names."""

    def __init__(self, buffers: list[str]) -> None:
        self._buffers = buffers
        self._loops, self._values = count(), count()

    def statements(self, body: Body, loops: dict[str, int], values: dict[str, int]) -> tuple[list[dict], dict[str, int]]:
        """``body`` under ``loops``, outermost first, where ``values`` can be read. Also gives the reductions in it that a
        loop around it starts."""
        out: list[dict] = []
        running: dict[str, int] = {}
        for stmt in body:
            if isinstance(stmt, Loop):
                axis = next(self._loops)
                inner, folded = self.statements(stmt.body, {**loops, stmt.axis.name: axis}, dict(values))
                end = None if stmt.range is None else self._index(stmt, stmt.range[1], loops)
                out.append({"loop": {"axis": axis, "extent": stmt.axis.extent.as_static(), "range": end, "body": inner}})
                if stmt.seed:
                    values |= folded
                    continue
            elif isinstance(stmt, Accum):
                folded = {stmt.name: next(self._values)}
                over = [number for name, number in loops.items() if name in stmt.axes]
                value = self._value(stmt, stmt.value, values)
                out.append({"accum": {"value": folded[stmt.name], "op": stmt.op.name, "e": value, "over": over}})
            else:
                out.append(self._plain(stmt, loops, values))
                continue
            if running.keys() & folded.keys():
                raise NoLeanWord(stmt, "a second statement goes on with a reduction")
            running |= folded
        return out, running

    def _plain(self, stmt: Statement, loops: dict[str, int], values: dict[str, int]) -> dict:
        if isinstance(stmt, Write):
            stored = self._value(stmt, Var(stmt.values[0]), values)
            return {"write": {"buffer": self._buffers.index(stmt.output), "index": self._place(stmt, loops), "e": stored}}
        if isinstance(stmt, Load):
            word = {"load": {"buffer": self._buffers.index(stmt.input), "index": self._place(stmt, loops)}}
        elif isinstance(stmt, (Assign, Let)):
            word = {"assign": {"e": self._value(stmt, stmt.value, values)}}
        else:
            raise NoLeanWord(stmt, f"{type(stmt).__name__} is no statement of the Lean opset")
        (name,), (fields,) = stmt.defines(), word.values()
        fields["value"] = values[name] = next(self._values)
        return word

    def _place(self, stmt: Load | Write, loops: dict[str, int]) -> list[dict]:
        return [self._index(stmt, index, loops) for index in stmt.index]

    def _index(self, stmt: Statement, e: Expression, loops: dict[str, int]) -> dict:
        if isinstance(e, Var):
            return {"axis": {"a": loops[e.name]}}
        if isinstance(e, Literal):
            return {"lit": {"n": e.value}}
        operation, operands = e.operation.name, e.operands
        if operation in _INDEX:
            i, j = (self._index(stmt, operand, loops) for operand in operands)
            return {_INDEX[operation]: {"i": i, "j": j}}
        if operation == "negative":
            return {"mul": {"n": -1, "i": self._index(stmt, operands[0], loops)}}
        if operation == "multiply":
            number, i = operands if isinstance(operands[0], Literal) else reversed(operands)
            return {"mul": {"n": number.value, "i": self._index(stmt, i, loops)}}
        if operation in ("divide", "remainder"):
            i, number = operands
            return {"div" if operation == "divide" else "mod": {"i": self._index(stmt, i, loops), "n": number.value}}
        raise NoLeanWord(stmt, f"{operation} is no operation of an index in the Lean opset")

    def _value(self, stmt: Statement, e: Expression, values: dict[str, int]) -> dict:
        if isinstance(e, Var):
            return {"leaf": {"a": values[e.name]}}
        if isinstance(e, Literal):
            if math.isinf(e.value):
                raise NoLeanWord(stmt, "a literal of the Lean opset is no infinity")
            return {"lit": {"q": Fraction(e.value).as_integer_ratio()}}
        operation, operands = e.operation.name, [self._value(stmt, operand, values) for operand in e.operands]
        if operation in _VALUE:
            return {_VALUE[operation]: dict(zip("xy", operands, strict=True))}
        if operation == "negative":
            return {"neg": {"x": operands[0]}}
        if operation in _FUNCTIONS:
            return {"call": {"f": operation, "x": operands[0]}}
        raise NoLeanWord(stmt, f"{operation} is no operation of a value in the Lean opset")


# --- a term ----------------------------------------------------------------------------------------------------------

#: A sum in the common spelling: the coefficient of each operand by its text, and the constant.
Sum = tuple[dict[str, Fraction], Exact]


def of_python(term: Term) -> str:
    return _text(_python_sum(term))


def of_lean(term: dict, buffers: list[str]) -> str:
    return _text(_lean_sum(term, buffers))


def has_maximum_of_one(term: dict) -> bool:
    """Whether a term the program printed holds a maximum of one operand."""
    if "cell" in term:
        return False
    operands = [operand for group in term["apply"]["groups"] for operand in group]
    return (term["apply"]["head"] == "maximum" and len(operands) == 1) or any(map(has_maximum_of_one, operands))


def _python_sum(term: Term) -> Sum:
    def operand(atom: Cell | object) -> tuple[Fraction, str]:
        return (Fraction(1), str(atom)) if isinstance(atom, Cell) else _applied(atom.operation, map(_python_sum, atom.operands))

    return _sum(((coefficient, *operand(atom)) for atom, coefficient in term.atoms.items()), term.constant)


def _lean_sum(term: dict, buffers: list[str]) -> Sum:
    def operand(tree: dict) -> tuple[Fraction, str]:
        if "cell" in tree:
            return Fraction(1), str(Cell(buffers[tree["cell"]["buffer"]], tuple(tree["cell"]["place"])))
        head = tree["apply"]["head"]
        operation = head["call"]["f"] if isinstance(head, dict) else {"product": "multiply"}.get(head, head)
        return _applied(operation, (_lean_sum(inner, buffers) for group in tree["apply"]["groups"] for inner in group))

    total = term["apply"]["head"]["sum"]
    parts = zip(total["coefficients"], term["apply"]["groups"], strict=True)
    return _sum(((Fraction(*number), *operand(tree)) for number, group in parts for tree in group), Fraction(*total["constant"]))


def _sum(operands: Iterable[tuple[Fraction, Fraction, str]], constant: Exact) -> Sum:
    """A sum of operands, each with its coefficient, the scale that came out of it, and its text."""
    coefficients: dict[str, Fraction] = {}
    for coefficient, scale, text in operands:
        assert text not in coefficients, f"{text} stands twice in a sum"
        coefficients[text] = coefficient * scale
    return coefficients, constant


def _applied(operation: str, operands: Iterable[Sum]) -> tuple[Fraction, str]:
    """An operation with its operands, and the scale that comes out of it: that of the factors of a product, each
    divided by the coefficient of its first operand in the order of their texts."""
    whole, operands = Fraction(1), list(operands)
    if operation == "multiply":
        for at, (coefficients, constant) in enumerate(operands):
            leading = coefficients[min(coefficients)]
            whole *= leading
            operands[at] = {text: value / leading for text, value in coefficients.items()}, constant / leading
    texts = map(_text, operands)
    return whole, f"{operation}({', '.join(sorted(texts) if operation in ('multiply', 'maximum') else texts)})"


def _text(total: Sum) -> str:
    coefficients, constant = total
    parts = [text if value == 1 else f"{value}*{text}" for text, value in sorted(coefficients.items())]
    return " + ".join([*parts, str(constant)] if constant or not parts else parts)
