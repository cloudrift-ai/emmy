"""The parts of a transformer layer as kernels: each is in the opset, and its normal form stores what it stores.

A file under ``layer/`` is one part of a dense Llama or Qwen3 layer at tiny sizes: a few lines of prose, then ``# body``
and one body. They are the kernels the claim that one computation has one normal form is tested on, so each holds only
what that claim is about: whole loops and reduce loops from zero to a sum of outer coordinates, loads, assignments,
sums and maxima, and stores, over one float type.
"""

from __future__ import annotations

from math import prod
from pathlib import Path

import pytest

from emmy.compiler.ir.expression import BinaryExpression, Expression, FunctionCallExpression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Assign, Body, Load, Loop, Write, parse_body
from tests.compiler.forms.kernels import Run, checked

LAYER = Path(__file__).parent / "layer"

_VALUES = {"add", "subtract", "negative", "multiply", "maximum", "divide", "exp", "rsqrt", "silu", "sin", "cos"}


def _seeds() -> list:
    nodes = []
    for path in sorted(LAYER.glob("*.loop")):
        prose, body = path.read_text().split("# body\n")
        assert prose and all(line.startswith("# ") for line in prose.splitlines()), f"{path.name} says what it is"
        nodes.append(pytest.param(body, id=path.stem))
    return nodes


def _is_index(e: Expression, divides: bool = True) -> bool:
    """Whether ``e`` is made of coordinates and integers by the operations of an index, a quotient and a remainder
    among them where it ``divides``."""
    if isinstance(e, (Var, Literal)):
        return isinstance(e, Var) or e.dtype == "int"
    if not isinstance(e, BinaryExpression) or not (_is_index(e.left, divides) and _is_index(e.right, divides)):
        return False
    match e.op:
        case "+" | "-":
            return True
        case "*":
            return isinstance(e.left, Literal) or isinstance(e.right, Literal)
        case "/" | "%":
            return divides and isinstance(e.right, Literal) and e.right.value > 0
    return False


def _is_value(e: Expression) -> bool:
    """Whether ``e`` is made of names and numbers by the operations of a value."""
    applied = (BinaryExpression, FunctionCallExpression)
    return all(part.operation.name in _VALUES if isinstance(part, applied) else isinstance(part, (Var, Literal)) for part in e.subterms())


def _hold_to_opset(body: Body, around: tuple[int, ...] = ()) -> int:
    """Holds every statement of ``body``, under loops of the extents ``around``, to the opset. Returns how many cells
    its stores write, each trip counted."""
    stored = 0
    for stmt in body:
        match stmt:
            case Loop():
                extent = stmt.axis.extent.as_static()
                assert extent > 1 and stmt.step is None, stmt
                if stmt.range is not None:
                    start, end = stmt.range
                    assert str(start) == "0" and _is_index(end, divides=False), stmt
                    assert not any(isinstance(inner, Write) for inner in stmt.body.iter()), "a range is of a reduction"
                stored += _hold_to_opset(stmt.body, (*around, extent))
            case Load():
                assert stmt.dtype.name == "f32" and len(stmt.names) == 1 and all(map(_is_index, stmt.index)), stmt
            case Assign():
                assert stmt.dtype is None and _is_value(stmt.value), stmt
            case Accum():
                assert stmt.op.name in ("add", "maximum") and stmt.axes and _is_value(stmt.value), stmt
            case Write():
                assert len(stmt.values) == 1 and all(map(_is_index, stmt.index)), stmt
                stored += prod(around)
            case _:
                raise AssertionError(f"{type(stmt).__name__} is no statement of the opset: {stmt}")
    return stored


@pytest.mark.parametrize("given", _seeds())
def test_a_seed_is_in_the_opset(given: str) -> None:
    """Only the statements and operations of the opset, no buffer both loaded and stored, every cell stored once, and
    each buffer, loaded or stored, met from its first cell on."""
    body = parse_body(given)
    stores = _hold_to_opset(body)
    ran = Run(body)
    assert stores == len(ran.stored), "a cell is stored twice"
    assert not {buffer for buffer, _ in ran.read} & {buffer for buffer, _ in ran.stored}
    assert all(first == 0 for first, _ in ran.read.values())
    for output in {buffer for buffer, _ in ran.stored}:
        cells = [cell for buffer, cell in ran.stored if buffer == output]
        assert prod(max(places) + 1 for places in zip(*cells, strict=True)) == len(cells), f"{output} has a cell nothing stores"


@pytest.mark.parametrize("given", _seeds())
def test_a_seed_and_its_normal_form_give_one_answer(given: str) -> None:
    checked(given)
