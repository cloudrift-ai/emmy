"""The unroll (``unroll.py``) says two kernels compute one thing by the laws it states, and by no other.

A law has two spellings with one table. What is no law has two tables. A kernel outside the opset is refused by name.
Whether the normal form agrees with the laws is no question of this file: it holds the unroll alone."""

from __future__ import annotations

import math

import numpy as np
import pytest

from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.stmt import parse_body
from tests.compiler.forms.kernels import Run, cell
from tests.compiler.forms.unroll import Applied, Cell, OutsideOpset, Term, form, table
from tests.compiler.helpers import same_computation


def _spelled(text: str) -> dict[str, str]:
    """The table of the kernel ``text``, as text."""
    return {f"{buffer}{list(place)}": str(term) for (buffer, place), term in table(parse_body(text)).items()}


def _value(spelled: str) -> str:
    """A kernel that stores the value ``spelled`` of the cells ``x``, ``y`` and ``z``."""
    return f"for i in 0..2:\n  x = load X[i]\n  y = load Y[i]\n  z = load Z[i]\n  v = {spelled}\n  out[i] = v"


def _reduced(op: str, trips: str, term: str = "x") -> str:
    """A kernel that folds ``term`` of the cell ``x`` of a row, and stores the row's total."""
    return f"for i in 0..3:\n  for k in {trips}:\n    x = load X[i, k]\n    v = {term}\n    s <- {op}(s, v) over k\n  out[i] = s"


def _loaded(index: str) -> str:
    return f"for i in 0..8:\n  x = load X[{index}]\n  out[i] = x"


# --- the tables the plan of the proof shows --------------------------------------------------------------------------

MATRIX_PRODUCT = """
for i in 0..2:
  for k in 0..3:
    a = load A[i, k]
    b = load B[k]
    p = a * b
    s <- add(s, p) over k
  out[i] = s
"""

SPLIT_HEADS = """
for h in 0..2:
  for p in 0..4:
    x = load X[4 * h + p]
    out[h, p] = x
"""

MASKED_ROWS = """
for i in 0..3:
  for j in 0..i + 1 of 3:
    x = load s[i, j]
    m <- maximum(m, x) over j
  out[i] = m
"""


def test_a_matrix_product() -> None:
    assert _spelled(MATRIX_PRODUCT) == {
        "out[0]": "A[0,0]*B[0] + A[0,1]*B[1] + A[0,2]*B[2]",
        "out[1]": "A[1,0]*B[0] + A[1,1]*B[1] + A[1,2]*B[2]",
    }


def test_a_split_of_heads() -> None:
    assert _spelled(SPLIT_HEADS) == {f"out[{h}, {p}]": f"X[{4 * h + p}]" for h in range(2) for p in range(4)}


def test_masked_rows() -> None:
    assert _spelled(MASKED_ROWS) == {
        "out[0]": "maximum(-1e+30, s[0,0])",
        "out[1]": "maximum(-1e+30, s[1,0], s[1,1])",
        "out[2]": "maximum(-1e+30, s[2,0], s[2,1], s[2,2])",
    }


#: Attention scores over two heads, masked, through a softmax.
MASKED_SOFTMAX = """
for h in 0..2:
  for i in 0..3:
    for j in 0..i + 1 of 3:
      f32 x = load S[h, i, j]
      m <- maximum(m, x) over j
    for k in 0..i + 1 of 3:
      f32 y = load S[h, i, k]
      e = exp(y - m)
      t <- add(t, e) over k
    for q in 0..i + 1 of 3:
      f32 z = load S[h, i, q]
      f32 v = load V[h, q]
      w = exp(z - m) / t * v
      s <- add(s, w) over q
    out[h, i] = s
"""


# --- the laws --------------------------------------------------------------------------------------------------------

LAWS = {
    "a sum has no order": (_value("x + y - z"), _value("-z + (y + x)")),
    "a sum merges like atoms": (_value("x + y + x"), _value("2 * x + y")),
    "a sum merges like operations": (_value("exp(x) + y + exp(x)"), _value("y + exp(x) * 2")),
    "what cancels is gone": (_value("x + y - x"), _value("y")),
    "coefficients are exact": (_value("0.1 * x + 0.2 * x - 0.1 * x"), _value("0.2 * x")),
    "a scale goes into a sum": (_value("2 * (x + y - 3)"), _value("2 * x + 2 * y - 6")),
    "a scale leaves a reduction": (
        _reduced("add", "0..4", "0.125 * x"),
        "for i in 0..3:\n  for k in 0..4:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  m = 0.125 * s\n  out[i] = m",
    ),
    "a product has no order and no nesting": (_value("(x * y) * z"), _value("z * (x * y)")),
    "the neutral value of a product": (_value("1 * x * y"), _value("y * x")),
    "a literal in a product scales it": (_value("(2 * x) * (y * 3)"), _value("6 * (x * y)")),
    "a scale leaves a sum in a product": (_value("(2 * x + 2 * y) * z"), _value("2 * ((x + y) * z)")),
    "a sign leaves a sum in a product": (_value("(x - y) * z"), _value("-((y - x) * z)")),
    "a maximum has no order and no nesting": (_value("maximum(maximum(x, y), z)"), _value("maximum(z, maximum(y, x))")),
    "the neutral value of a maximum": (_value("maximum(-inf, x)"), _value("x")),
    "the literals of a maximum are one": (_value("maximum(1.0, maximum(x, 2.0))"), _value("maximum(x, 2.0)")),
    "a sum over its trips": (
        _reduced("add", "0..3"),
        "for i in 0..3:\n  a = load X[i, 0]\n  b = load X[i, 1]\n  c = load X[i, 2]\n  v = c + a + b\n  out[i] = v",
    ),
    # A loop starts a maximum from -1e30, which is one of its operands.
    "a maximum over its trips and what it starts from": (
        _reduced("maximum", "0..3"),
        "for i in 0..3:\n  a = load X[i, 0]\n  b = load X[i, 1]\n  c = load X[i, 2]\n"
        "  v = maximum(c, maximum(maximum(a, -1e30), b))\n  out[i] = v",
    ),
    "a sum over two loops": (
        "for j in 0..2:\n  for k in 0..3 seed=false:\n    x = load X[3 * j + k]\n    s <- add(s, x) over j, k\nout[0] = s",
        "for k in 0..6:\n  x = load X[k]\n  s <- add(s, x) over k\nout[0] = s",
    ),
    "a sum of one trip": (_reduced("add", "0..1"), "for i in 0..3:\n  x = load X[i, 0]\n  out[i] = x"),
    "a maximum of one trip": (
        _reduced("maximum", "0..1"),
        "for i in 0..3:\n  x = load X[i, 0]\n  v = maximum(-1e30, x)\n  out[i] = v",
    ),
    "a sum of no trip": (_reduced("add", "0..0 of 4"), _reduced("add", "0..4", "x - x")),
    "a maximum of no trip": (_reduced("maximum", "0..0 of 4"), _reduced("maximum", "0..4", "-1e30")),
    "a literal bound by a let": ("let f32 v = 0.5\nfor i in 0..2:\n  out[i] = v", "for i in 0..2:\n  v = 0.5\n  out[i] = v"),
    "a range to a remainder": (
        "for a in 0..6:\n  for j in 0..a % 3 + 1 of 3:\n    x = load X[a / 3, a % 3, j]\n    s <- add(s, x) over j\n"
        "  out[a / 3, a % 3] = s",
        "for h in 0..2:\n  for i in 0..3:\n    for j in 0..i + 1 of 3:\n      x = load X[h, i, j]\n      s <- add(s, x) over j\n"
        "    out[h, i] = s",
    ),
    "an operation on literals": (_value("exp(0.0) * x + rsqrt(4.0) + cos(0) + sin(0) + silu(0)"), _value("x + 1.5")),
    "a quotient of literals": (_value("x * (1.0 / 4.0)"), _value("0.25 * x")),
    "a quotient of literals is exact": (_value("3 * (x * (1.0 / 3.0))"), _value("x")),
    "a quotient in an index": (_loaded("i / 4"), _loaded("(2 * i + 1) / 8")),
    "a quotient floors": (_loaded("(i - 4) / 4 + 1"), _loaded("i / 4")),
    "a coordinate taken away in an index": (_loaded("7 - i"), _loaded("-i + 7")),
    "a coordinate taken away twice": (_loaded("14 - 2 * i"), _loaded("-2 * i + 14")),
    "a remainder in an index": (_loaded("i % 4"), _loaded("i - 4 * (i / 4)")),
    "the order of the nests, and names": (
        "for i in 0..2:\n  x = load X[i]\n  O[i] = x\nfor i in 0..2:\n  y = load Y[i]\n  P[i] = y",
        "for a in 0..2:\n  b = load Y[a]\n  c = load X[a]\n  P[a] = b\n  O[a] = c",
    ),
    # A value a kernel computes is finite: the next two hold under that, and the two after them are exact.
    "zero over a value": (_value("(x - x) / y"), _value("0.0")),
    "an infinity in a sum": (_value("x + -inf"), _value("-inf")),
    "a quotient by a number whose reciprocal is exact": (_value("x / 4.0"), _value("0.25 * x")),
    "a quotient by one": (_value("x / 1.0"), _value("x")),
    "a maximum of a value and itself": (_value("maximum(x, x)"), _value("x")),
}


@pytest.mark.parametrize("law", LAWS)
def test_a_law_gives_one_table(law: str) -> None:
    one, other = (table(parse_body(text)) for text in LAWS[law])
    assert one == other
    assert {cell: hash(term) for cell, term in one.items()} == {cell: hash(term) for cell, term in other.items()}


# --- what is no law --------------------------------------------------------------------------------------------------

NO_LAWS = {
    "a maximum over a loop and of its trips alone": (
        _reduced("maximum", "0..3"),
        "for i in 0..3:\n  a = load X[i, 0]\n  b = load X[i, 1]\n  c = load X[i, 2]\n  v = maximum(c, maximum(a, b))\n  out[i] = v",
    ),
    "a maximum of one trip and the trip": (_reduced("maximum", "0..1"), "for i in 0..3:\n  x = load X[i, 0]\n  out[i] = x"),
    "a product over a sum": (_value("(x + y) * z"), _value("x * z + y * z")),
    "a product over a reduction": (
        _reduced("add", "0..3", "x * x"),
        "for i in 0..3:\n  for k in 0..3:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  v = s * s\n  out[i] = v",
    ),
    "a quotient by a number whose reciprocal is rounded": (_value("x / 3.0"), _value("0.3333333432674408 * x")),
    "a quotient by a value": (_value("x / y"), _value("x * (1.0 / y)")),
    "a scale of a quotient": (_value("(2 * x) / y"), _value("2 * (x / y)")),
    "a value over itself": (_value("x / x"), _value("1.0")),
    "the operands of a quotient": (_value("x / y"), _value("y / x")),
    "the exponential of a sum": (_value("exp(x + y)"), _value("exp(x) * exp(y)")),
    "the sign of a sine": (_value("sin(-x)"), _value("-sin(x)")),
    "the sign of a cosine": (_value("cos(-x)"), _value("cos(x)")),
    "a square under a root": (_value("rsqrt(x) * rsqrt(x)"), _value("1.0 / x")),
    "the definition of an operation": (_value("silu(x)"), _value("x / (1.0 + exp(-x))")),
    "a scale of a maximum": (_value("maximum(2 * x, 2 * y)"), _value("2 * maximum(x, y)")),
    "a sum over a maximum": (_value("maximum(x + z, y + z)"), _value("maximum(x, y) + z")),
    "two operations": (_value("sin(x)"), _value("cos(x)")),
    "two buffers": (_value("x"), _value("y")),
    "two cells": (_loaded("i"), _loaded("i + 1")),
    "two outputs": (_value("x"), _value("x").replace("out", "other")),
    "a range and the whole axis": (_reduced("add", "0..i + 1 of 3"), _reduced("add", "0..3")),
}


@pytest.mark.parametrize("claim", NO_LAWS)
def test_what_is_no_law_gives_two_tables(claim: str) -> None:
    one, other = (table(parse_body(text)) for text in NO_LAWS[claim])
    assert one != other


def _computed(term: Term) -> float:
    """The number ``term`` is over the made-up cells of the numeric interpreter."""

    def of(atom: Cell | Applied) -> float:
        if isinstance(atom, Cell):
            return cell(atom.buffer, atom.place) / 2000.0 - 1.0
        numbers = [_computed(operand) for operand in atom.operands]
        if atom.operation in ("multiply", "maximum"):
            return math.prod(numbers) if atom.operation == "multiply" else max(numbers)
        return float(ElementwiseImpl(atom.operation)(*map(np.float32, numbers)))

    return sum(float(coefficient) * of(atom) for atom, coefficient in term.atoms.items()) + float(term.constant)


@pytest.mark.parametrize("name", [*LAWS, *NO_LAWS])
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_a_table_holds_the_numbers_the_kernel_computes(name: str) -> None:
    """Over numbers the kernel stores what its table says, the number a maximum starts from too."""
    for text in {**LAWS, **NO_LAWS}[name]:
        given = parse_body(text)
        stored = Run(given).stored
        said = {place: _computed(term) for place, term in table(given).items()}
        assert said == pytest.approx(stored, rel=1e-4, abs=1e-4, nan_ok=True)


def test_a_buffer_named_as_an_operation_is_no_operation() -> None:
    assert table(parse_body("x = load exp[]\nout[0] = x")) != table(parse_body("x = load X[]\nv = exp(x)\nout[0] = v"))


# --- outside the opset -----------------------------------------------------------------------------------------------

#: A body, and what the message says: the statement or the operation at fault.
OUTSIDE = {
    "a choice": ("for i in 0..2:\n  x = load X[i]\n  v = select:\n    x when i < 1\n    x when true\n  out[i] = v", "Select"),
    "a test": ("for i in 0..2:\n  x = load X[i]\n  if i < 1:\n    out[i] = x", "Cond"),
    "a let of no literal": ("for i in 0..2:\n  let f32 v = 4 * i\n  out[i] = v", "let f32 v"),
    "a let of another type": ("let f16 v = 1.0\nout[0] = v", "f32"),
    "a seed": ("init f32 s = 0.0\nout[0] = s", "Init"),
    "a subroutine": ("sub f(i in 0..2) -> x:\n  x = load X[i]\nfor i in 0..2:\n  v = call f[X](i)\n  out[i] = v", "Call"),
    "a kernel statement": ("Sync", "Sync"),
    "a step": ("for i in 0..8 step 2:\n  x = load X[i]\n  out[i] = x", "step"),
    "a symbolic size": ("for i in 0..n~4:\n  x = load X[i]\n  out[i] = x", "for i"),
    "another type": ("for i in 0..2:\n  f16 x = load X[i]\n  out[i] = x", "f32"),
    "an operation with a definition": (_value("square(x)"), "square"),
    "an operation of no row": (_value("tanh(x)"), "tanh"),
    "a floored quotient of values": (_value("x // y"), "floor_divide"),
    "a ternary": (_value("0 < 1 ? x : y"), "0 < 1 ? x : y"),
    "a coordinate as a value": (_value("i * x"), "i is no value"),
    "a value as an index": ("for i in 0..2:\n  x = load X[i]\n  y = load Y[x]\n  out[i] = y", "load Y"),
    "a product of coordinates": (_loaded("i * i"), "i * i"),
    "a quotient by a coordinate": (_loaded("4 / i"), "4 / i"),
    "a quotient by no positive number": (_loaded("i / 0"), "i / 0"),
    "a choice in an index": (_loaded("i < 1 ? 0 : i"), "load X"),
    "a reduction by a product": (_reduced("multiply", "0..3"), "s <- multiply"),
    "a reduction by two operations": (_reduced("add", "0..3").replace("  out", "    s <- maximum(s, v) over k\n  out"), "s <- maximum"),
    "a reduction with no loop": ("x = load X[0]\ns <- add(s, x)\nout[0] = s", "s <- add"),
    "a reduction over another loop": (_reduced("add", "0..3").replace("over k", "over i, k"), "s <- add"),
    "a reduction read while it runs": (_reduced("add", "0..3").replace("  out[i] =", "    out[i, k] ="), "out[i, k] = s"),
    "a reduction no loop starts": (_reduced("add", "0..3 seed=false").replace("\n  out[i] = s", ""), "s <- add"),
    "a range from a coordinate": (_reduced("add", "i..3 of 3"), "for k"),
    "a range to a value": (_reduced("add", "0..n + 1 of 3").replace("  for", "  n = load N[i]\n  for"), "n is no index"),
    "a range past its axis": (_reduced("add", "0..i + 2 of 3"), "for k"),
    "a range over a store": ("for i in 0..3:\n  for k in 0..i + 1 of 3:\n    x = load X[k]\n    out[i, k] = x", "for k"),
    "a buffer loaded and stored": ("for i in 0..2:\n  x = load X[i]\n  X[i + 2] = x", "X[i + 2] = x"),
    "a cell stored twice": ("for i in 0..2:\n  x = load X[i]\n  out[0] = x", "out[0]"),
    "a load before its buffer": (_loaded("i - 1"), "load X"),
    "a store that adds": ("x = load X[0]\nout[0] += x", "out[0] += x"),
    "a name computed nowhere": ("out[0] = v", "out[0] = v"),
    "a name bound twice": ("x = load X[0]\nx = load X[1]\nout[0] = x", "x = load X[1]"),
    "a value scaled by an infinity": (_value("-inf * x"), "infinity"),
    "a root of a negative number": (_value("rsqrt(-1.0)"), "no number"),
    "a quotient by zero": (_value("1.0 / 0.0"), "no number"),
}


@pytest.mark.parametrize("why", OUTSIDE)
def test_a_kernel_outside_the_opset_is_refused_by_name(why: str) -> None:
    text, named = OUTSIDE[why]
    with pytest.raises(OutsideOpset) as refused:
        table(parse_body(text))
    assert named in str(refused.value)


# --- the normal form written out -------------------------------------------------------------------------------------


REVERSED = _loaded("7 - i")
CONSTANT = "for i in 0..2:\n  f32 x = load X[i]\n  v = x - x\n  out[i] = v"


@pytest.mark.parametrize("text", [MATRIX_PRODUCT, SPLIT_HEADS, MASKED_ROWS, MASKED_SOFTMAX, REVERSED, CONSTANT])
def test_the_form_of_a_kernel_has_its_table_and_is_final(text: str) -> None:
    given = parse_body(text)
    formed = parse_body(form(given))
    assert table(formed) == table(given)
    assert form(formed) == str(formed)


def test_a_form_is_written_out_and_holds_no_subroutine() -> None:
    """The row of a key head is read by two query heads, given as a call of a subroutine: written out it is computed in
    place. A copy walked by two loops and by one is one computation."""
    row = "  for k in 0..3:\n    x = load X[{head}, k]\n    y = exp(x)\n    s <- add(s, y) over k\n"
    called = f"sub row(g in 0..2) -> s:\n{row.format(head='g')}for h in 0..4:\n  r = call row[X](h / 2)\n  out[h] = r"
    whole = form(parse_body(called))
    assert "call" not in whole
    assert same_computation(parse_body(whole), parse_body(f"for h in 0..4:\n{row.format(head='h / 2')}  out[h] = s"))
    nested = "for a in 0..2:\n  for b in 0..4:\n    x = load X[4 * a + b]\n    out[4 * a + b] = x"
    assert table(parse_body(nested)) == table(parse_body(_loaded("i")))
    assert same_computation(parse_body(form(parse_body(nested))), parse_body(_loaded("i")))
