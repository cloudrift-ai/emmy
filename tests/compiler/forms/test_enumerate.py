"""The enumeration (``enumerate.py``) lists every small kernel once, and small kernels of one computation meet in it.

Two kernels are one computation where their tables (``unroll.py``) are equal. Whether they have one normal form is no
question of this file."""

from __future__ import annotations

from collections import Counter

import pytest

from emmy.compiler.ir.stmt import parse_body
from tests.compiler.forms.enumerate import kernels
from tests.compiler.forms.unroll import table

#: By size: the kernels up to it, the tables they have, and the tables two or more of them share.
COUNTS = {1: (0, 0, 0), 2: (1, 1, 0), 3: (13, 8, 4), 4: (154, 63, 30), 5: (2270, 670, 354)}


@pytest.mark.parametrize("size", COUNTS)
def test_the_kernels_of_a_size(size: int) -> None:
    """``table`` reads every kernel, so each is in the opset. A change of a count is a change of what the list holds."""
    listed = list(kernels(size))
    assert len({str(body) for body in listed}) == len(listed)
    shared = Counter(frozenset(table(body).items()) for body in listed)
    assert (len(listed), len(shared), sum(count > 1 for count in shared.values())) == COUNTS[size]


#: Two kernels of one table, spelled in really different ways.
MET = {
    "a loop and its trips": (
        "for i in 0..2:\n  f32 v0 = load X[i]\n  out[i] = v0",
        "f32 v0 = load X[0]\nf32 v1 = load X[1]\nout[0] = v0\nout[1] = v1",
    ),
    "a reduction and its trips": (
        "for i in 0..2:\n  f32 v0 = load X[i]\n  v1 <- maximum(v1, v0) over i\nout[0] = v1",
        "f32 v0 = load X[0]\nf32 v1 = load X[1]\nv2 = maximum(v0, v1)\nout[0] = v2",
    ),
    "a walk forwards and backwards": (
        "for i in 0..3:\n  f32 v0 = load X[i]\n  v1 <- add(v1, v0) over i\nout[0] = v1",
        "for i in 0..3:\n  f32 v0 = load X[2 - i]\n  v1 <- add(v1, v0) over i\nout[0] = v1",
    ),
    "a scale inside a reduction and behind it": (
        "for i in 0..3:\n  f32 v0 = load X[i]\n  v1 = 2.0 * v0\n  v2 <- add(v2, v1) over i\nout[0] = v2",
        "for i in 0..3:\n  f32 v0 = load X[i]\n  v1 <- add(v1, v0) over i\nv2 = 2.0 * v1\nout[0] = v2",
    ),
    "a value inside a loop and ahead of it": (
        "f32 v0 = load X[0]\nv1 = exp(v0)\nfor i in 0..2:\n  out[i] = v1",
        "f32 v0 = load X[0]\nfor i in 0..2:\n  v1 = exp(v0)\n  out[i] = v1",
    ),
    "a loop and a loop with its last trip apart": (
        "f32 v0 = load X[0]\nfor i in 0..3:\n  out[i] = v0",
        "f32 v0 = load X[0]\nfor i in 0..2:\n  out[i] = v0\nout[2] = v0",
    ),
    "a nest and its loops exchanged": (
        "f32 v0 = load X[0]\nfor i in 0..2:\n  for j in 0..3:\n    out[3 * i + j] = v0",
        "f32 v0 = load X[0]\nfor i in 0..3:\n  for j in 0..2:\n    out[i + 3 * j] = v0",
    ),
}


@pytest.fixture(scope="module")
def listed() -> set[str]:
    return {str(body) for body in kernels(5)}


@pytest.mark.parametrize("way", MET)
def test_two_spellings_meet(way: str, listed: set[str]) -> None:
    one, other = map(parse_body, MET[way])
    assert {str(one), str(other)} <= listed
    assert table(one) == table(other)


def test_an_order_of_one_block_is_listed_once(listed: set[str]) -> None:
    orders = "out[0] = v0\nout[1] = v0", "out[1] = v0\nout[0] = v0"
    assert sum(f"f32 v0 = load X[0]\n{order}" in listed for order in orders) == 1
