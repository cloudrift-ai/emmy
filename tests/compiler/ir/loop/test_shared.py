"""The loops of a kernel written from what it computes (``loops_shared``). Each test is a rule of the writer, held to the
loops it writes and, where the kernel runs, to what the kernel stores."""

from __future__ import annotations

import re
from textwrap import dedent

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.loop.shared import loops_shared
from emmy.compiler.ir.stmt import Accum, Body, Load, Loop, Write, parse_body


def _shared(text: str) -> Body:
    given = parse_body(dedent(text).strip() + "\n")
    shared = loops_shared(given)
    assert shared is not given, "the writer reads this kernel"
    return shared


def _ranges(body: Body) -> list[str]:
    """The range of each loop with how deep it stands, in the order written."""
    return [f"{len(pad) // 2}:{rng}" for pad, rng in re.findall(r"(?m)^( *)for \w+ in (.*):$", str(body))]


def test_a_value_two_stores_read_is_computed_once() -> None:
    body = _shared("""
        for a in 0..4:
          for b in 0..8:
            x = load X[a, b]
            s <- add(s, x) over b
          O[a] = s
        for c in 0..4:
          for d in 0..8:
            y = load X[c, d]
            t <- add(t, y) over d
          u = exp(t)
          P[c] = u
    """)
    assert _ranges(body) == ["0:0..4", "1:0..8"]
    assert len(list(body.iter_of_type(Accum))) == len(list(body.iter_of_type(Load))) == 1


@pytest.mark.parametrize("outer, inner", [("m in 0..4", "n in 0..8"), ("n in 0..8", "m in 0..4")])
def test_the_loops_of_a_store_stand_as_its_place_names_them(outer: str, inner: str) -> None:
    assert _ranges(_shared(f"for {outer}:\n  for {inner}:\n    x = load X[m, n]\n    y = exp(x)\n    O[m, n] = y")) == ["0:0..4", "1:0..8"]


def test_a_loop_stands_where_the_last_coordinate_that_reads_it_does() -> None:
    """The flat coordinate moves along the last axis of the output, so the rows stand around it."""
    body = _shared("for n in 0..12:\n  for m in 0..5:\n    x = load X[m, n]\n    y = exp(x)\n    O[n / 4, m, n % 4] = y")
    assert _ranges(body) == ["0:0..5", "1:0..12"]


def test_index_arithmetic_stands_beside_its_reader() -> None:
    """Ahead of the inner loop the lift would take it for data and stage it."""
    body = _shared("""
        for m in 0..16:
          for k in 0..8:
            i32 x = load X[k, m / 8]
            let i32 at = 4 * (m % 8)
            y = x >> at
            s <- add(s, y) over k
          O[m] = s
    """)
    (rows,) = body
    assert [type(stmt) for stmt in rows.body] == [Loop, Write]


def test_the_blocks_of_one_store_are_the_trips_of_another() -> None:
    body = _shared("""
        for b in 0..4:
          for i in 0..8:
            x = load X[8 * b + i]
            top <- maximum(top, x) over i
          S[b] = top
        for a in 0..32:
          for j in 0..8:
            y = load X[8 * (a / 8) + j]
            t <- maximum(t, y) over j
          z = load X[a]
          w = z / t
          O[a] = w
    """)
    assert _ranges(body)[0] == "0:0..4" and len([rng for rng in _ranges(body) if rng[0] == "0"]) == 1
    assert len(list(body.iter_of_type(Accum))) == 1, "one largest value a block"


def test_a_total_that_reads_a_value_loaded_ahead_of_it_stays_in_a_loop_that_may_be_empty() -> None:
    """The position is loaded for each token and ahead of the sum, and there may be no token."""
    text = """
        for p in 0..n:
          i64 here = load position[0]
          for a in 0..n:
            x = load X[a]
            let i64 at = a
            bool seen = at <= here
            let f32 zero = 0.0
            y = where(seen, x, zero)
            s <- add(s, y) over a
          v = load X[p]
          w = v / s
          O[p] = w
    """
    assert _ranges(parse_body(dedent(text).strip() + "\n")) == ["0:0..n", "1:0..n"]
    assert _ranges(loops_shared(parse_body(dedent(text).strip() + "\n"))) == ["0:0..n", "1:0..n"]


def test_a_store_under_a_test_shares_a_loop_and_keeps_its_test() -> None:
    body = _shared("""
        for a in 0..8:
          i64 at = load at[a]
          x = load X[a]
          if (int)at < 4:
            O[(int)at] = x
        for b in 0..8:
          y = load X[b]
          z = exp(y)
          P[b] = z
    """)
    assert _ranges(body) == ["0:0..8"] and "if (int)" in str(body)


_STEPS = """
    for c in 0..4:
      for d in 0..4:
        x = load X[c, d]
        S[0, c, d] = x
    for t in 0..3:
      for c in 0..4:
        for d in 0..4:
          for k in 0..4:
            l = load S[t, c, k]
            w = load W[k, d]
            p = l * w
            s <- add(s, p) over k
          S[t + 1, c, d] = s
    for c in 0..4:
      for d in 0..4:
        y = load S[3, c, d]
        O[c, d] = y
"""


def test_the_states_of_a_recurrence_share_the_cells_no_step_mixes() -> None:
    """A step sums over the columns of the state, so the steps run outside the columns and inside the rows."""
    body = _shared(_STEPS)
    assert _ranges(body) == ["0:0..4", "1:0..4", "1:0..3", "2:0..4", "3:0..4", "1:0..4"]
    rng = np.random.default_rng(0)
    given = {"X": rng.standard_normal((4, 4), np.float32), "W": rng.standard_normal((4, 4), np.float32)}
    want = given["X"] @ np.linalg.matrix_power(given["W"], 3)
    got = execute_loop_op_cpp(LoopOp(body=body), given, {"S": (4, 4, 4), "O": (4, 4)})
    np.testing.assert_allclose(got[list(LoopOp(body=body).outputs).index("O")], want, rtol=1e-4)


def test_a_kernel_with_no_key_keeps_its_loops() -> None:
    """A store that adds to its cell has no key, so nothing says that what would be written is the same kernel."""
    given = parse_body("for a in 0..4:\n  x = load X[a]\n  O[0] += x\n")
    assert loops_shared(given) is given


def test_two_states_in_one_kernel_share_their_cells() -> None:
    """The key of the whole kernel follows the order of a state's seed and its step, so the stores are compared alone."""
    body = _shared("""
        for c in 0..4:
          x = load X[c]
          S[0, c] = x
        for d in 0..6:
          y = load Y[d]
          T[0, d] = y
        for t in 0..3:
          for c in 0..4:
            a = load S[t, c]
            b = exp(a)
            S[t + 1, c] = b
        for u in 0..5:
          for d in 0..6:
            e = load T[u, d]
            f = e * 2.0
            T[u + 1, d] = f
        for c in 0..4:
          for d in 0..6:
            g = load S[3, c]
            h = load T[5, d]
            i = g * h
            O[c, d] = i
    """)
    assert sorted(_ranges(body)) == ["0:0..4", "0:0..6", "1:0..3", "1:0..5", "1:0..6"]
