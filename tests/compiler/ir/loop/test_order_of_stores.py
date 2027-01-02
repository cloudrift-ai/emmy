"""The merge of sibling nests stores every cell ahead of what reads it: each kernel here computes a wrong answer where
its nests share the loops of their count alone."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body, written_out

pytest.importorskip("cppyy")

X = np.random.default_rng(0).uniform(0.1, 1.0, size=(8, 4)).astype(np.float32)


def _run(text: str, shapes: dict[str, tuple[int, ...]], inputs: dict[str, np.ndarray], initial: dict | None = None) -> dict:
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp

    loop = LoopOp(body=parse_body(text))
    stored = execute_loop_op_cpp(loop, inputs, shapes, initial)
    return dict(zip(loop.outputs, stored if len(loop.outputs) > 1 else (stored,), strict=True))


def test_a_buffer_read_ahead_of_its_store_is_refused_by_name() -> None:
    """A kernel runs in the order it is written, so a load reads its cell only behind the store of it: the body is put
    in order where it is made, and the normal form moves no statement."""
    read, store = "for j in 0..8:\n    v = load b[j]\n    out[j] = v\n", "for k in 0..8:\n    w = load x[k]\n    b[7 - k] = w\n"
    got = _run(store + read, {"b": (8,), "out": (8,)}, {"x": X[:, 0]})
    np.testing.assert_array_equal(got["out"], X[::-1, 0])
    with pytest.raises(ValueError, match="a load is not behind the store of its cell"):
        written_out(parse_body(read + store))
    # A reader of a total given ahead of the nest that stores the total, and a load nothing reads.
    total = "for i in 0..8:\n    acc <- add(acc, 1.0) over i\nT[0] = acc\n"
    for ahead in ("t = load T[0]\nR[0] = t\n", "old = load T[0]\n"):
        with pytest.raises(ValueError, match="a load is not behind the store of its cell"):
            written_out(parse_body(ahead + total))


def test_two_stores_that_may_fill_one_cell_run_in_the_order_they_were_given() -> None:
    """Nothing says the two nests store other cells of ``b``, so the one given last stores every cell last."""
    ahead, behind = "for j in 0..8:\n    v = load x[j]\n    b[j] = v\n", "for k in 0..8:\n    w = load y[k]\n    b[7 - k] = w\n"
    inputs = {"x": X[:, 0], "y": X[:, 1]}
    np.testing.assert_array_equal(_run(ahead + behind, {"b": (8,)}, inputs)["b"], X[::-1, 1])
    np.testing.assert_array_equal(_run(behind + ahead, {"b": (8,)}, inputs)["b"], X[:, 0])


def test_a_state_whose_step_mixes_its_cells_runs_its_steps_outside_them() -> None:
    """One output reads the state a step back and another reads it at the step, each over the state's cells. The step
    reads every cell of the step before, so no loop over the cells may stand around the steps."""
    text = """
sub zero(p0 in 0..4) -> z:
  let z = 0.0
sub walk(p0 in 0..3, p1 in 0..4) -> new seed zero[]:
  for k in 0..4:
    f32 w = load W[p1, k]
    old = recur(p0 - 1, k)
    q = old * w
    c <- add(c, q) over k
  f32 u = load U[p0, p1]
  own = recur(p0 - 1, p1)
  d = u + c
  e = d - own
  new = 0.4 * e
for i in 0..4:
  for t in 0..3:
    before = call walk[W, U](t - 1, i)
    o0[t, i] = before
    here = call walk[W, U](t, i)
    f32 g = load G[t, i]
    scaled = here * g
    o1[t, i] = scaled
"""
    u, g, w = X[:3], X[3:6], X[4:8]
    state = np.zeros((4, 4))
    for t in range(3):
        state[t + 1] = 0.4 * (u[t] + w @ state[t] - state[t])
    got = _run(text, {"o0": (3, 4), "o1": (3, 4)}, {"U": u, "G": g, "W": w})
    np.testing.assert_allclose(got["o0"], state[:3], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(got["o1"], state[1:] * g, rtol=1e-5)


def test_a_cell_one_state_mixes_is_the_step_of_another() -> None:
    text = """
for c in 0..4:
    a = load x[0, c]
    s[0, c] = a
one = 1.0
r[0] = one
for t in 0..7:
    for i in 0..4:
        old = load s[t, 3 - i]
        new = load x[t + 1, i]
        sum = old + new
        s[t + 1, i] = sum
for u in 0..4:
    before = load r[u]
    last = load s[7, u]
    next = before * last
    r[u + 1] = next
"""
    s = X.copy()
    for t in range(7):
        s[t + 1] = s[t][::-1] + X[t + 1]
    got = _run(text, {"s": (8, 4), "r": (5,)}, {"x": X})
    np.testing.assert_allclose(got["s"], s, rtol=1e-5)
    np.testing.assert_allclose(got["r"], np.cumprod([1.0, *s[7]]), rtol=1e-5)


def test_two_states_that_read_each_other_run_step_by_step() -> None:
    text = """
for c in 0..4:
    a = load x[0, c]
    s[0, c] = a
    r[0, c] = a
for t in 0..7:
    for i in 0..4:
        old = load s[t, i]
        other = load r[t, i]
        sum = old + other
        s[t + 1, i] = sum
    for j in 0..4:
        for k in 0..4:
            one = load s[t + 1, k]
            w = load x[j, k]
            q = one * w
            acc <- add(acc, q) over k
        mine = load r[t, j]
        both = maximum(acc, mine)
        half = 0.25 * both
        r[t + 1, j] = half
for d in 0..4:
    last = load r[7, d]
    out[d] = last
"""
    s, r = np.zeros((8, 4)), np.zeros((8, 4))
    s[0] = r[0] = X[0]
    for t in range(7):
        s[t + 1] = s[t] + r[t]
        r[t + 1] = 0.25 * np.maximum(X[:4] @ s[t + 1], r[t])
    got = _run(text, {"s": (8, 4), "r": (8, 4), "out": (4,)}, {"x": X})
    np.testing.assert_allclose(got["s"], s, rtol=1e-4)
    np.testing.assert_allclose(got["r"], r, rtol=1e-4)
    np.testing.assert_array_equal(got["out"], got["r"][7])


def test_a_state_of_two_steps_reads_its_one_earlier_step() -> None:
    text = """
for c in 0..4:
    a = load x[0, c]
    s[0, c] = a
for i in 0..4:
    old = load s[0, 3 - i]
    new = load x[1, i]
    sum = old + new
    s[1, i] = sum
for d in 0..4:
    v = load x[2, d]
    out[d] = v
"""
    got = _run(text, {"s": (2, 4), "out": (4,)}, {"x": X})
    np.testing.assert_allclose(got["s"], np.stack([X[0], X[0][::-1] + X[1]]), rtol=1e-6)
    np.testing.assert_array_equal(got["out"], X[2])


def test_a_buffer_stored_and_read_at_two_loaded_offsets_is_stored_first() -> None:
    text = """
i32 k = load at[0]
i32 m = load at[1]
for i in 0..8:
    a = load x[i]
    b[k + i] = a
for j in 0..8:
    v = load b[m + j]
    out[j] = v
"""
    got = _run(text, {"b": (16,), "out": (8,)}, {"x": X[:, 0], "at": np.array([0, 3], dtype=np.int32)})
    np.testing.assert_array_equal(got["out"][:5], X[3:, 0])
