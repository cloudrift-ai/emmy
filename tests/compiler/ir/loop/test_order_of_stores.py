"""The merge of sibling nests keeps what the body says goes first: each kernel here computes a wrong answer where its
nests share the loops of their count alone."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body

pytest.importorskip("cppyy")

X = np.random.default_rng(0).uniform(0.1, 1.0, size=(8, 4)).astype(np.float32)


def _run(text: str, shapes: dict[str, tuple[int, ...]], inputs: dict[str, np.ndarray], initial: dict | None = None) -> dict:
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp

    loop = LoopOp(body=parse_body(text))
    stored = execute_loop_op_cpp(loop, inputs, shapes, initial)
    return dict(zip(loop.outputs, stored, strict=True))


def test_a_cache_read_and_then_stored_in_place_is_read_first() -> None:
    cache, fresh = X[:, 0], X[:, 1]
    text = """
for j in 0..8:
    old = load cache[j]
    out[j] = old
for k in 0..8:
    v = load fresh[k]
    cache[7 - k] = v
"""
    got = _run(text, {"cache": (8,), "out": (8,)}, {"fresh": fresh}, {"cache": cache})
    np.testing.assert_array_equal(got["out"], cache)
    np.testing.assert_array_equal(got["cache"], fresh[::-1])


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
