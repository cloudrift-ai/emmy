"""A value of a step: a subroutine that reads a recurrence a step back, called from the recurrence's step and, naming
the recurrence, from outside it. The chunked gated delta rule written by hand holds one (``vnew``), and runs on the
host runner as eager PyTorch computes it."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions, expand_calls
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Call, Recur, normalize_body, parse_body
from tests.compiler.ir.loop.gated_delta_rule import by_hand

_WALK = """\
sub start(i in 0..4) -> z:
  let f32 z = 0.0
sub gain(t in 0..3, i in 0..4) -> u:
  x = load a[t, i]
  back = recur(t - 1, i)
  u = x * back
sub walk(t in 0..3, i in 0..4) -> s seed start[]:
  u = call gain[a](t, i)
  b = load b[t, i]
  s = u + b
for t in 0..3:
  for i in 0..4:
    s = call walk[a, b](t, i)
    u = call gain[a](t, i) recur walk[a, b]
    o = s + u
    out[t, i] = o
"""


def test_a_value_of_a_step_is_one_subroutine_its_step_and_its_reader_call() -> None:
    body = parse_body(_WALK)
    assert str(body) == _WALK.rstrip()
    by_name = {target.name: target for target in definitions(body)}
    gain, walk = by_name["gain"], by_name["walk"]
    assert gain.open and not walk.open and gain.seed is None
    (inside,) = walk.body.iter_of_type(Call)
    (outside,) = (stmt for stmt in body.iter_of_type(Call) if stmt.target is gain)
    assert inside.target is gain and inside.recur is None, "the step's call reads the recurrence it stands in"
    assert outside.recur is walk, "a call outside the step names the recurrence"
    # The normal form names both by content and reads back as itself.
    normal = normalize_body(body)
    assert normalize_body(parse_body(str(normal))) == normal
    assert [stmt.recur is not None for stmt in normal.iter_of_type(Call)].count(True) == 1


def test_a_value_of_a_step_is_refused_where_nothing_says_which_recurrence_it_reads() -> None:
    with pytest.raises(ValueError, match="a recurrence of 2 parameters is read at 3"):
        parse_body(_WALK.replace("back = recur(t - 1, i)", "back = recur(t - 1, i, 0)"))
    with pytest.raises(ValueError, match="names the recurrence its target reads"):
        parse_body(_WALK.replace("recur walk[a, b]", "recur start[]"))
    with pytest.raises(ValueError, match="for a target that reads none"):
        parse_body(_WALK.replace("call gain[a](t, i) recur walk[a, b]", "call start[](i) recur walk[a, b]"))
    with pytest.raises(ValueError, match=r"reads 2 buffers, \[a, b\]"):
        parse_body(_WALK.replace("recur walk[a, b]", "recur walk[a]"))


def test_a_value_of_a_step_expands_to_a_read_of_the_recurrence_its_call_names() -> None:
    """Written out, the value reads the recurrence as its caller does: itself a step back inside the step, and by a
    call a step back outside it."""
    expanded = expand_calls(parse_body(_WALK))
    (walk,) = definitions(expanded)
    assert walk.seed is not None and len(tuple(walk.body.iter_of_type(Recur))) == 1 and not tuple(walk.body.iter_of_type(Call))
    assert sorted(str(stmt.args[0]) for stmt in expanded.iter_of_type(Call)) == ["t", "t - 1"]

    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal((3, 4)).astype(np.float32) for _ in range(2))
    state, want = np.zeros(4, dtype=np.float32), np.zeros((3, 4), dtype=np.float32)
    for step in range(3):
        gain = a[step] * state
        state = gain + b[step]
        want[step] = state + gain
    kernel = LoopOp(body=expanded)
    got = execute_loop_op_cpp(kernel, {"a": a, "b": b}, {"out": (3, 4)})
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


_FED = """\
sub start(c in 0..2) -> z:
  let f32 z = 0.0
sub total(i in 0..4, c in 0..2) -> s seed start[]:
  x = load g[c, i]
  back = recur(i - 1, c)
  s = x + back
sub first(c in 0..2, j in 0..4) -> v:
  v = call total[g](j, c)
sub scaled(s in 0..3, c in 0..2, j in 0..4) -> v seed first[g]:
  old = recur(s - 1, c, j)
  y = load w[s, c, j]
  v = old * y
for c in 0..2:
  for j in 0..4:
    a = call scaled[w, g](2, c, j)
    b = call total[g](j, c)
    o = a + b
    out[c, j] = o
"""


def test_a_recurrence_another_reads_is_filled_once_ahead_of_every_reader() -> None:
    """``total`` seeds ``scaled`` and the body calls it at its own coordinates too. It runs once, ahead of both: a
    second run where the body calls it would store its state after ``scaled`` read it."""
    rng = np.random.default_rng(0)
    g, w = rng.standard_normal((2, 4)).astype(np.float32), rng.standard_normal((3, 2, 4)).astype(np.float32)
    total = np.cumsum(g, axis=1)
    got = execute_loop_op_cpp(LoopOp(body=parse_body(_FED)), {"w": w, "g": g}, {"out": (2, 4)})
    np.testing.assert_allclose(got, total * w.prod(axis=0) + total, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("chunk", "tokens"), [(8, 32), (4, 32), (16, 64)])
def test_the_chunk_rule_written_by_hand_matches_eager(chunk: int, tokens: int) -> None:
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    body = parse_body(by_hand(chunk, tokens // chunk))
    targets = {target.name: target for target in definitions(body)}
    assert sorted(name for name, target in targets.items() if target.seed is not None) == ["A", "G", "S"]
    assert [name for name, target in targets.items() if target.open] == ["vnew"]
    # Thirteen subroutines, the three seeds among them, and one store: the text does not grow with the chunks.
    assert len(targets) == 10 and len(str(body).splitlines()) == 151

    rng = np.random.default_rng(0)
    arrays = {
        name: rng.random((1, tokens, 2, 8) if name in "qkv" else (1, tokens, 2)).astype(np.float32) for name in ("q", "k", "v", "g", "beta")
    }
    arrays["g"] = -arrays["g"]
    reference, _ = torch_chunk_gated_delta_rule(
        *(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "beta")), chunk_size=chunk, use_qk_l2norm_in_kernel=True
    )
    kernel = LoopOp(body=body)
    got = execute_loop_op_cpp(kernel, {name: arrays[name] for name in kernel.inputs}, {"out": tuple(reference.shape)})
    np.testing.assert_allclose(got, reference.numpy(), rtol=1e-4, atol=1e-5)
