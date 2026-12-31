"""Every name a statement of a lifted body reads is bound ahead of it, since a card runs the body in its order."""

from __future__ import annotations

from dataclasses import replace
from textwrap import dedent

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.pure.fold import binding_extents
from emmy.compiler.ir.stmt import optimize_body, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.tensor import Tensor


def _three_stores() -> LoopOp:
    """Three stores in one loop, the second over a value the loop does not reach, so the lift stores it from a nest of its
    own and the loop runs once for each side of it. In the third, ``r`` is read by a fold and by what reads the fold."""
    return LoopOp(
        body=parse_body(
            dedent(
                """
                for g in 0..3:
                  for i in 0..5:
                    p = load P[g, i]
                    A[g, i] = p
                  for j in 0..4:
                    for k in 0..7:
                      x = load X[j, k]
                      s <- add(s, x) over k
                    B[g, j] = s
                  for m in 0..6:
                    for a in 0..8:
                      n = load N[m]
                      r = exp(n)
                      for c in 0..8:
                        y = load Y[m, a, c]
                        z = y * r
                        t <- add(t, z) over c
                      q = load Q[g, a]
                      v = t * r
                      w = v * q
                      u <- add(u, w) over a
                    d <- add(d, u) over m
                  C[g] = d
                """
            )
        )
    )


def test_a_value_a_fold_and_its_reader_read_is_bound_ahead_of_both() -> None:
    """The lowered term binds ``r`` around the loop of the fold's reader and again in it, behind the fold. Each stays: the
    fold reads the one around it."""
    body = lift_kernel(_three_stores()).loop_body
    assert body.unbound_reads() == []
    kernel = LoopOp(body=optimize_body(body))  # each value once, in the written order: a Loop kernel binds a name once
    rng = np.random.default_rng(1)
    shapes = {"P": (3, 5), "X": (4, 7), "N": (6,), "Y": (6, 8, 8), "Q": (3, 8)}
    given = {name: rng.standard_normal(shape, np.float32) for name, shape in shapes.items()}
    got = dict(zip(kernel.outputs, kernel.forward(*(given[name] for name in kernel.inputs)), strict=True))
    want = {
        "A": given["P"],
        "B": np.broadcast_to(given["X"].sum(-1), (3, 4)),
        "C": np.einsum("m,mac,ga->g", np.exp(given["N"]) ** 2, given["Y"], given["Q"]),
    }
    assert got.keys() == want.keys()
    for output, array in got.items():
        np.testing.assert_allclose(array, want[output], rtol=1e-4, atol=1e-4, err_msg=output)


def test_the_lift_refuses_to_write_a_read_nothing_ahead_binds(monkeypatch) -> None:
    """A body that reads a name out of its scope is a fault of the compiler, and the lift says so by the kernel, the
    statement and the name."""
    late = parse_body("for m in 0..6:\n  y = exp(n)\n  n = load N[m]\n  C[m] = y")
    monkeypatch.setattr(TileOp, "stored_body", late)
    with pytest.raises(RuntimeError, match=r"stores C reads 'n' where nothing ahead binds it: `y = exp\(n\)`"):
        lift_kernel(_three_stores())


def test_the_lift_reads_a_size_of_the_program_and_no_other_free_name(monkeypatch) -> None:
    """A kernel may read a named size that no buffer and no loop of its own has, as a piece of a cut does. The launch
    binds it, as a size of the program, so it is no fault. Any other name that nothing binds is one, beside a size of
    the program too."""
    late = parse_body("for m in 0..6:\n  let i64 v = n - 1\n  y = exp(other)\n  C[m] = y")
    monkeypatch.setattr(TileOp, "stored_body", late)
    with binding_extents({"n", "other"}):
        lift_kernel(_three_stores())
    with binding_extents({"n"}), pytest.raises(RuntimeError, match=r"stores C reads 'other' where nothing ahead binds it"):
        lift_kernel(_three_stores())
    with pytest.raises(RuntimeError, match=r"stores C reads 'n' where nothing ahead binds it"):
        lift_kernel(_three_stores())


def test_a_kernel_that_reads_a_size_and_no_buffer_is_one_kernel_outside_the_compile() -> None:
    """A bound worked out from a size of the program alone, as a cut of a paging program stores it: no buffer and no loop
    of the kernel has that size. A record asks for its identity once the compile is over, and a golden lifts it again,
    where no program binds its sizes."""
    body = parse_body("let i64 last = n - 1\nlet i64 one = 1\nbound = last + one\nC[0] = bound")
    kernel = LoopOp(body=body, outputs={"C": Tensor("C", (1,), "i64")})
    with binding_extents({"n"}):
        tile = lift_kernel(kernel)
        inside = tile.identity_key(with_io=True)
    assert replace(tile, placement_decided=True).identity_key(with_io=True) == inside
    assert lift_kernel(kernel).identity_key(with_io=True) == inside


def test_a_load_whose_place_is_a_value_takes_that_value_as_an_operand() -> None:
    """The row of a gather is loaded around both folds, and its scale around the inner one. Lifted, the scale was a slab
    over the coordinates ``row`` and ``k``: nothing tied it to the load of ``row``, and a fill of a packed NVFP4 weight
    of an expert read ``row`` ahead of it (row 819 of the RTX 4090 golden)."""
    text = """
    for i in 0..4:
      i64 row = load sel[i]
      for k in 0..8:
        f32 scale = load s[row, k]
        for j in 0..16:
          f32 w = load weight[row, k, j]
          p = w * scale
          inner <- add(inner, p) over j
        h = exp(inner)
        outer <- add(outer, h) over k
      out[i] = outer
    """
    tile = lift_kernel(LoopOp(body=parse_body(dedent(text))))
    coordinates = {axis.name for axis in tile.axes}
    pending = [tile.op]
    while pending:
        term = pending.pop()
        assert term.free_axes <= coordinates, f"{term.exposes} reads {sorted(term.free_axes - coordinates)} as a coordinate"
        pending.extend(term.operands)
