"""The join of a region's loops keeps a subroutine apart from itself bound to other buffers, once the join has turned
their reads of the region into calls of other loops."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import joined
from emmy.compiler.ir.stmt import parse_body

pytest.importorskip("cppyy")

READER = """
sub s(p0 in 0..8) -> v0:
  in0 = load a[p0]
  in1 = load w[p0]
  v0 = in0 * in1
for i in 0..8:
  u = call s[a, w](i)
  v = call s[c, w](i)
  r = u + v
  out[i] = r
"""


def test_one_definition_bound_to_two_stored_buffers_is_two_subroutines() -> None:
    """One product, called at a buffer one loop stores and at a buffer another stores: joined, the first is a product
    of a call of the one loop and the second of a call of the other. They compute other things under one name."""
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp

    loops = {
        "first": parse_body("for j in 0..8:\n  x0 = load x[j]\n  a[j] = x0\n"),
        "second": parse_body("for j in 0..8:\n  y0 = load y[j]\n  y1 = y0 + 1.0\n  c[j] = y1\n"),
        "reader": parse_body(READER),
    }
    edges = {("reader", "a"): ("first", "a"), ("reader", "c"): ("second", "c")}
    body = joined(loops, edges, (("reader", "out"),))
    # A body's text defines a name once: it is spelled only where no two subroutines share one.
    assert "call" in str(body)
    rng = np.random.default_rng(0)
    x, y, w = (rng.uniform(0.1, 1.0, size=8).astype(np.float32) for _ in range(3))
    got = execute_loop_op_cpp(LoopOp(body=body), {"x": x, "y": y, "w": w}, {"out": (8,)}, None)
    np.testing.assert_allclose(got, x * w + (y + 1.0) * w, rtol=1e-5)
