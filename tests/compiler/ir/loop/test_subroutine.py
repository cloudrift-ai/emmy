"""A kernel keeps a subroutine where it names repeated work, computes what its calls compute, and a buffer renaming
keeps a shared definition one. A reader that needs every operation reads the kernel written out. The expansion and
the rule are the statement crate's, tested beside it."""

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp, splice_loops
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.stmt import Accum, Body, Call, Loop, parse_body, stored_values_in_place, written_out

_PROJECT = """
sub project(row in 0..3, col in 0..8) -> sum:
    for k in 0..16:
        xv = load x[row, k]
        wv = load weight[col, k]
        product = multiply(xv, wv)
        sum <- add(sum, product) over k
"""


def _body(offset: int, *, target: str = "project", other: str | None = None, definitions: str = _PROJECT) -> Body:
    # The caller's k shadows the definition's internal k: expansion must be hygienic.
    return parse_body(
        f"""
{definitions}
for k in 0..3:
    for c in 0..8:
        left = call {target}[x, weight](k, c)
        right = call {other or target}[x, weight](k, (c + {offset}) % 8)
        value = add(left, right)
        out[k, c] = value
"""
    )


@pytest.mark.parametrize("offset", [0, 4])
def test_shifted_calls_preserve_values_and_share_common_loads(offset):
    body = _body(offset)
    # The kernel keeps the projection its sum reads at two columns. Read twice at one cell it is one use, since the
    # sum of a value with itself is twice it, and no repeated work. The calls stand in the subroutine of what the
    # kernel stores, so they are read with the stored value in place.
    op = LoopOp(body=body)
    in_place = stored_values_in_place(op.body)
    assert len(tuple(in_place.iter_of_type(Call))) == (0 if offset == 0 else 2)
    assert len(definitions(in_place)) == (0 if offset == 0 else 1)
    flat = op.written_out().body
    assert not tuple(flat.iter_of_type(Call))
    assert len(flat.accums) == (1 if offset == 0 else 2)
    assert len([load for load in flat.loads if load.input == "x"]) == 1
    x = np.linspace(-1, 1, 48, dtype=np.float32).reshape(3, 16)
    weight = np.linspace(-0.5, 0.5, 128, dtype=np.float32).reshape(8, 16)
    inputs = {"x": x, "weight": weight}
    actual = op.forward(*(inputs[name] for name in op.inputs))
    projected = x @ weight.T
    np.testing.assert_allclose(actual, projected + np.roll(projected, -offset, axis=1), rtol=2e-6, atol=2e-6)


def test_buffer_renaming_preserves_shared_definitions():
    compact = _body(4)
    renamed = compact.rename_buffers({"x": "input", "weight": "matrix", "out": "output"})
    assert len(definitions(renamed)) == 1
    assert definitions(renamed)[0].buffers == ("input", "matrix")
    expanded = written_out(compact).rename_buffers({"x": "input", "weight": "matrix", "out": "output"})
    assert written_out(renamed).structural_key() == expanded.structural_key()


_PROJECTION = """
for i in 0..4:
    for j in 0..6:
        for k in 0..8:
            xv = load x[i, k]
            wv = load {weight}[j, k]
            p = multiply(xv, wv)
            s <- add(s, p) over k
        {out}[i, j] = s
"""

_PRODUCT = """
for i in 0..4:
    for j in 0..6:
        gv = load gate[i, j]
        uv = load up[i, j]
        y = multiply(gv, uv)
        out[i, j] = y
"""


def test_two_projections_against_one_operand_are_one_subroutine_and_one_reduction():
    """Fusion joins each projection as a call of its subroutine. The two are one reduction over two weights, so the
    kernel spells it once and calls it twice. Written out, they are one loop that loads the shared operand once, and
    that loop is what the lift forms one fold with two states from."""
    from emmy.compiler.pipeline.passes.tile._row import lift_kernel

    loops = {
        "gate": LoopOp(body=parse_body(_PROJECTION.format(weight="wg", out="gate"))),
        "up": LoopOp(body=parse_body(_PROJECTION.format(weight="wu", out="up"))),
        "out": LoopOp(body=parse_body(_PRODUCT)),
    }
    kernel = splice_loops(loops, {("out", "gate"): ("gate", "gate"), ("out", "up"): ("up", "up")}, roots=(("out", "out"),))
    gate, up = stored_values_in_place(kernel.body).iter_of_type(Call)  # the calls the stored value is made of
    assert gate.target.name == up.target.name and gate.args == up.args

    flat = kernel.written_out()
    (reduction,) = (loop for loop in flat.body.iter_of_type(Loop) if loop.is_reduce)
    assert len([stmt for stmt in reduction.body if isinstance(stmt, Accum)]) == 2
    assert [load.input for load in flat.body.loads].count("x") == 1

    tile = lift_kernel(kernel)
    assert [len(view.exposes) for view in tile.views if view.axis is not None] == [2]
    rng = np.random.default_rng(0)
    arrays = {"x": rng.standard_normal((4, 8)), "wg": rng.standard_normal((6, 8)), "wu": rng.standard_normal((6, 8))}
    arrays = {name: value.astype(np.float32) for name, value in arrays.items()}
    got = kernel.forward(*(arrays[name] for name in kernel.inputs))
    np.testing.assert_allclose(got, (arrays["x"] @ arrays["wg"].T) * (arrays["x"] @ arrays["wu"].T), rtol=1e-5, atol=1e-5)
