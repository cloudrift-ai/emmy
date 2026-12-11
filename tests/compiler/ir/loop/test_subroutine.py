"""A kernel formed from a body with subroutine calls computes what the calls compute, and a buffer renaming keeps a
shared definition one. The expansion itself is the statement crate's step, tested beside it."""

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.stmt import Body, Call, expand_calls, parse_body, prepare_body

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
    prepared = prepare_body(body)
    assert len(definitions(prepared)) == 1
    assert len(tuple(prepared.iter_of_type(Call))) == (1 if offset == 0 else 2)

    op = LoopOp(body=expand_calls(body))
    assert not tuple(op.body.iter_of_type(Call))
    assert len(op.body.accums) == (1 if offset == 0 else 2)
    assert len([load for load in op.body.loads if load.input == "x"]) == 1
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
    expanded = LoopOp(body=expand_calls(compact)).body.rename_buffers({"x": "input", "weight": "matrix", "out": "output"})
    assert expand_calls(renamed).structural_key() == expanded.structural_key()
