"""A Python loop over chunks fuses into one copy of the chunk's work.

The tracer unrolls the loop: one copy of the work per chunk, joined by a concatenation or by stores into slices of
one tensor. Fused, the copies are the branches of a select that tests the chunk, and the normal form writes them once,
as the body at the chunk the cell lies in. The kernel then holds the same statements at any number of chunks.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions, written_out
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from tests.compiler.passes.test_roll_recurrence import _GATED_DELTA_RULE

_CHUNKS = """
import torch, torch.nn as nn
class Chunks(nn.Module):
    # each chunk attends inside itself: no state crosses from one chunk to the next
    def forward(self, q, k):
        C = 8
        {start}
        for c in range(q.shape[1] // C):
            qc, kc = q[:, c*C:(c+1)*C], k[:, c*C:(c+1)*C]
            {store}((qc @ kc.transpose(1, 2)).tril() @ kc)
        return {out}
m = Chunks()
m(torch.randn(1, {tokens}, 8), torch.randn(1, {tokens}, 8))
"""

_JOINS = {
    "concatenated": {"start": "outs = []", "store": "outs.append", "out": "torch.cat(outs, 1)"},
    "stored in slices": {"start": "out = torch.zeros_like(q)", "store": "out[:, c*C:(c+1)*C] = ", "out": "out"},
}


def _statements(code: str, inputs: tuple[str, ...]) -> list[str]:
    """The statements of the one Loop kernel ``code`` fuses into, read with its subroutines written out, and of the
    recurrences it then calls, by type. The kernel is held to eager on the host first: the module's own output on
    random inputs."""
    graph, _, (module, _, _) = graph_from_code(code)
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    (kernel,) = (node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    rng = np.random.default_rng(0)
    arrays = {}
    for node in fused.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp):
            shape = tuple(dim.as_static() for dim in node.outputs[0].shape)
            fill = rng.random(shape) if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[node.outputs[0].name] = fill.astype(np.float32)
    reference = module(*(torch.from_numpy(arrays[name]) for name in inputs)).numpy()
    (out,) = fused.outputs
    got = execute_loop_op_cpp(kernel, arrays, {out: reference.shape})
    np.testing.assert_allclose(np.asarray(got).reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)
    body = written_out(kernel.body)
    bodies = (body, *(target.body for target in definitions(body)))
    # The order of two operands that commute may follow the extents: the statements are compared, not their text.
    return sorted(type(stmt).__name__ for body in bodies for stmt in body.iter())


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): a loop of chunks with no state is one copy of its work for each chunk "
        "(the merge of copies that meet in a select is gone from the normal form), so the text and the work grow "
        "with the chunks; main has one copy"
    ),
)
@pytest.mark.parametrize("join", _JOINS)
def test_a_chunk_loop_with_no_state_is_one_copy_of_its_work_at_any_number_of_chunks(join: str) -> None:
    four, eight = (_statements(_CHUNKS.format(tokens=8 * chunks, **_JOINS[join]), ("q", "k")) for chunks in (4, 8))
    assert four == eight


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-too-long): a traced chain of row steps is written out under the bound of 256 "
        "statements a statement: its text doubles and the work it runs grows about 9 times a row (loop/fusion "
        "splice_loops, simplify), so the test does not end; under 35 s on main. Not run: it does not end in an "
        "hour"
    ),
)
def test_the_chunk_rule_is_one_copy_of_its_work_at_any_number_of_chunks() -> None:
    """The output of chunk ``c`` reads the state at ``c - 1``, so the chunks are one body at the chunk, whatever their
    number: the kernel holds the same statements at eight chunks as at four."""
    code = _GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8")
    four, eight = (_statements(code.replace("16, 2", f"{8 * chunks}, 2"), ("q", "k", "v", "g", "beta")) for chunks in (4, 8))
    assert four == eight
