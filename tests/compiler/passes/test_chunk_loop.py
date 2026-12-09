"""A Python loop over chunks fuses into one copy of the chunk's work.

The tracer unrolls the loop: one copy of the work per chunk, joined by a concatenation or by stores into slices of
one tensor. Fused, the copies are the branches of a select that tests the chunk, and the normal form writes them once,
as the body at the chunk the cell lies in. The kernel's text is then the same at any number of chunks.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Accum, Load, Select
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


def _fused(code: str):
    graph, _, (module, _, _) = graph_from_code(code)
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    (kernel,) = (node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    return fused, kernel, module


def _inputs(graph, scale: float = 1.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    arrays = {}
    for node in graph.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp):
            shape = tuple(dim.as_static() for dim in node.outputs[0].shape)
            fill = rng.random(shape) * scale if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[node.outputs[0].name] = fill.astype(np.float32)
    return arrays


@pytest.mark.parametrize("join", _JOINS)
def test_a_chunk_loop_with_no_state_is_one_copy_of_its_work_at_any_number_of_chunks(join: str) -> None:
    texts = {}
    for chunks in (4, 8):
        fused, kernel, module = _fused(_CHUNKS.format(tokens=8 * chunks, **_JOINS[join]))
        body = kernel.body
        # One read of the queries, the keys read once for the product and once for the sum, and no select on the chunk.
        assert [load.input for load in body.iter_of_type(Load)].count("q") == 1
        assert len(body.accums) == 2 and len({stmt.name for stmt in body.iter_of_type(Accum)}) == 2
        (mask,) = body.iter_of_type(Select)
        assert "a2 < a0 % 8 + 1" in str(mask), "the one select left is the chunk's own triangle"
        (out,) = fused.outputs
        # The order of two operands that commute may follow the extents: the statements are compared, not their text.
        texts[chunks] = sorted(type(stmt).__name__ for stmt in body.iter())

        arrays = _inputs(fused)
        reference = module(torch.from_numpy(arrays["q"]), torch.from_numpy(arrays["k"])).numpy()
        got = execute_loop_op_cpp(kernel, arrays, {out: reference.shape})
        np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)
    assert texts[4] == texts[8]


def test_the_chunk_rules_output_is_one_body_beside_the_first_chunks() -> None:
    """The output of chunk ``c`` reads the state at ``c - 1``, so the chunks after the first are one body at the chunk.
    The first chunk reads the zero state the rule starts from, folded in, and stays a branch of its own. The kernel's
    text is the same at four chunks and at eight."""
    texts = {}
    for chunks in (4, 8):
        code = _GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", f"{8 * chunks}, 2")
        fused, kernel, _ = _fused(code)
        # The select the output is stored through: the chunks after the first, then the first.
        (store,) = kernel.body.writes
        chosen = kernel.body.definitions[store.value]
        assert isinstance(chosen, Select) and [str(branch.select) for branch in chosen.branches] == ["1 <= a1", "true"]
        texts[chunks] = len(str(kernel.body).splitlines())
    assert texts[4] == texts[8]
