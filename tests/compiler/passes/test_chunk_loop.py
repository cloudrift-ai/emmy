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
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Accum, Call, Load, Select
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
        body = kernel.form
        # Every output column reads a chunk's masked product of its queries and keys, so that product is one
        # subroutine, over the chunk and the cell. The kernel calls it at the chunk the token lies in.
        (product,) = definitions(body)
        assert [axis.extent.as_static() for axis in product.axes] == [chunks, 8, 8]
        (call,) = body.iter_of_type(Call)
        assert [str(arg) for arg in call.args] == ["a0 / 8", "a0 % 8", "a2"]
        assert len(body.accums) == 1 and len(product.body.accums) == 1 and not tuple(body.iter_of_type(Select))
        (mask,) = product.body.iter_of_type(Select)
        assert "p2 < p1 + 1" in str(mask), "the one select left is the chunk's own triangle"
        (out,) = fused.outputs
        # The order of two operands that commute may follow the extents: the statements are compared, not their text.
        texts[chunks] = sorted(type(stmt).__name__ for stmts in (body, product.body) for stmt in stmts.iter())
        # Written out whole, as the lift reads it, it is one copy of the work too.
        whole = kernel.body
        assert [load.input for load in whole.iter_of_type(Load)].count("q") == 1 and len(
            {stmt.name for stmt in whole.iter_of_type(Accum)}
        ) == 2

        arrays = _inputs(fused)
        reference = module(torch.from_numpy(arrays["q"]), torch.from_numpy(arrays["k"])).numpy()
        got = execute_loop_op_cpp(kernel, arrays, {out: reference.shape})
        np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)
    assert texts[4] == texts[8]


def test_the_chunk_rules_output_is_one_body_beside_its_first_and_last_chunks() -> None:
    """The output of chunk ``c`` reads the state at ``c - 1``, so the chunks between the first and the last are one
    body at the chunk. The first chunk reads the zero state the rule starts from, folded in, and the last one a
    value of a step the recurrence does not take (nothing reads its state): each stays a branch of its own. The
    kernel's text is as long at four chunks as at eight."""
    lines = {}
    for chunks in (4, 8):
        code = _GATED_DELTA_RULE.replace("chunk_size=4", "chunk_size=8").replace("16, 2", f"{8 * chunks}, 2")
        fused, kernel, _ = _fused(code)
        (store,) = kernel.form.writes
        chosen = kernel.form.definitions[store.value]
        assert isinstance(chosen, Select)
        assert [str(branch.select) for branch in chosen.branches] == [f"{chunks - 1} <= a1", f"1 <= a1 && a1 < {chunks - 1}", "true"]
        lines[chunks] = len(str(kernel.form).splitlines())
    assert lines[4] == lines[8]
