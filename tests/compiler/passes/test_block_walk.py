"""PROTOTYPE: a forward substitution's row walk becomes the kernels of a block inverse.

The walk is cut at half its rows inside one body, which leaves three carried states: the rows above the cut, the
block on the diagonal below it, and the corner. The corner is walked by the block's own coefficients, so one rewrite
that decides nothing writes it as a product with the block's result, and what is left carries two states. Applied
again to each half, the walks shrink to the leaf size and every corner is a product kernel. The numbers are held to
the row loop NumPy runs.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from tests.compiler.helpers import requires_cuda

block_walk = import_module("emmy.compiler.pipeline.passes.loop._block_walk")

BLOCKS = ("up", "corner", "low")


def _row_loop(a: np.ndarray) -> np.ndarray:
    """``T`` with ``inverse(I - tril(a, -1)) = I + T``, a row a step: a model's forward substitution."""
    t = np.tril(a, -1).astype(np.float64)
    for i in range(1, a.shape[-1]):
        row, sub = t[..., i, :i].copy(), t[..., :i, :i].copy()
        t[..., i, :i] = row + (row[..., :, None] * sub).sum(-2)
    return t


def _input(batch: int, rows: int) -> np.ndarray:
    return (np.random.default_rng(0).standard_normal((batch, rows, rows)) * 0.3).astype(np.float32)


def _run(body, a: np.ndarray, shapes: dict[str, tuple[int, ...]]) -> dict[str, np.ndarray]:
    op = LoopOp(body=body)
    result = execute_loop_op_cpp(op, {"a": a}, shapes)
    return dict(zip(op.outputs, result if isinstance(result, tuple) else (result,), strict=True))


def _blocks(a: np.ndarray) -> dict[str, np.ndarray]:
    half, want = a.shape[-1] // 2, _row_loop(a)
    return {"up": want[:, :half, :half], "corner": want[:, half:, :half], "low": want[:, half:, half:]}


def _cut(batch: int = 2, rows: int = 8):
    walk = LoopOp(body=block_walk.walk_body(batch, rows)).body
    return LoopOp(body=block_walk.blocked(walk, BLOCKS)).body


def test_a_walk_cut_at_half_its_rows_carries_three_states_in_one_body() -> None:
    a = _input(2, 8)
    cut = _cut()

    above, below = (block_walk.walks(stmt) for stmt in cut)
    assert [len(above), len(below)] == [1, 2], "the rows above the cut, then the block and the corner over one loop"
    got = _run(cut, a, dict.fromkeys(BLOCKS, (2, 4, 4)))
    for name, want in _blocks(a).items():
        np.testing.assert_allclose(got[name], want, rtol=1e-5, atol=1e-6, err_msg=name)


def test_a_state_walked_by_another_states_coefficients_is_a_product_with_its_result() -> None:
    a = _input(2, 8)
    cut = _cut()

    product = block_walk.walks_as_products(cut)

    assert len(cut.carries) == 3 and len(product.carries) == 2, "the corner is no state"
    # The rule is a normal form: it leaves its own result alone, and so does the normal form every body takes.
    assert block_walk.walks_as_products(product) == product and LoopOp(body=product).body == product
    got = _run(product, a, dict.fromkeys(BLOCKS, (2, 4, 4)))
    for name, want in _blocks(a).items():
        np.testing.assert_allclose(got[name], want, rtol=1e-5, atol=1e-6, err_msg=name)


def test_a_state_walked_by_other_coefficients_stays_a_state() -> None:
    """The corner's step read from another buffer is another matrix: the block's result says nothing of it."""
    cut = _cut()
    (corner,) = (walk for stmt in cut for walk in block_walk.walks(stmt) if walk.column() is None)
    (total,) = corner.sums
    changed = LoopOp(body=cut.map(lambda stmt: stmt.replace(input="b") if stmt == total.coefficient else stmt)).body

    assert len(changed.carries) == 3 and block_walk.walks_as_products(changed) == changed


@pytest.mark.parametrize(("batch", "rows", "leaf", "kernels"), [(2, 8, 4, 4), (2, 8, 2, 10), (3, 16, 4, 10)])
def test_a_walk_cut_down_to_its_leaf_size_matches_the_row_loop(batch: int, rows: int, leaf: int, kernels: int) -> None:
    a = _input(batch, rows)
    graph = block_walk.block_inverse(batch, rows, leaf)

    ops = [node for node in graph.nodes.values() if isinstance(node.op, LoopOp)]
    carried = [node for node in ops if node.op.body.carries]
    assert len(ops) == kernels and len(carried) == rows // leaf
    assert all(len(node.op.body.carries) == 1 and node.outputs[0].shape[-1].as_static() == leaf for node in carried)

    arrays = {"a": a}
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, LoopOp):
            shape = tuple(dim.as_static() for dim in node.outputs[0].shape)
            arrays[node_id] = execute_loop_op_cpp(node.op, arrays, {node_id: shape})
    np.testing.assert_allclose(arrays["out"], _row_loop(a), rtol=1e-5, atol=1e-6)


@requires_cuda
def test_the_kernels_of_a_cut_walk_match_the_row_loop_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline import LOWERING_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    a = _input(4, 16)
    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(LOWERING_PASSES).run(block_walk.block_inverse(4, 16, 4)), {"a": a})

    (out,) = result.outputs.values()
    np.testing.assert_allclose(np.asarray(out).reshape(a.shape), _row_loop(a), rtol=1e-5, atol=1e-6)
