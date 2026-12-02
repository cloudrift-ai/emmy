"""PROTOTYPE: the steps of a walk composed as maps on the rows they write.

A kernel that carries a matrix and defines a row of it a step is a chain of affine maps. The composition walks every
part of the rows alone, all parts in one kernel, and then composes neighbour parts, one kernel a level. Each kernel
is checked against the row loop NumPy runs, off the GPU through the Loop IR runner and on a card through the
pipeline.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from tests.compiler.helpers import requires_cuda

compose_walk = import_module("emmy.compiler.pipeline.passes.tile._compose_walk")


def _row_loop(coefficients: np.ndarray, start: np.ndarray | None = None, whole: bool = False) -> np.ndarray:
    """The walk NumPy runs: row ``i`` is what it starts from plus its coefficients times the rows above, at the
    cells left of its diagonal or (``whole``) at every cell."""
    start = coefficients if start is None else start
    rows = coefficients.shape[-1]
    state = np.zeros(coefficients.shape, np.float64)
    for i in range(1, rows):
        cells = rows if whole else i
        state[..., i, :cells] = start[..., i, :cells] + (coefficients[..., i, :i, None] * state[..., :i, :cells]).sum(-2)
    return state


def _inputs(batch: int, rows: int, names: tuple[str, ...] = ("a",)) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {name: (rng.standard_normal((batch, rows, rows)) * 0.2).astype(np.float32) for name in names}


def _kernels(graph) -> list:
    return [node for node in graph.nodes.values() if isinstance(node.op, LoopOp)]


def _run(graph, arrays: dict[str, np.ndarray]) -> np.ndarray:
    arrays = dict(arrays)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, LoopOp):
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(node.op, arrays, shapes)
            arrays.update(zip(node.op.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    return arrays["out"]


def test_a_walk_is_read_as_a_map_on_the_row_it_writes() -> None:
    (node,) = _kernels(compose_walk.walk_graph(2, 8))
    (loop,) = node.op.body

    (walk,) = compose_walk.walks(loop)

    assert walk.first == 1 and len(walk.conditions) == 1 and len(walk.offset) == 1, "row s + 1, left of its diagonal"
    assert walk.total.coefficient.input == "a" and walk.total.state.input == walk.carry.name


@pytest.mark.parametrize(("rows", "leaf"), [(8, 1), (8, 2), (16, 4), (16, 8), (64, 8)])
def test_the_composition_is_one_walk_of_every_part_and_one_kernel_a_level(rows: int, leaf: int) -> None:
    arrays = _inputs(2, rows)

    graph = compose_walk.composed(compose_walk.walk_graph(2, rows), leaf)

    kernels = _kernels(graph)
    levels = (rows // leaf).bit_length() - 1
    # A part of one row walks nothing: its kernel carries no state, and no kernel of the composition is serial.
    assert len(kernels) == 1 + levels and [len(node.op.body.carries) for node in kernels] == [int(leaf > 1)] + [0] * levels
    if leaf > 1:
        (steps,) = kernels[0].op.body
        assert steps.axis.extent.as_static() == leaf, "the serial chain is a part's rows"
    np.testing.assert_allclose(_run(graph, arrays), _row_loop(arrays["a"]), rtol=1e-4, atol=1e-5)


def test_a_matrix_and_what_its_rows_start_from_are_two_buffers_where_they_are_two_values() -> None:
    """A row that starts from its own coefficients gives a part's matrix and its start the same numbers, so one
    buffer holds both. A row that starts from another buffer does not: the walk carries both, and each level
    composes both. Asked for, the two buffers give the same result where one would do."""
    arrays = _inputs(2, 16, ("a", "b"))

    two = compose_walk.composed(compose_walk.walk_graph(2, 16, start="b"), 4)
    asked = compose_walk.composed(compose_walk.walk_graph(2, 16), 4, merge=False)

    for graph in (two, asked):
        walked, *levels = _kernels(graph)
        assert len(walked.op.body.carries) == 2 and [len(node.outputs) for node in levels] == [2, 1]
    np.testing.assert_allclose(_run(two, arrays), _row_loop(arrays["a"], arrays["b"]), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_run(asked, arrays), _row_loop(arrays["a"]), rtol=1e-4, atol=1e-5)


def test_a_step_that_writes_its_whole_row_composes_over_every_column() -> None:
    arrays = _inputs(2, 16)

    graph = compose_walk.composed(compose_walk.walk_graph(2, 16, whole=True), 4)

    np.testing.assert_allclose(_run(graph, arrays), _row_loop(arrays["a"], whole=True), rtol=1e-4, atol=1e-5)


def test_rows_that_do_not_halve_down_to_the_part_are_refused() -> None:
    with pytest.raises(ValueError, match="do not split"):
        compose_walk.composed(compose_walk.walk_graph(2, 12), 4)


_ROW_LOOP = """
import torch, torch.nn as nn
class RowLoop(nn.Module):
    # a model's forward substitution: the rows are defined in place, each from its own cells and the rows above
    def forward(self, a):
        a = a.tril(-1)
        for i in range(1, {rows}):
            row = a[..., i, :i].clone()
            sub = a[..., :i, :i].clone()
            a[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        return a
m = RowLoop()
m(torch.randn(3, {rows}, {rows}) * 0.1)
"""


def _traced(rows: int):
    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_ROW_LOOP.format(rows=rows))
    return Pipeline.build(LOOP_PASSES).run(graph), module


@pytest.mark.parametrize("rows", [8, 16])
def test_a_traced_row_loop_composes_with_no_kernel_that_carries_a_state(rows: int) -> None:
    """The traced loop reads its coefficients from the row of its state it is about to define, seeds the state from
    a buffer, and leaves its first and last rows to the kernels beside it. The normal form gives its step one
    select, the seed reading makes it a map on the rows above, and the composition starts from the seed wherever no
    step writes."""
    import torch  # noqa: PLC0415

    graph, module = _traced(rows)
    assert sum(bool(node.op.body.carries) for node in _kernels(graph)) == 1

    composed = compose_walk.composed(graph, 1)

    assert not any(node.op.body.carries for node in _kernels(composed))
    arrays = _inputs(3, rows)
    want = module(torch.from_numpy(arrays["a"].copy())).numpy()
    (out,) = composed.outputs
    got = dict(arrays)
    for node_id in composed.topological_order():
        node = composed.nodes[node_id]
        if isinstance(node.op, LoopOp):
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(node.op, got, shapes)
            got.update(zip(node.op.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    np.testing.assert_allclose(got[out].reshape(want.shape), want, rtol=1e-4, atol=1e-5)


SCAN = "REDUCE@map.1/scan"  # the site of the state the traced row loop carries


def _lifted(rows: int):
    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415

    graph, module = _traced(rows)
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp) and n.op.carries)
    return lifted, node, module


def test_the_split_fork_offers_a_traced_row_loop_its_steps_composed() -> None:
    """The step is no one matrix on every column, so the probe's split has nothing to offer; the fork offers the
    walk whole beside its steps composed as the rows they wrote, spelled as one step a part to every depth."""
    from emmy.compiler.pipeline import Match  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._split import split_forks  # noqa: PLC0415

    lifted, node, _ = _lifted(8)
    carry = node.op.states[0].write
    assert node.op.op.affine(carry.name, carry.cells, carry.value) is None

    forks = split_forks(Match(graph=lifted, root_node_id=node.id, rule=None), node)

    assert [fork.knobs for fork in forks] == [{SCAN: ""}, {SCAN: "g5k3"}]


@pytest.mark.parametrize(("rows", "pin"), [(8, "g5k3"), (16, "g13k4")])
def test_the_split_of_a_traced_row_loop_leaves_no_kernel_that_carries_a_state(rows: int, pin: str) -> None:
    import torch  # noqa: PLC0415

    from emmy.compiler.ir.tile import TileOp  # noqa: PLC0415
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, module = _traced(rows)
    with pinned_knobs({SCAN: pin}):
        cut = Pipeline.build(["tile/lift", "tile/cut"], select=["lift", "cut"]).run(graph)

    tiles = [node for node in cut.nodes.values() if isinstance(node.op, TileOp)]
    assert not any(node.op.carries for node in tiles)
    arrays = _inputs(3, rows)
    want = module(torch.from_numpy(arrays["a"].copy())).numpy()
    got = dict(arrays)
    for node_id in cut.topological_order():
        node = cut.nodes[node_id]
        if isinstance(node.op, TileOp):
            loop = LoopOp(body=node.op.loop_body)
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(loop, got, shapes)
            got.update(zip(loop.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    (out,) = cut.outputs
    np.testing.assert_allclose(got[out].reshape(want.shape), want, rtol=1e-4, atol=1e-5)


def test_a_pin_that_names_another_width_of_a_row_walk_is_refused() -> None:
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _ = _traced(8)
    with pinned_knobs({SCAN: "g5k1"}), pytest.raises(ValueError, match="one step a part, to every depth"):
        Pipeline.build(["tile/lift", "tile/cut"], select=["lift", "cut"]).run(graph)


def test_a_state_seeded_from_a_buffer_composes_at_one_row_a_part_alone() -> None:
    graph, _ = _traced(8)
    with pytest.raises(ValueError, match="one row a part"):
        compose_walk.composed(graph, 2)


@requires_cuda
@pytest.mark.parametrize(("leaf", "merge"), [(1, None), (4, None), (4, False)])
def test_the_composition_matches_the_row_loop_on_the_gpu(leaf: int, merge: bool | None) -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline import LOWERING_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    arrays = _inputs(4, 32)
    graph = compose_walk.composed(compose_walk.walk_graph(4, 32), leaf, merge)
    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(LOWERING_PASSES).run(graph), arrays)

    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(arrays["a"].shape), _row_loop(arrays["a"]), rtol=1e-4, atol=1e-5)
