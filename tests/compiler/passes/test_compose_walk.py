"""The steps of a walk composed as maps on the rows they write: the split of a carried state whose step defines one
row of it.

A kernel that carries a matrix and defines a row of it a step is a chain of affine maps. At one row a part a part
walks nothing, so the composition is one kernel that holds what every row starts from and one kernel a level that
composes neighbour parts, none carrying a state. Each kernel is checked against the row loop NumPy or PyTorch runs,
off the GPU through the Loop IR runner and on a card through the pipeline.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Body, NotTold, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile import _compose_walk as compose_walk
from emmy.compiler.pipeline.passes.tile._fromloop import State, buffer_seed, carried, stored_form
from emmy.compiler.pipeline.passes.tile._row import one_step
from tests.compiler.helpers import host_kernel, recurrent, requires_cuda, state_pins


def _walk_body(batch: int, rows: int, start: str | None = None, whole: bool = False, batch_last: bool = False) -> Body:
    """A forward substitution over ``rows`` rows as one kernel that carries its state, with the coefficients read
    from the input and the sum over the rows that hold a value. A row starts from its own coefficients, or from
    ``start`` where that names another buffer. A step writes the cells left of its row's diagonal, or (``whole``)
    its whole row. The state is stored with its batch first, or (``batch_last``) behind its matrix."""
    summed, written = ("0..s + 1", "i == s + 1") if whole else ("j + 1..s + 1", "i == s + 1 && j < s + 1")
    above, here = ("k, j, b", "i, j, b") if batch_last else ("b, k, j", "b, i, j")
    return recurrent(
        f"""
for s in 0..{rows - 1}:
  for b in 0..{batch}:
    for i in 0..{rows}:
      for j in 0..{rows}:
        for k in {summed} of {rows}:
          c = load a[b, s + 1, k]
          x = load state[s - 1, {above}]
          p = c * x
          acc <- add(acc, p) over k
        own = load {start or "a"}[b, s + 1, j]
        new = acc + own
        old = load state[s - 1, {here}]
        v = select:
          new when {written}
          old when true
        state[s, {here}] = v
        out[b, i, j] = v
""",
        {"state": 0.0},
    )


def _walk_graph(batch: int, rows: int, start: str | None = None, whole: bool = False, batch_last: bool = False) -> Graph:
    """The graph of :func:`_walk_body`: its inputs and the one kernel."""
    graph = Graph()
    names = ["a", *([start] if start else [])]
    for name in names:
        graph.add_node(InputOp(), [], Tensor(name, (batch, rows, rows), F32), node_id=name)
    op = LoopOp(body=_walk_body(batch, rows, start=start, whole=whole, batch_last=batch_last))
    out = Tensor("out", (batch, rows, rows), F32)
    graph.add_node(replace(op, outputs={"out": out}), list(op.inputs), outputs=(out,), node_id="out")
    graph.inputs, graph.outputs = names, ["out"]
    return graph


def _composed(graph: Graph) -> Graph:
    """``graph`` with its one kernel that carries a state replaced by the kernels of the composition of its steps,
    each buffer of theirs shaped as the walk's output."""
    (node,) = (node for node in graph.nodes.values() if _carries(node.op))
    walk = compose_walk.walk_of(*(carried(one_step(node.op)) if isinstance(node.op, TileOp) else stored_form(node.op.body)))
    tensor = node.outputs[0]
    result = Graph()
    for node_id in graph.topological_order():
        other = graph.nodes[node_id]
        if other is not node:
            result.add_node(other.op, list(other.inputs), outputs=tuple(other.outputs), node_id=node_id)
            continue
        for body, stores in compose_walk.composition(walk):
            op = LoopOp(body=body)
            tensors = tuple(replace(tensor, name=name) for name in stores)
            result.add_node(replace(op, outputs={t.name: t for t in tensors}), list(op.inputs), outputs=tensors, node_id=stores[0])
    result.inputs, result.outputs = list(graph.inputs), list(graph.outputs)
    return result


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


def _carries(op) -> bool:
    """Whether ``op`` runs the steps of a state: a kernel that can be launched once a step, or a Loop kernel that
    holds a recurrence."""
    if isinstance(op, TileOp):
        return one_step(op) is not None
    return isinstance(op, LoopOp) and any(target.seed is not None for target in definitions(op.body))


def _kernels(graph) -> list:
    return [node for node in graph.nodes.values() if isinstance(node.op, LoopOp | TileOp)]


def _run(graph, arrays: dict[str, np.ndarray], out: str = "out") -> np.ndarray:
    """The buffer ``out`` of ``graph``, every kernel run as Loop IR."""
    arrays = dict(arrays)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, LoopOp | TileOp):
            loop = host_kernel(node) if isinstance(node.op, TileOp) else node.op
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(loop, arrays, shapes)
            arrays.update(zip(loop.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    return arrays[out]


def test_a_walk_is_read_as_a_map_on_the_row_it_writes() -> None:
    (node,) = _kernels(_walk_graph(2, 8))

    walk = compose_walk.walk_of(*stored_form(node.op.body))

    assert walk.first == 1 and len(walk.conditions) == 1 and len(walk.offset) == 1, "row s + 1, left of its diagonal"
    assert walk.total.coefficient.input == "a" and walk.total.state.input == walk.carry.name


def _launched_step(branches: str) -> tuple[Body, dict[str, State]]:
    """A row loop's kernel launched once a step, as the storing kernel holds it: the state in a buffer, seeded from
    ``start``, the coefficients read from the row the step is about to define, and ``branches`` its next value."""
    body = parse_body(
        f"""
for s in 0..7:
  for i in 0..8:
    for j in 0..8:
      f32 gate = load g[s]
      for k in 0..s + 1 of 7:
        f32 c = load state[s - 1, s + 1, k]
        f32 x = load state[s - 1, k, j]
        p = c * x
        acc <- add(acc, p) over k
      f32 own = load state[s - 1, s + 1, j]
      new = acc + own
      f32 old = load state[s - 1, i, j]
      v = select:
        {branches}
      state[s, i, j] = v
      out[i, j] = v
"""
    )
    (store,) = (write for write in body.iter_of_type(Write) if write.output == "state")
    axes = tuple(loop.axis for loop in compose_walk.nest_of(body[0])[0][1:])
    return body, {"state": State(store, buffer_seed("start", axes))}


@pytest.mark.parametrize(
    "branches",
    [
        "new when i == s + 1 && j < s + 1\n        old when true",
        "new when i == s + 1 && j < i\n        old when true",
        "new when j < i && i == s + 1\n        old when true",
        "new when i == s + 1 && j < s + 1\n        own when i == s + 1\n        old when true",
    ],
)
def test_a_walk_is_read_however_its_choice_is_written(branches: str) -> None:
    """Which cells a step changes is asked of the step, so a branch more that keeps its cells, or a column bounded by
    the row and not by the step, is the same walk: its coefficients and its start are the seed's, and it composes."""
    walk = compose_walk.walk_of(*_launched_step(branches))

    assert (walk.row, walk.first, compose_walk._left_of_diagonal(walk)) == ("i", 1, "j")
    assert walk.total.coefficient.input == "start" and compose_walk._one_value(walk, "j")
    assert len(compose_walk.composition(walk)) == 4


def test_a_step_that_changes_the_row_it_read_before_is_no_walk() -> None:
    """A second branch that stores another row's value changes cells of a second row: no map on one row."""
    assert compose_walk.walk_of(*_launched_step("new when i == s + 1\n        own when i == s\n        old when true")) is None


def test_a_step_under_a_loaded_gate_is_not_told_and_no_guess_is_made() -> None:
    """The gate of an earlier step is another loaded value, so whether that step wrote the row is not known."""
    with pytest.raises(NotTold, match="whether an earlier step changed the cell"):
        compose_walk.walk_of(*_launched_step("new when i == s + 1 && gate < 1.0\n        old when true"))


def _solve_graph(batch: int, rows: int, first: int = 1, past: int = 0) -> Graph:
    """A forward substitution whose state starts from its own matrix ``a``, as a traced row loop leaves it: the rows
    from ``first`` on, but the last ``past``, are defined left of the diagonal from every row above. Every other cell
    keeps what ``a`` holds there, and a row reads those cells as well."""
    body = recurrent(
        f"""
for s in 0..{rows - first - past}:
  for b in 0..{batch}:
    for i in 0..{rows}:
      for j in 0..{rows}:
        for k in 0..s + {first} of {rows}:
          f32 c = load state[s - 1, b, s + {first}, k]
          f32 x = load state[s - 1, b, k, j]
          p = c * x
          acc <- add(acc, p) over k
        f32 own = load state[s - 1, b, s + {first}, j]
        new = acc + own
        f32 old = load state[s - 1, b, i, j]
        v = select:
          new when i == s + {first} && j < s + {first}
          old when true
        state[s, b, i, j] = v
        out[b, i, j] = v
""",
        {"state": "a"},
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (batch, rows, rows), F32), node_id="a")
    out = Tensor("out", (batch, rows, rows), F32)
    graph.add_node(replace(LoopOp(body=body), outputs={"out": out}), ["a"], outputs=(out,), node_id="out")
    graph.inputs, graph.outputs = ["a"], ["out"]
    return graph


def _solve(a: np.ndarray, first: int = 1, past: int = 0) -> np.ndarray:
    """What :func:`_solve_graph` stores, in double precision."""
    state = a.astype(np.float64)
    for i in range(first, a.shape[-1] - past):
        state[..., i, :i] = a[..., i, :i] + (a[..., i, :i, None] * state[..., :i, :i]).sum(-2)
    return state


@pytest.mark.parametrize(("rows", "first", "past"), [(8, 1, 0), (64, 1, 0), (64, 2, 1)])
def test_the_composition_is_exact_where_the_matrix_holds_cells_above_its_diagonal(rows: int, first: int, past: int) -> None:
    """A step reads the rows above at every column, so the cells no step writes count: they hold the matrix itself,
    and nothing in the kernel says they are zero."""
    graph, arrays = _solve_graph(2, rows, first, past), _inputs(2, rows)

    whole, composed = _run(graph, arrays), _run(_composed(graph), arrays)

    want = _solve(arrays["a"], first, past)
    np.testing.assert_allclose(whole, want, rtol=1e-4, atol=1e-5 * np.abs(want).max())
    np.testing.assert_allclose(composed, want, rtol=1e-4, atol=1e-5 * np.abs(want).max())


def test_the_split_matches_the_whole_kernel_on_a_full_matrix_of_sixty_four_rows() -> None:
    """The arm a pin takes, through the cut: the matrix holds numbers on and above its diagonal, as a bench draws them."""
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, arrays = _solve_graph(2, 64, 2, 1), _inputs(2, 64)
    got = []
    for pin in ("", "g61k6"):
        with pinned_knobs({"PLACE": "fuse", **state_pins(graph, {"REDUCE": pin})}):
            cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(_solve_graph(2, 64, 2, 1))
        assert any(_carries(node.op) for node in _kernels(cut)) == (pin == "")
        got.append(_run(cut, arrays))

    np.testing.assert_allclose(got[1], got[0], rtol=1e-4, atol=1e-5 * np.abs(got[0]).max())


@pytest.mark.parametrize("first", [3, 5])
def test_a_row_no_step_defines_passes_nothing_on_as_a_map(first: int) -> None:
    """The rows ahead of the first step keep what they start from, whatever stands above them: their part of a map is
    nothing, while what they start from is not. That holds on a strictly lower matrix too."""
    graph, arrays = _solve_graph(2, 16, first), {"a": np.tril(_inputs(2, 16)["a"], -1)}

    np.testing.assert_allclose(_run(_composed(graph), arrays), _solve(arrays["a"], first), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("rows", [8, 16, 64])
def test_the_composition_is_one_kernel_a_level_and_none_carries_a_state(rows: int) -> None:
    arrays = _inputs(2, rows)

    graph = _composed(_walk_graph(2, rows))

    kernels = _kernels(graph)
    assert len(kernels) == 1 + rows.bit_length() - 1 and not any(_carries(node.op) for node in kernels)
    np.testing.assert_allclose(_run(graph, arrays), _row_loop(arrays["a"]), rtol=1e-4, atol=1e-5)


def test_a_stored_piece_of_a_composed_walk_is_the_piece() -> None:
    """A row stores a piece as Loop IR and the lift takes it back to the same kernel: every load of a piece says its
    type, one of a buffer the composition added too."""
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.golden.restamp import definition  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    with pinned_knobs({"PLACE": "fuse", **state_pins(_walk_graph(3, 8), {"REDUCE": "g7k3"})}):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(_walk_graph(3, 8))
    pieces = [node.op.with_io(cut, node) for node in _kernels(cut)]
    assert len(pieces) == 4
    for piece in pieces:
        assert definition(piece).exact_identity == piece.identity_key(with_io=True), piece.name


def test_a_matrix_and_what_its_rows_start_from_are_two_buffers_where_they_are_two_values() -> None:
    """A row that starts from its own coefficients gives a part's matrix and its start the same numbers, so one
    buffer holds both. A row that starts from another buffer does not: the first kernel stores both, and each level
    but the last composes both."""
    arrays = _inputs(2, 16, ("a", "b"))

    graph = _composed(_walk_graph(2, 16, start="b"))

    assert [len(node.outputs) for node in _kernels(graph)] == [2, 2, 2, 2, 1]
    np.testing.assert_allclose(_run(graph, arrays), _row_loop(arrays["a"], arrays["b"]), rtol=1e-4, atol=1e-5)


def test_a_step_that_writes_its_whole_row_composes_over_every_column() -> None:
    arrays = _inputs(2, 16)

    graph = _composed(_walk_graph(2, 16, whole=True))

    np.testing.assert_allclose(_run(graph, arrays), _row_loop(arrays["a"], whole=True), rtol=1e-4, atol=1e-5)


def test_the_column_is_the_cell_the_coefficient_does_not_read_wherever_the_state_keeps_it() -> None:
    """A step that writes its whole row says nothing of the column by its test, so the column is what the sum does
    with each cell: the one its coefficient does not read. A state stored with its batch behind its matrix composes
    over the same column, not over the cell that stands last."""
    arrays = _inputs(16, 16)
    (node,) = _kernels(_walk_graph(16, 16, whole=True, batch_last=True))
    plain, states = stored_form(node.op.body)
    walk = compose_walk.walk_of(plain, states)
    # The output is stored batch by row by column: the cells of the state are named by it, not by the state's store.
    (out,) = (store for store in plain.iter_of_type(Write) if store.output == "out")
    batch, row, column = (entry.name for entry in out.index)

    assert walk.row == row and compose_walk._column(walk) == column != batch

    graph = _composed(_walk_graph(16, 16, whole=True, batch_last=True))
    np.testing.assert_allclose(_run(graph, arrays), _row_loop(arrays["a"], whole=True), rtol=1e-4, atol=1e-5)


def test_rows_that_do_not_halve_down_to_one_are_refused() -> None:
    with pytest.raises(ValueError, match="do not halve"):
        _composed(_walk_graph(2, 12))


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
m(torch.randn({batch}, {rows}, {rows}) * 0.1)
"""


def _traced(rows: int, batch: str = "3"):
    """The traced row loop as fusion leaves it — one kernel that holds the recurrence with what it starts from and
    what reads it — and the model."""
    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_ROW_LOOP.format(rows=rows, batch=batch))
    return Pipeline.build(LOOP_PASSES).run(graph), module


def _scan(graph, value: str) -> dict[str, str]:
    """``REDUCE`` at the site of the state the traced row loop carries, by its content."""
    return state_pins(graph, {"REDUCE": value}, pins=_coefficients_stored(graph))


_TO_THE_CUT = {"select": ["lift", "cut"]}


def _coefficients_stored(graph) -> dict[str, str]:
    """The pins that make the traced loop the walk the split composes. The lift holds the recurrence as a loop of
    one kernel; cut out with its seed, it is the kernel of its steps, whose step computes its coefficients where it
    reads them; with them stored too, the step reads two buffers."""
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams  # noqa: PLC0415
    from tests.compiler.helpers import launched_walk  # noqa: PLC0415

    node, steps = launched_walk(Pipeline.build(["tile/lift"], select=_TO_THE_CUT["select"][:2]).run(graph))
    stored = {f"PLACE@{node.op.name}/{seam.spelling.partition('@')[2]}": "cut" for seam in cuttable_seams(node.op)}
    return {**steps, **stored}


def _walk(rows: int, batch: str = "3"):
    """The traced row loop through the lift and the cut that stores its coefficients, its steps not split: the
    graph, the kernel that walks the rows, and the model."""
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, module = _traced(rows, batch)
    with pinned_knobs({**_coefficients_stored(graph), **_scan(graph, "")}):
        cut = Pipeline.build(["tile/lift", "tile/cut"], **_TO_THE_CUT).run(graph)
    (node,) = (node for node in cut.nodes.values() if _carries(node.op))
    return cut, node, module


@pytest.mark.parametrize("rows", [8, 16])
def test_a_traced_row_loop_composes_with_no_kernel_that_carries_a_state(rows: int) -> None:
    """The traced loop reads its coefficients from the row of its state it is about to define and seeds the state
    from a buffer. Every row after the first is a step of it. The normal form gives its step one select, the seed
    reading makes it a map on the rows above, and the composition starts from the seed wherever no step writes."""
    import torch  # noqa: PLC0415

    walked, _, module = _walk(rows)

    composed = _composed(walked)

    assert not any(_carries(node.op) for node in _kernels(composed))
    arrays = _inputs(3, rows)
    want = module(torch.from_numpy(arrays["a"].copy())).numpy()
    (out,) = composed.outputs
    np.testing.assert_allclose(_run(composed, arrays, out).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


def test_the_split_fork_offers_a_traced_row_loop_its_steps_composed() -> None:
    """The step is no one matrix on every column, so the probe's split has nothing to offer; the fork offers the
    walk whole beside its steps composed as the rows they wrote, spelled as one step a part to every depth."""
    from emmy.compiler.pipeline import Match  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._split import _affine_state, split_forks  # noqa: PLC0415

    cut, node, _ = _walk(8)
    assert _affine_state(node.op) is None

    undecided = replace(node, op=replace(node.op, split_consumed=False))
    forks = split_forks(Match(graph=cut, root_node_id=node.id, rule=None), undecided)

    scan = f"REDUCE@{node.op.state_routes[0]}"
    assert [fork.knobs for fork in forks] == [{scan: ""}, {scan: "g7k3"}]


@pytest.mark.known_gap(
    "16-g15k4-3",
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): the first and the last step stay written out beside the recurrence, "
        "which has 13 of the 15 steps, so a split into 15 parts is not offered; main offers it"
    ),
)
@pytest.mark.parametrize(("rows", "pin", "batch"), [(8, "g7k3", "3"), (16, "g15k4", "3"), (8, "g7k3", "1, 3, 1")])
def test_the_split_of_a_traced_row_loop_leaves_no_kernel_that_carries_a_state(rows: int, pin: str, batch: str) -> None:
    """A model's matrix has size-one dimensions among its batch (one sequence, one chunk): the pieces index every
    buffer as the walk's own store does."""
    import torch  # noqa: PLC0415

    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, module = _traced(rows, batch)
    with pinned_knobs({**_coefficients_stored(graph), **_scan(graph, pin)}):
        cut = Pipeline.build(["tile/lift", "tile/cut"], **_TO_THE_CUT).run(graph)

    assert not any(_carries(node.op) for node in _kernels(cut))
    shape = (*(int(size) for size in batch.split(",")), rows, rows)
    arrays = {"a": _inputs(int(np.prod(shape[:-2])), rows)["a"].reshape(shape)}
    want = module(torch.from_numpy(arrays["a"].copy())).numpy()
    (out,) = cut.outputs
    np.testing.assert_allclose(_run(cut, arrays, out).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


def test_a_pin_that_names_another_width_of_a_row_walk_is_refused() -> None:
    from emmy.compiler.pipeline import Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _ = _traced(8)
    refused = dict.fromkeys(_scan(graph, ""), "g7k1")  # the state's key, read where the cut takes the value
    with (
        pinned_knobs({**_coefficients_stored(graph), **refused}),
        pytest.raises(ValueError, match="one step a part, to every depth"),
    ):
        Pipeline.build(["tile/lift", "tile/cut"], **_TO_THE_CUT).run(graph)


@requires_cuda
def test_the_composition_matches_the_row_loop_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline import LOWERING_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    arrays = _inputs(4, 32)
    graph = _composed(_walk_graph(4, 32))
    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(LOWERING_PASSES).run(graph), arrays)

    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(arrays["a"].shape), _row_loop(arrays["a"]), rtol=1e-4, atol=1e-5)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chain-written-out): the first and the last step stay written out beside the recurrence, "
        "which has 13 of the 15 steps, so a split into 15 parts is not offered; main offers it"
    ),
)
@requires_cuda
def test_the_split_of_a_traced_row_loop_matches_pytorch_on_the_gpu() -> None:
    """The arm through the whole pipeline: the fork takes it under the pin, its pieces are scheduled and lowered like
    any kernel, and the program computes what the model does."""
    import torch  # noqa: PLC0415

    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline import LOWERING_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, module = _traced(16)
    arrays = _inputs(3, 16)
    with pinned_knobs({"FAST_MATH": False, **_coefficients_stored(graph), **_scan(graph, "g15k4")}):
        result, _ = run_program(Pipeline.build(LOWERING_PASSES).run(graph), arrays)

    want = module(torch.from_numpy(arrays["a"].copy())).numpy()
    (out,) = graph.outputs
    np.testing.assert_allclose(np.asarray(result.outputs[out]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)
