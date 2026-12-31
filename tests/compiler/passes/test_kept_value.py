"""``tile/cut/030_cut`` on a value of a step: the kernel keeps it, computed once a step in a buffer of its own."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import NotSupported, clamped, cut_subroutines, definitions, recurrences
from emmy.compiler.ir.stmt import Call, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ir import loaded_buffers
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._row import lift_kernel, one_step
from emmy.compiler.pipeline.passes.tile._split import split_forks
from emmy.compiler.pipeline.passes.tile._subroutine import _can_keep, arm, cuttable_seams, kept_kernel, kernel_seams
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, requires_cuda

_KEPT = """
import torch, torch.nn as nn
class Kept(nn.Module):
    # four chunks of four rows, the chunk a dimension of its own; a chunk's new values read the state the chunk
    # before left, and both the chunk's output and the state's step read them
    def forward(self, q, k, v, state):
        q, k, v = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8), v.reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            new = v[:, c] - k[:, c] @ state
            outs.append(q[:, c] @ state + (q[:, c] @ k[:, c].transpose(1, 2)) @ new)
            state = state + k[:, c].transpose(1, 2) @ new
        return torch.stack(outs, 1)
m = Kept()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8))
"""
_NAMES = ("q", "k", "v", "state")


def _keeps(tile) -> tuple:
    """The seams of ``tile``'s kernel that keep a value."""
    return tuple(seam for seam in kernel_seams(tile) if "keep" in seam.values)


def _tiles(graph) -> list:
    return [node for node in graph.nodes.values() if isinstance(node.op, TileOp) and node.op.op is not None]


def _walk(graph):
    """The lifted kernel that runs the state's steps."""
    (walk,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph))
    return walk


def _keep(walk) -> dict[str, str]:
    """The pins that keep every value of a step of ``walk``."""
    return {seam.spelling: "keep" for seam in _keeps(walk.op)}


def _owned_by_a_block(tile: TileOp, buffer: str) -> bool:
    """Whether one block of the lifted ``tile`` owns each cell of ``buffer``, which it stores, and every reader of
    that cell: the store names every grid axis of more than one cell as a coordinate of its own, and every load reads
    those coordinates at the same axes."""
    grid = {axis.name for axis in tile.place.free if axis.extent != 1}
    stores = [spec.write for spec in tile.output_specs if spec.write.output == buffer]
    loads = [load for load in loaded_buffers(tile.op) if load.input == buffer]
    for store in stores:
        places = {index.name: at for at, index in enumerate(store.index) if isinstance(index, Var) and index.name in grid}
        if set(places) != grid or any(load.index[at] != Var(name) for load in loads for name, at in places.items()):
            return False
    return bool(stores)


def _held(got, want: torch.Tensor) -> None:
    want = want.double().numpy()
    error = np.asarray(got).reshape(want.shape) - want
    assert float(np.sqrt(np.mean(error**2))) < 1e-4 * float(np.sqrt(np.mean(want**2)))


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_state_steps_over_the_cells_the_loops_around_its_step_loop_do_not_bind() -> None:
    """The batch and the column the step does not mix are loops around the loop the output reads the state back
    along, and every read of the state is at that batch and column. So a round of the two runs the step of its own
    cells alone: both are grid axes every store of the kernel rides, the state's too, and the state's step sweeps the
    cell it mixes. Launched once a step, the kernel shows it: the two are its free axes."""
    step = one_step(_walk(graph_from_code(_KEPT)[0]).op)
    (state,) = step.states
    around = {axis.name for axis in step.place.free}
    assert sorted(axis.extent.as_static() for axis in step.place.free)[0] == 2
    assert len(around) == 2 and around <= {index.name for index in state.write.index if isinstance(index, Var)}
    assert len(state.sweep) == 1 and not around & {axis.name for axis in state.sweep}


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_value_of_a_step_is_a_seam_the_kernel_keeps_and_no_cut_takes() -> None:
    """The new values read the state a step back, so no kernel of their own can compute them ahead of the steps: they
    are no seam of a cut. They are a seam all the same, with one arm: the kernel keeps them."""
    walk = _walk(graph_from_code(_KEPT)[0])
    (seam,) = _keeps(walk.op)
    assert seam.spelling.startswith("PLACE@s_")
    assert seam.spelling not in {cut.spelling for cut in cuttable_seams(walk.op)}


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_the_kernel_that_keeps_a_value_stores_it_once_a_step_ahead_of_what_loads_it() -> None:
    """Kept, the value is computed once a step into a buffer of the kernel's own, and the state's step and the output
    load it. The kernel is a new one with its placement decided, one block owns each cell of the buffer with every
    reader of it, and the term's lowering puts the loop that stores the buffer ahead of the loops that load it: the
    order of the kernel's stores."""
    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs(_keep(_walk(graph))):
        (kept,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph))
    (buffer,) = (tensor.name for tensor in kept.outputs if "__kept_" in tensor.name)
    assert one_step(kept.op) is not None and kept.op.placement_decided and _owned_by_a_block(kept.op, buffer)
    body = kept.op.stored_body
    touched = [stmt for stmt in body.iter() if buffer in (getattr(stmt, "input", None), getattr(stmt, "output", None))]
    stores = [stmt for stmt in touched if isinstance(stmt, Write)]
    assert len(stores) == 1 and touched[0] is stores[0] and len(touched) == 3, "one store, then the output's load and the step's"


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_kernel_that_keeps_a_value_offers_no_split_of_its_state() -> None:
    """A part of the steps is a kernel of its own, which would load the kept value from a buffer it does not store."""
    walk = _walk(graph_from_code(_KEPT)[0])
    (seam,) = _keeps(walk.op)
    loop, _ = kept_kernel(walk.op, {seam.target: "kept"})
    kept = replace(walk, op=replace(lift_loop_op(loop), loop=loop))  # the kernel the lift took, as the lift records it
    assert "g2k" in [value for fork in split_forks(None, walk) for value in fork.knobs.values()]
    assert one_step(kept.op) is not None and split_forks(None, kept) is None


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_keep_pin_that_names_no_value_of_this_kernel_leaves_it_fused() -> None:
    """A seam's key is its content's, so a keep pin that names none of this kernel's values of a step addresses
    another kernel: this one computes its value in each reader, and no buffer is added."""
    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs({"PLACE@s_ffffffffffff": "keep"}):
        (fused,) = _tiles(Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph))
    assert one_step(fused.op) is not None and not any("__kept_" in tensor.name for tensor in fused.outputs)


def test_the_seams_of_a_kernel_write_its_steps_out_once(monkeypatch) -> None:
    """Every seam is read off the kernel with each value of a step computed where it is read. That reading is the whole
    kernel written again, so it is taken for the kernel and not for each seam: once by the memo of the outlined kernel
    and once for its recurrences."""
    from emmy.compiler.pipeline.passes.tile import _subroutine  # noqa: PLC0415

    walk = _walk(graph_from_code(_KEPT)[0])
    _subroutine._outlined.cache_clear()
    written = []
    whole = _subroutine.steps_written_out
    monkeypatch.setattr(_subroutine, "steps_written_out", lambda body: written.append(body) or whole(body))
    assert len(kernel_seams(walk.op)) > 2
    assert len(written) == 2


def test_a_kept_value_matches_eager_on_every_backend(run_graph) -> None:
    graph, _, (module, example, _) = graph_from_code(_KEPT)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)}
    with pinned_knobs(_keep(_walk(graph))):
        (got,) = run_graph(graph, feed).values()
    _held(got, exact)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_barrier_stands_between_the_loop_that_stores_a_kept_value_and_the_loop_that_loads_it() -> None:
    """Spread over a block's threads, one thread stores a column of the kept value and another loads it in the
    state's step. A barrier stands between the two loops, and the pass that drops the barriers that fence no shared
    memory keeps it. The block holds the state in shared memory, so other barriers fence the state's stores."""
    from emmy.compiler.context import Context  # noqa: PLC0415
    from emmy.compiler.ir.kernel.ir import Sync  # noqa: PLC0415
    from emmy.compiler.ir.stmt import Load  # noqa: PLC0415
    from tests.compiler.helpers import statements  # noqa: PLC0415

    graph = graph_from_code(_KEPT)[0]
    with pinned_knobs({**_keep(_walk(graph)), "WORK": "t32", "FAST_MATH": "off"}):
        _, kernels = compile_with_kernels(graph, ctx=Context.from_target((12, 0)))

    def mark(stmt) -> str:
        if isinstance(stmt, Sync):
            return "sync"
        if isinstance(stmt, Write) and "__kept_" in stmt.output:
            return "store"
        return "load" if isinstance(stmt, Load) and "__kept_" in stmt.input else ""

    marks = [found for stmt in statements(kernels) if (found := mark(stmt))]
    store, load = marks.index("store"), marks.index("load")
    assert marks.count("store") == 1 and store < load, "one store, ahead of every load"
    assert "sync" in marks[store:load], "the state's step loads what every thread stored"


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("work", ["", "t32"])
def test_a_kept_value_matches_eager_on_the_gpu(work: str) -> None:
    """One thread to a cell, and spread over a block's threads, where the barrier is what makes it right."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    graph, _, (module, example, _) = graph_from_code(_KEPT)
    with pinned_knobs({"PLACE": "fuse", **_keep(_walk(graph)), "FAST_MATH": "off", **({"WORK": work} if work else {})}):
        compiled, kernels = compile_with_kernels(graph)
    assert len(kernels) == 1
    result, _ = CudaBackend().run(compiled, input_data={name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)})
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    (got,) = result.outputs.values()
    _held(got, exact)


_TWO_KEPT = """
import torch, torch.nn as nn
class TwoKept(nn.Module):
    # two states, each as _KEPT's, one output that reads both: one kernel with a value of each state's step
    def forward(self, q, k, v, s, t):
        q, k, v = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8), v.reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            new = v[:, c] - k[:, c] @ s
            other = q[:, c] - v[:, c] @ t
            outs.append(q[:, c] @ s + (q[:, c] @ k[:, c].transpose(1, 2)) @ new + k[:, c] @ t + (k[:, c] @ v[:, c].transpose(1, 2)) @ other)
            s = s + k[:, c].transpose(1, 2) @ new
            t = t + v[:, c].transpose(1, 2) @ other
        return torch.stack(outs, 1)
m = TwoKept()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8), torch.randn(2, 8, 8))
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_recorded_keep_of_several_values_is_one_decision() -> None:
    """A measured route that keeps several values of one kernel is one decision: the ballot holds an arm per value,
    and the row is read as the arm that keeps them all, built for it."""
    from importlib import import_module

    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import Match, Rule
    from emmy.compiler.pipeline.pipeline import ForkPoint
    from emmy.compiler.pipeline.search.pins import spelled_arm

    ctx = Context.from_target((12, 0))
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph_from_code(_TWO_KEPT)[0], ctx=ctx, db=None)
    for tile in _tiles(lifted):
        tile.op = tile.op.with_io(lifted, tile)
    node = max(_tiles(lifted), key=lambda tile: len(_keeps(tile.op)))
    keeps = _keeps(node.op)
    assert len(keeps) >= 2, [seam.spelling for seam in keeps]
    row = {seam.spelling: "keep" for seam in keeps[:2]}
    match = Match(graph=lifted, root_node_id=node.id, rule=Rule(name="test", pattern=[]))
    options = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut").rewrite(match, node, ctx)
    assert row not in [dict(option.knobs) for option in options]
    built, knobs = spelled_arm(ForkPoint(match=match, options=options, root_op=node.op, ctx=ctx), row)
    assert knobs == row
    (kept,) = _tiles(built.expand()[0])
    assert kept.op.placement_decided and sum("__kept_" in tensor.name for tensor in kept.outputs) == 2


def test_two_recurrences_of_one_content_over_other_buffers_run_in_one_kernel(run_graph) -> None:
    """Two states that step alike over other buffers are two recurrences of one content, so of one name. The kernel
    that runs both stores each in a state of its own, and the lift reads both back: before, the two states took one
    buffer, and the lift failed reading two stores of it."""
    graph, _, (module, example, _) = graph_from_code(_TWO_KEPT)
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(("q", "k", "v", "s", "t"), example, strict=True)}
    (got,) = run_graph(graph, feed).values()
    _held(got, exact)


_WALK = """\
sub start(i in 0..4) -> z:
  {seed}
sub gain(t in 0..3, i in 0..4) -> u:
  x = load a[t, i]
  back = recur(t - 1, i)
  u = x * back
sub walk(t in 0..3, i in 0..4) -> s seed start[]:
  u = call gain[a](t, i)
  b = load b[t, i]
  s = u + b
for t in 0..3:
  for i in 0..4:
    u = call gain[a](t, i) recur walk[a, b]
{reads}
"""
#: The kernel stores the state's steps and the value of a step beside them.
_BOTH = "    s = call walk[a, b](t, i)\n    o = s + u\n    out[t, i] = o"


def _hand_walk(seed: str, reads: str):
    """The lifted kernel of a walk written by hand, and its value of a step ``gain``: the state starts from ``seed``,
    ``gain`` reads it a step back, and the statements ``reads`` store what the kernel stores."""
    graph = Graph()
    for name in ("a", "b"):
        graph.add_node(InputOp(), [], Tensor(name, (3, 4)), node_id=name)
    graph.add_node(LoopOp(body=parse_body(_WALK.format(seed=seed, reads=reads))), ["a", "b"], Tensor("out", (3, 4)), node_id="out")
    graph.inputs, graph.outputs = ["a", "b"], ["out"]
    walk = _walk(graph)
    (gain,) = [target for target in definitions(walk.op.loop.body) if target.open]
    return walk, gain


def test_a_value_of_a_step_no_type_says_is_not_kept() -> None:
    """A kept value is stored in a buffer of its type, here the type of the state it reads. A state whose seed says no
    type has none, so the value is no seam: the kernel that would keep it says no type says what it holds."""
    walk, _ = _hand_walk("let f32 z = 0.0", _BOTH)
    assert _keeps(walk.op), "typed, the value is kept"
    walk, gain = _hand_walk("let z = i", _BOTH)
    assert not _keeps(walk.op)
    with pytest.raises(ValueError, match="no type says what the kept value"):
        kept_kernel(walk.op, {gain: "kept"})


@pytest.mark.parametrize("reads", ["    out[t, i] = u", _BOTH], ids=["through it alone", "beside it"])
def test_a_kept_value_of_a_step_holds_what_the_step_computes(reads: str) -> None:
    """Kept, a value of a step is stored once a step, behind the step before and ahead of its own, whether the kernel
    reads the state through that value alone or beside it."""
    pytest.importorskip("cppyy")
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp

    walk, gain = _hand_walk("let f32 z = 0.5", reads)
    assert _keeps(walk.op)
    loop, _ = kept_kernel(walk.op, {gain: "kept"})
    a, b = np.random.default_rng(0).uniform(0.1, 1.0, size=(2, 3, 4)).astype(np.float32)
    state, gains, states = np.full(4, 0.5), [], []
    for t in range(3):
        gains.append(a[t] * state)
        state = gains[-1] + b[t]
        states.append(state)
    got = dict(zip(loop.outputs, execute_loop_op_cpp(loop, {"a": a, "b": b}, dict.fromkeys(loop.outputs, (3, 4))), strict=True))
    np.testing.assert_allclose(got["kept"], gains, rtol=1e-5)
    np.testing.assert_allclose(got["out"], np.add(gains, states) if reads is _BOTH else gains, rtol=1e-5)


#: A state whose step reads rows 0, 1 and 5 of each block of six rows of a weight, each against the state a step
#: back, and an output that reads the same three sums: one value of a step over the six rows of a block.
_THREE_OF_SIX = """\
sub S(c in 0..3, j in 0..4) -> s seed 0.0:
  for k in 0..4:
    back = recur(c - 1, k)
    w0 = load W[6 * c, k]
    p0 = back * w0
    a0 <- add(a0, p0) over k
    w1 = load W[6 * c + 1, k]
    p1 = back * w1
    a1 <- add(a1, p1) over k
    w5 = load W[6 * c + 5, k]
    p5 = back * w5
    a5 <- add(a5, p5) over k
  x = load X[c, j]
  t = a0 * a1
  u = t * a5
  s = u + x
for c in 0..3:
  for i in 0..4:
    for k in 0..4:
      st = call S[W, X](c - 1, k)
      w0 = load W[6 * c, k]
      p0 = st * w0
      a0 <- add(a0, p0) over k
      w1 = load W[6 * c + 1, k]
      p1 = st * w1
      a1 <- add(a1, p1) over k
      w5 = load W[6 * c + 5, k]
      p5 = st * w5
      a5 <- add(a5, p5) over k
    q = load Q[c, i]
    t = a0 + a1
    u = t + a5
    o = u * q
    out[c, i] = o
"""


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, no-keep): kernel_seams offers no `keep` for a value of a hand-written recurrence's "
        "step, so the kernel computes it in each reader; main keeps it in a buffer"
    ),
)
def test_a_kept_value_is_stored_over_its_box_inside_its_buffers() -> None:
    """The value of a step is over the six rows of a block, and its calls read three of them. The kernel that keeps it
    stores all six, every row it loads a row of the weight, and it computes the kernel."""
    pytest.importorskip("cppyy")
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
    from tests.compiler.passes.test_cut_forks import _rows_loaded

    shapes = {"W": (18, 4), "X": (3, 4), "Q": (3, 4)}
    graph = Graph()
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    graph.add_node(LoopOp(body=parse_body(_THREE_OF_SIX)), list(shapes), Tensor("out", (3, 4)), node_id="out")
    graph.inputs, graph.outputs = list(shapes), ["out"]
    walk = _walk(graph)
    # The sum of the three is a value of the step too: the columns repeat it in the kernel's one loop, so it is a
    # subroutine of its own, over the step alone.
    (seam,) = (seam for seam in _keeps(walk.op) if len(seam.target.axes) == 2)
    assert [axis.extent.as_static() for axis in seam.target.axes] == [3, 6]
    loop, (tensor,) = kept_kernel(walk.op, {seam.target: "kept"})
    assert {6 * c + row for c in range(3) for row in (0, 1, 5)} <= _rows_loaded(loop.body, "W") <= set(range(18))
    data = {name: np.random.default_rng(0).uniform(0.1, 1.0, size=shape).astype(np.float32) for name, shape in shapes.items()}
    want = execute_loop_op_cpp(walk.op.loop, data, {"out": (3, 4)})
    stored = {"out": (3, 4), tensor.name: tuple(dim.as_static() for dim in tensor.shape)}
    got = dict(zip(loop.outputs, execute_loop_op_cpp(loop, data, stored), strict=True))
    np.testing.assert_allclose(got["out"], want, rtol=1e-5)


#: A value of a step over two rows of two, called at the quotient and the remainder of a cell of three: no call is at
#: the last of its four cells, where it reads row 3 of a weight of three rows and the state at a fourth cell of three.
_PAST_THE_CELLS = """\
sub start(i in 0..3) -> z:
  let f32 z = 0.0
sub gain(t in 0..3, q in 0..2, r in 0..2) -> u:
  x = load a[2 * q + r, t]
  back = recur(t - 1, 2 * q + r)
  u = x * back
sub walk(t in 0..3, i in 0..3) -> s seed start[]:
  u = call gain[a](t, i / 2, i % 2)
  b = load b[t, i]
  s = u + b
for t in 0..3:
  for i in 0..3:
    s = call walk[a, b](t, i)
    u = call gain[a](t, i / 2, i % 2) recur walk[a, b]
    o = s + u
    out[t, i] = o
"""


def test_a_kept_value_of_a_step_reads_inside_its_buffer_and_its_state_at_the_cell_no_call_reads() -> None:
    """Kept, a value of a step is stored over its box once a step. At the cell no call is at, its load of the weight
    is clamped into the weight's rows and its read of the state a step back into the state's cells, and the kernel
    that keeps it computes the kernel."""
    pytest.importorskip("cppyy")
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
    from tests.compiler.passes.test_cut_forks import _each_statement, _rows_loaded

    body = parse_body(_PAST_THE_CELLS)
    (gain,) = [target for target in definitions(body) if target.open]
    pieces, rest = cut_subroutines(body, {gain: "kept"})
    assert not pieces
    shapes = {"a": (3, 3), "b": (3, 3), "kept": (3, 2, 2)}
    kept = clamped(rest, {name: tuple(Literal(extent, "int") for extent in held) for name, held in shapes.items()}, ("kept",))
    assert _rows_loaded(kept, "a") == {0, 1, 2}
    states = {int(stmt.args[1].eval(at)) for stmt, at in _each_statement(kept) if isinstance(stmt, Call) and stmt.target.seed is not None}
    assert states == {0, 1, 2}
    data = {name: np.random.default_rng(0).uniform(0.1, 1.0, size=(3, 3)).astype(np.float32) for name in ("a", "b")}
    want = execute_loop_op_cpp(LoopOp(body=body), data, {"out": (3, 3)})
    loop = LoopOp(body=kept)
    got = dict(zip(loop.outputs, execute_loop_op_cpp(loop, data, {"out": (3, 3), "kept": (3, 2, 2)}), strict=True))
    np.testing.assert_allclose(got["out"], want, rtol=1e-5)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_one_list_holds_every_seam_a_kernel_offers_with_its_values() -> None:
    """``kernel_seams`` is the one list of a kernel's seams: every key the cut pass offers an arm of one seam at is in
    it, with the value that arm takes, a kept value's ``keep`` beside the cuts."""
    from importlib import import_module

    from emmy.compiler.context import Context
    from emmy.compiler.pipeline import Match, Rule

    ctx = Context.from_target((12, 0))
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph_from_code(_KEPT)[0], ctx=ctx, db=None)
    (node,) = _tiles(lifted)
    node.op = node.op.with_io(lifted, node)
    listed = {seam.spelling: seam.values for seam in kernel_seams(node.op)}
    options = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut").rewrite(
        Match(graph=lifted, root_node_id=node.id, rule=Rule(name="test", pattern=[])), node, ctx
    )
    single = [dict(option.knobs) for option in options if len(option.knobs) == 1 and "PLACE" not in option.knobs]
    assert single and all(value in listed[key] for knobs in single for key, value in knobs.items()), (listed, single)
    assert "keep" in {value for values in listed.values() for value in values}


def _kept_and_owned(tile: TileOp, target) -> bool:
    """Whether the kernel that keeps ``target`` is one the lift holds, with one block owning each cell of the kept
    buffer with every reader of it: the kept kernel built and lifted."""
    try:
        loop, (tensor,) = kept_kernel(tile, {target: "kept"})
        kept = lift_kernel(loop)
    except (ValueError, NotSupported):
        return False
    return kept is not None and _owned_by_a_block(kept, tensor.name)


def _lifted(graph) -> list[TileOp]:
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph)
    return [node.op.with_io(lifted, node) for node in _tiles(lifted)]


@pytest.mark.known_gap(
    "two kept",
    raises=AssertionError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
@pytest.mark.parametrize(
    "kernels",
    [
        lambda: _lifted(graph_from_code(_KEPT)[0]),
        lambda: _lifted(graph_from_code(_TWO_KEPT)[0]),
        lambda: [_hand_walk("let f32 z = 0.5", _BOTH)[0].op],
        lambda: [_hand_walk("let f32 z = 0.5", "    out[t, i] = u")[0].op],
        lambda: [_hand_walk("let z = i", _BOTH)[0].op],
    ],
    ids=["kept", "two kept", "beside the state", "through it alone", "untyped"],
)
def test_where_a_value_can_be_kept_is_read_off_the_kernel_as_building_the_kept_kernel_finds(kernels) -> None:
    """Whether a kernel can keep a value is read off its body, not tried: a type for the buffer, one loop to store a
    value of a step in, and one block owning each cell with its readers. Building and lifting the kept kernel answers
    the same for every value of the kernel that is no recurrence."""
    checked = 0
    for tile in kernels():
        for target in definitions(tile.loop.body):
            if target.seed is None:
                assert _can_keep(tile, target, {}) == _kept_and_owned(tile, target), target.name
                checked += 1
    assert checked


def _mixed(walk) -> dict[str, str]:
    """A decision that cuts one seam of ``walk`` and keeps a value of it: the cut that leaves the value as it is."""
    seams = kernel_seams(walk.op)
    keep = next(seam.spelling for seam in seams if "keep" in seam.values)
    for seam in (seam for seam in seams if "cut" in seam.values):
        built = arm(walk, {seam.spelling: "cut", keep: "keep"})
        if built is None:
            continue  # the cut value reads the kept one: no decision
        try:
            built.expand()
        except ValueError:
            continue
        return {seam.spelling: "cut", keep: "keep"}
    raise AssertionError("no cut leaves the kept value as it is")


@pytest.mark.xfail(
    strict=True,
    raises=StopIteration,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_one_decision_cuts_a_seam_and_keeps_a_value_beside_it(run_graph) -> None:
    """A decision may cut and keep: the seam is cut, and the piece that holds the kept value stores it, its
    placement decided. A cut of what the value reads changes the value, so that decision is none the kernel takes."""
    graph, _, (module, example, _) = graph_from_code(_KEPT)
    walk = _walk(graph)
    decision = _mixed(walk)
    pieces = _tiles(arm(walk, decision).expand()[0])
    assert len(pieces) == 2 and [piece.op.placement_decided for piece in pieces].count(True) == 1
    assert sum("__kept_" in tensor.name for piece in pieces for tensor in piece.outputs) == 1
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip(_NAMES, example, strict=True)}
    with pinned_knobs(decision):
        (got,) = run_graph(graph, feed).values()
    _held(got, exact)


_PROJECTED = """
import torch, torch.nn as nn
class Projected(nn.Module):
    # the chunk's new values read a projection of v, and so does the chunk's output; the last state is an output
    def forward(self, q, k, v, state, w):
        q, k = q.reshape(2, 4, 4, 8), k.reshape(2, 4, 4, 8)
        v = (v @ w).reshape(2, 4, 4, 8)
        outs = []
        for c in range(4):
            new = v[:, c] - k[:, c] @ state
            outs.append(q[:, c] @ state + (q[:, c] @ k[:, c].transpose(1, 2)) @ new)
            state = state + k[:, c].transpose(1, 2) @ new
        return torch.stack(outs, 1), state
m = Projected()
m(torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 16, 8) * 0.3, torch.randn(2, 8, 8),
  torch.randn(8, 8) * 0.3)
"""


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, chunks-copied): the outputs of the chunks are stacked, and each chunk's is written out "
        "apart under a test on the chunk, so no one loop reads the state and a value of a step to keep is not "
        "offered; main offers it"
    ),
)
def test_a_decision_cuts_a_value_the_value_it_keeps_reads(run_graph) -> None:
    """The kernel keeps its values first and is cut after: a value a kept value reads is still a seam of the kernel
    that keeps it, so the decision cuts it into a piece of its own, and the rest keeps the value."""
    graph, _, (module, example, _) = graph_from_code(_PROJECTED)
    walk = _walk(graph)
    seams = kernel_seams(walk.op)
    keep = {seam.spelling: "keep" for seam in seams if "keep" in seam.values}
    (projection,) = (
        seam
        for seam in seams
        if "cut" in seam.values and seam.target.seed is None and "w" in seam.target.buffers and not recurrences(seam.target.body)
    )
    decision = {projection.spelling: "cut", **keep}
    pieces = _tiles(arm(walk, decision).expand()[0])
    assert len(pieces) == 2 and [piece.op.placement_decided for piece in pieces].count(True) == 1
    with torch.no_grad():
        exact = module.double()(*(tensor.double() for tensor in example))
    feed = {name: tensor.numpy() for name, tensor in zip((*_NAMES, "w"), example, strict=True)}
    with pinned_knobs(decision):
        got = run_graph(graph, feed).values()
    for value, want in zip(got, exact, strict=True):
        _held(value, want)
