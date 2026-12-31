"""A carried state's split across the sequence — the cross-CTA fork of a recurrence.

A step affine in its state composes as an affine map, so the sequence splits into parts: a probe
walks every part from two known seeds to read its map, a prefix carries the state across the parts,
and the walk itself runs every part from the state it starts from. The three are kernels lifted
from Loop IR like the walk, so each decides its own row; the numerics are checked against the
sequential walk, off-GPU through the Loop IR runner and on a card through the CUDA pipeline.
"""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import carries_partition
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._row import one_step
from emmy.compiler.pipeline.passes.tile._split import _affine_state, split_forks
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import host_kernel, launched, recurrent, requires_cuda, state_pins
from tests.compiler.ir.test_carried_state import N, _graph, _inputs, _reference, _step, _text

STEPS = 8


def _run(graph, batch: int | None = None, shared: bool = True) -> dict[str, np.ndarray]:
    """Every kernel of ``graph`` as Loop IR, in order, over the fixture's inputs."""
    arrays = _inputs(batch=batch, steps=STEPS, shared=shared)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, TileOp):
            loop = host_kernel(node)
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(loop, arrays, shapes)
            arrays.update(zip(loop.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    return arrays


def _affine(tile: TileOp):
    """The affine reading of ``tile``'s step in the one state it carries, read off the kernel launched once a step."""
    step = one_step(tile)
    found = None if step is None else _affine_state(step)
    return None if found is None else found[1]


def _walks(tile: TileOp) -> bool:
    """Whether ``tile`` runs the steps of a state: a buffer of its own holds them."""
    return bool(tile.own_buffers)


def _slots(node) -> int:
    """The slots of the one buffer of its own ``node`` keeps a state in: the seed's, then one a step."""
    (port,) = node.outputs[1:]
    return port.shape[0].as_static()


def _cut(graph, pins: dict) -> object:
    with pinned_knobs(pins):
        return Pipeline.build(["tile/lift", "tile/cut"], select=["lift", "cut"]).run(graph)


def test_a_stored_carried_kernel_relifts_with_one_state_port() -> None:
    """A golden stores the lifted node's state port beside its public output. Replaying that
    body must reuse the port, preserving the kernel's identity and output interface."""
    from emmy.compiler.pipeline.search.golden.restamp import definition  # noqa: PLC0415

    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph(steps=STEPS))
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    stored = definition(node.op.with_io(lifted, node))
    replayed = Pipeline.build(["tile/lift"], select=["lift"]).run(stored.program({}))
    (fresh,) = (n for n in replayed.nodes.values() if isinstance(n.op, TileOp))
    assert len(fresh.outputs) == len(node.outputs) == 2
    assert fresh.op.with_io(replayed, fresh).identity_key(with_io=True) == stored.exact_identity


def test_an_unscheduled_walk_runs_its_steps_in_one_launch() -> None:
    """With no schedule, the walk lowers as the lift holds it: one launch that runs every step itself, the state in
    a buffer of the kernel's own, the port a classic schedule keeps it in too."""
    from emmy.compiler.ir.cuda import CudaOp  # noqa: PLC0415

    graph = Pipeline.build(["tile/lift", "lowering/materialize", "lowering/kernel", "lowering/cuda"]).run(_graph(steps=STEPS))
    (node,) = (node for node in graph.nodes.values() if isinstance(node.op, CudaOp))
    op = node.op
    assert not op.serial and len(op.own_buffers) == 1 and op.own_buffers[0] in {tensor.name for tensor in node.outputs}
    # The kernel takes no local memory.
    assert ".local" not in op.kernel_source


def test_the_walk_is_offered_its_split_and_declines_it_by_default() -> None:
    """The unsplit walk beside one arm per width the step count divides into and, at one step a part,
    one per pairwise composition of the maps, the row spelled on the carrying site; a step that squares
    its state is not affine and offers nothing."""
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph(steps=STEPS))
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    from emmy.compiler.pipeline import Match  # noqa: PLC0415

    forks = split_forks(Match(graph=lifted, root_node_id=node.id, rule=None), node)
    offered = ("", "g2k", "g4k", "g8k", "g8k1", "g8k2", "g8k3")  # the catalog's widths, then one step a part to every depth
    scan = f"REDUCE@{node.op.state_routes[0]}"  # the carrying site, by the state's content
    assert [fork.knobs for fork in forks] == [{scan: v} for v in offered]
    # A measured row and a stored decision reach the arm of their own depth, not the first of their width.
    from types import SimpleNamespace  # noqa: PLC0415

    from emmy.compiler.pipeline.search.pins import spelled_arm  # noqa: PLC0415

    fork = SimpleNamespace(leaves=lambda: iter(forks))
    assert [spelled_arm(fork, {scan: v})[1] for v in offered] == [fork.knobs for fork in forks]

    squared = recurrent(_text("c, i, j", steps=STEPS).replace("multiply(own, decay)", "multiply(own, own)"), {"S": 0.0})
    graph = _graph(steps=STEPS)
    graph.nodes["out"].op = LoopOp(body=squared)
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    match = Match(graph=lifted, root_node_id=node.id, rule=None)
    assert _affine(node.op) is None and split_forks(match, node) is None
    # A pin that asks for a split the step does not allow is refused with the reason, never passed over.
    with pinned_knobs({"REDUCE": "g2k"}), pytest.raises(ValueError, match="REDUCE=g2k: the step is no affine map"):
        split_forks(match, node)


def test_a_coefficient_that_varies_with_the_kept_cell_offers_no_split() -> None:
    """``S ← S·d[c, j] + W·S + U`` is affine, but a different matrix acts on every column: the
    probe's packed identity would read column ``k`` of the ``k``-th map and the prefix apply it
    to every column, so the step is not read as affine and offers nothing."""
    from emmy.compiler.graph import Graph, Tensor  # noqa: PLC0415
    from emmy.compiler.ir.base import InputOp  # noqa: PLC0415
    from emmy.compiler.pipeline import Match  # noqa: PLC0415

    text = _text("c, i, j", steps=STEPS)
    indent = " " * (len(text.split("kept =")[0]) - len(text.split("kept =")[0].rstrip(" ")))
    per_column = recurrent(text.replace("kept = multiply(own, decay)", f"dj = load D2[c, j]\n{indent}kept = multiply(own, dj)"), {"S": 0.0})
    graph = Graph()
    for name, shape in (("D", (STEPS,)), ("W", (N, N)), ("U", (STEPS, N, N)), ("D2", (STEPS, N))):
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(LoopOp(body=per_column), ["D", "W", "U", "D2"], Tensor("out", (STEPS, N, N), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["D", "W", "U", "D2"], ["out"]
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    assert _affine(node.op) is None and split_forks(Match(graph=lifted, root_node_id=node.id, rule=None), node) is None


def test_a_walk_under_an_outer_loop_splits_with_that_coordinate_a_cell() -> None:
    """A free loop outside the carrying one runs one recurrence per trip, so its coordinate is a cell of the state
    like any other: the walk splits, and its parts reproduce every row's sequential walk. Each row of the batch has
    a map of its own, so the step says which cell the probe packs along: the one the map does not read."""
    from tests.compiler.ir.test_carried_state import _batched_graph  # noqa: PLC0415

    graph = _cut(_batched_graph(steps=STEPS, shared=False), {"REDUCE": "g2k"})
    tiles = {node.id: node.op for node in graph.nodes.values() if isinstance(node.op, TileOp)}
    assert sorted(tiles) == ["out", "out__probe", "out__probe_seed", "out__start"]

    arrays = _run(graph, batch=2, shared=False)
    np.testing.assert_allclose(arrays["out"], _reference(arrays), rtol=1e-4, atol=1e-5)


def test_a_step_that_treats_two_cells_of_its_state_alike_names_no_row_and_offers_no_split() -> None:
    """One map shared by every row of a batch reads neither the batch nor the column, so the step does not say which
    of the two is the row of its state's matrix. Nothing reads that off where a cell stands: the step is not read as
    affine, the split is not offered and register fragments do not hold the state."""
    from emmy.compiler.pipeline import Match  # noqa: PLC0415
    from tests.compiler.ir.test_carried_state import _batched_graph  # noqa: PLC0415

    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_batched_graph(steps=STEPS))
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    step = one_step(node.op)
    roles = step.state_roles
    assert len(roles.mixed) == 1 and len(roles.rows) == 2 and not roles.batch
    assert _affine(node.op) is None and split_forks(Match(graph=lifted, root_node_id=node.id, rule=None), node) is None
    assert step.resident_state is None


@pytest.mark.parametrize("parts", [2, 4])
def test_the_split_parts_match_the_sequential_walk(parts: int) -> None:
    """Pinned, the split mints the probe, the prefix and the walk; run as Loop IR they reproduce
    the sequential walk. The walk runs the steps of one part, its state a buffer of its own, and its step axis
    carries the partition receipt."""
    graph = _cut(_graph(steps=STEPS), {"REDUCE": f"g{parts}k"})
    tiles = {node.id: node.op for node in graph.nodes.values() if isinstance(node.op, TileOp)}
    assert sorted(tiles) == ["out", "out__probe", "out__probe_seed", "out__start"]
    assert carries_partition(tiles["out"]) and _slots(graph.nodes["out"]) == STEPS // parts + 1
    assert _walks(tiles["out__probe"]) and _walks(tiles["out__start"]) and not _walks(tiles["out__probe_seed"])

    arrays = _run(graph)
    np.testing.assert_allclose(arrays["out"], _reference(arrays), rtol=1e-4, atol=1e-5)


def _scan(graph, value: str, pins: dict | None = None) -> dict[str, str]:
    """``REDUCE`` at the carrying site of ``graph``'s state, by its content: a bare pin would reach the product
    pieces too."""
    return state_pins(graph, {"REDUCE": value}, pins=pins)


def _launched(fused) -> dict[str, str]:
    """The pins that cut each recurrence of ``fused``'s one kernel out, into the kernel of its own steps: the
    kernel that can be launched once a step, which the split takes."""
    return launched(Pipeline.build(["tile/lift"], select=["lift"]).run(fused))[1]


def test_a_piece_of_a_split_walk_keeps_every_cell_a_grid_axis() -> None:
    """A split rebuilds its pieces from the walk's body and lifts them. The delta rule's contraction reads the
    state's row and not its column, and a body that opens the contraction's loop outside the column's lifts to a
    piece with the column a loop inside the kernel, where a stored row of the piece then tiles another axis. The
    walk's body opens its cells in grid order, so the piece that stores the output has every coordinate of the
    store for a grid axis."""
    from tests.compiler.passes import test_resident_state as delta  # noqa: PLC0415

    graph = _cut(delta._graph(32), _scan(delta._graph(32), f"g{delta._STEPS}k"))
    walk = next(node.op for node in graph.nodes.values() if node.id == "out")
    (store,) = walk.output_specs
    free = {axis.name for axis in walk.place.free}
    assert not _walks(walk) and all(isinstance(entry, Var) and entry.name in free for entry in store.write.index)


@pytest.mark.parametrize("pin", ["g2k1", "g4k1", "g4k2", "g8k1", "g8k3"])
def test_the_parts_maps_compose_pairwise_and_match_the_sequential_walk(pin: str) -> None:
    """``g<n>k<p>`` composes the parts' maps pairwise ``p`` times: a matrix and an offset kernel per
    composition, each a reduction over the column the two maps meet at, and a fill-in per composition
    that gives the parts below their starts. The walk stores what it stored. The products carry no
    state, so each is a kernel with a fork and a row of its own."""
    parts, pairs = int(pin[1]), int(pin[-1])
    # The products unsplit: the runner takes no atomic store. And uncut: a prior may cut a fill-in, which is its
    # own decision and not what this test lists.
    graph = _cut(_graph(steps=STEPS), {**_scan(_graph(steps=STEPS), pin), "REDUCE": "", "PLACE": "fuse"})
    tiles = {node.id: node.op for node in graph.nodes.values() if isinstance(node.op, TileOp)}
    # One step a part reads the step's maps off the step; longer parts walk a probe.
    read = ["out__map0", "out__offset0"] if parts == STEPS else ["out__probe", "out__probe_seed"]
    composed = [f"out__{kind}{level}" for level in range(1, pairs + 1) for kind in ("map", "offset", "start")]
    assert sorted(tiles) == sorted(["out", "out__start", *read, *composed])
    carrying = {name for name, tile in tiles.items() if _walks(tile)}
    left = -(-parts // 2**pairs)
    # One step a part carries nothing in the probe's place or the walk's; one map left applies to the seed.
    walked = {*(["out", "out__probe"] if parts < STEPS else []), *([f"out__start{pairs}"] if left > 1 else [])}
    assert carrying == walked
    if left > 1:
        assert _slots(graph.nodes[f"out__start{pairs}"]) == left + 1

    arrays = _run(graph)
    np.testing.assert_allclose(arrays["out"], _reference(arrays), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("pin", ["g2k", "g4k1", "g8k3"])
def test_a_stored_piece_of_a_split_walk_is_the_piece(pin: str) -> None:
    """A row stores a piece as Loop IR and the lift takes it back: to the same kernel, so what is measured on the piece
    is found again. Every load of a piece says its type, one of a buffer the split added too."""
    from emmy.compiler.pipeline.search.golden.restamp import definition  # noqa: PLC0415

    graph = _cut(_graph(steps=STEPS), {**_scan(_graph(steps=STEPS), pin), "PLACE": "fuse"})
    pieces = [node.op.with_io(graph, node) for node in graph.nodes.values() if isinstance(node.op, TileOp)]
    assert len(pieces) > 1
    for piece in pieces:
        assert definition(piece).exact_identity == piece.identity_key(with_io=True), piece.name


def test_a_pairwise_pin_names_a_carried_state_and_a_depth_its_parts_have() -> None:
    """A reduction's parts combine through its own ⊕, so the digit means nothing there; and four
    parts are one map after two compositions."""
    with pytest.raises(ValueError, match="one map after 2 compositions"):
        _cut(_graph(steps=STEPS), _scan(_graph(steps=STEPS), "g4k3"))
    with pytest.raises(ValueError, match="only the parts of a carried state compose pairwise"):
        _cut(_graph(steps=STEPS), {"REDUCE": "g4k1"})


_INVERSE = """
import torch, torch.nn as nn
class Inverse(nn.Module):
    # The inverse of a unit lower triangular matrix a row a step, the system read from its own tensor: the
    # step is the state plus one row of the system times the state, which is affine in the state.
    def forward(self, a):
        low = a.tril(-1)
        eye = torch.eye({n})
        a = low
        for i in range(1, {n}):
            a = a + eye[i].unsqueeze(-1) * (low[..., i:i+1, :] @ a)
        return a + eye
m = Inverse()
m(torch.randn(2, {n}, {n}) * 0.1)
"""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the split of its steps is not offered; main offers it"
    ),
)
@pytest.mark.parametrize("pin", ["", "g2k", "g6k", "g6k1", "g6k2", "g6k3"])
def test_the_row_substitution_composes_to_its_last_state_and_matches_eager(pin: str) -> None:
    """The substitution stores its state alone, each step over the last one's, so parts running side by
    side would race on it: the split ends at the prefix, which stores the final state, and mints no walk.
    Six steps compose as three maps, then two with the odd one passed through, then one."""
    import torch  # noqa: PLC0415

    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES  # noqa: PLC0415
    from tests.compiler.passes.test_roll_recurrence import _run as run_loops  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_INVERSE.format(n=8))
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    with pinned_knobs({**_launched(fused), **(_scan(fused, pin, _launched(fused)) if pin else {})}):
        graph = Pipeline.build(["tile/lift", "tile/cut"], select=["lift", "cut"]).run(fused)
    carrying = [node.op for node in graph.nodes.values() if isinstance(node.op, TileOp) and _walks(node.op)]
    # Two parts walk a probe and a prefix; six read their maps off the step, and one map left carries nothing.
    assert len(carrying) == {"": 1, "g2k": 2, "g6k3": 0}.get(pin, 1), "no walk: the prefix stores the last state"
    assert sum("__map" in node.id for node in graph.nodes.values()) == (int(pin[3:] or 0) + 1 if pin.startswith("g6") else 0)

    arrays = run_loops(graph)
    (out,) = graph.outputs
    reference = module(torch.from_numpy(arrays["a"])).numpy()
    np.testing.assert_allclose(arrays[out].reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)


_WRAPPED_RULE = """
import torch, torch.nn as nn
import transformers.models.qwen3_5.modeling_qwen3_5 as scope
from emmy.compiler.trace.huggingface import _chunk_rule_scan_then_read
class Rule(nn.Module):
    def forward(self, q, k, v, g, beta):
        out, _ = _chunk_rule_scan_then_read(vars(scope), q, k, v, g, beta, chunk_size=8, use_qk_l2norm_in_kernel=True)
        return out
m = Rule()
m(torch.randn(1, 32, 2, 8), torch.randn(1, 32, 2, 8), torch.randn(1, 32, 2, 8), -torch.rand(1, 32, 2), torch.rand(1, 32, 2))
"""


@pytest.mark.xfail(
    strict=True,
    run=False,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the split of its steps is not offered; main offers it. Not run: it takes "
        "up to 3 minutes"
    ),
)
@pytest.mark.parametrize("pin", ["g3k", "g3k2"])
def test_the_chunk_loop_of_the_gated_delta_rule_composes_and_matches_eager(pin: str) -> None:
    """The rule as the Gated DeltaNet wrapper traces it holds two recurrences. The chunk loop is affine: it
    stores a second value beside its state every step, under the batch's one coordinate, and three parts
    of one step read their maps off the step. The row substitution defines one row of its state a step, which
    is no one matrix on every column: its split is its own (``test_compose_walk``), so the pin names the chunk
    loop's kernel, and every other kernel is kept whole: a cut the prior takes would leave no kernel of that name.

    The lift holds the rule as one kernel, each recurrence a loop of its term. Each is a seam of that kernel: cut
    out, the chunk loop is the kernel of its own steps, and that kernel is the one the split composes."""
    import torch  # noqa: PLC0415

    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES  # noqa: PLC0415
    from tests.compiler.passes.test_roll_recurrence import _run as run_loops  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_WRAPPED_RULE)
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(fused)
    cut = {**_launched(fused), "REDUCE": ""}
    with pinned_knobs(cut):
        apart = Pipeline.build(["tile/cut"], select=["cut"]).run(lifted)
    carrying = [node for node in apart.nodes.values() if isinstance(node.op, TileOp) and _walks(node.op)]
    (chunks,) = (node.op.with_io(apart, node).name for node in carrying if _affine(node.op) is not None)
    with pinned_knobs({**cut, f"REDUCE@{chunks}": pin}):
        graph = Pipeline.build(["tile/cut"], select=["cut"]).run(lifted)
    names = [node.id for node in graph.nodes.values() if isinstance(node.op, TileOp)]
    assert not any(name.endswith("__probe") for name in names)
    assert sum("__map" in name for name in names) == int(pin[3:] or 0) + 1

    arrays = run_loops(graph)
    (out,) = graph.outputs
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "beta"))).numpy()
    np.testing.assert_allclose(arrays[out].reshape(reference.shape), reference, rtol=1e-3, atol=1e-4)


def test_a_store_of_another_value_without_the_step_offers_no_split() -> None:
    """A store the step does not index holds what the last step wrote. The state is the prefix's to
    write; the state the step READ is not, and parts side by side would each write it."""
    from emmy.compiler.pipeline import Match  # noqa: PLC0415

    graph = _graph(steps=STEPS)
    graph.nodes["out"].op = LoopOp(body=_step("i, j", steps=STEPS))
    graph.nodes["out"].outputs = (replace(graph.nodes["out"].outputs[0], shape=graph.nodes["out"].outputs[0].shape[1:]),)
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    (node,) = (n for n in lifted.nodes.values() if isinstance(n.op, TileOp))
    assert _affine(node.op) is not None
    assert split_forks(Match(graph=lifted, root_node_id=node.id, rule=None), node) is None


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, name-twice): a kernel that binds a name twice, or reads it ahead of its definition, is "
        "refused (loop/ir.py _validate) or keeps both definitions; main's normal form names them apart"
    ),
)
def test_a_value_defined_at_two_scopes_is_one_definition_of_the_recurrence() -> None:
    """A lowered term defines a value where each reader stands: the gain beside the contraction that reads it, and
    again in the loop over the cells. The part kernels of a split outline the state's value by name, so the body
    takes its normal form first, which keeps one definition."""
    from emmy.compiler.ir.expression import Literal  # noqa: PLC0415
    from emmy.compiler.ir.loop.analysis import BodyAnalysis  # noqa: PLC0415
    from emmy.compiler.ir.loop.assembly import recurrences  # noqa: PLC0415
    from emmy.compiler.ir.stmt import Assign, Body, Subroutine, parse_body  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._fromloop import as_recurrences  # noqa: PLC0415

    body = parse_body(
        """
for c in 0..8:
  for j in 0..4:
    d = load D[c]
    gain = exp(d)
    for k in 0..4:
      other = load S[c - 1, k, j]
      p = multiply(other, gain)
      mixed <- add(mixed, p)
    for i in 0..4:
      gain = exp(d)
      own = load S[c - 1, i, j]
      kept = multiply(own, gain)
      next = add(kept, mixed)
      S[c, i, j] = next
      out[c, i, j] = next
"""
    )
    ((write, scope),) = ((write, scope) for write, scope in BodyAnalysis.from_body(body).writes if write.output == "S")
    cell = tuple(axis for axis in scope.enclosing if axis.name in {"i", "j"})
    seed = Subroutine("seed", cell, Body((Assign("seed", Literal(0.0)),)), "seed")
    (state,) = recurrences(as_recurrences(body, {"S": seed}))
    assert sum(isinstance(stmt, Assign) and "exp" in str(stmt) for stmt in state.body.iter()) == 1


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_an_unmapped_carried_kernel_matches_the_sequential_walk_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    graph = Pipeline.build(["tile/lift", "lowering/materialize", "lowering/kernel", "lowering/cuda"]).run(_graph(steps=STEPS))
    arrays = _inputs(steps=STEPS)
    result, _ = run_program(graph, arrays)
    want = _reference(arrays)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_split_parts_match_the_sequential_walk_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    with pinned_knobs({"REDUCE": "g2k"}):
        graph = Pipeline.build(CUDA_PASSES).run(_graph(steps=STEPS))
    arrays = _inputs(steps=STEPS)
    result, _ = run_program(graph, arrays)
    want = _reference(arrays)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_composed_parts_match_the_sequential_walk_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    with pinned_knobs(_scan(_graph(steps=STEPS), "g4k2")):
        graph = Pipeline.build(CUDA_PASSES).run(_graph(steps=STEPS))
    arrays = _inputs(steps=STEPS)
    result, _ = run_program(graph, arrays)
    want = _reference(arrays)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)


@pytest.mark.xfail(
    strict=True,
    raises=(ValueError, AssertionError),
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the split of its steps is not offered; main offers it"
    ),
)
def test_the_delta_rule_splits_and_matches_eager() -> None:
    """The inter-chunk delta rule of ``test_roll_recurrence``, rolled, cut out into the kernel of its steps, split
    two ways and run as Loop IR against eager PyTorch: its step ``S·exp(g) + kᵀv`` reads the state at its own cell
    alone, so the map is diagonal and the probe walks from a seed of ones."""
    import torch  # noqa: PLC0415

    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from tests.compiler.passes.test_roll_recurrence import _delta  # noqa: PLC0415
    from tests.compiler.passes.test_roll_recurrence import _run as run_loops

    graph, _, (module, _, _) = graph_from_code(_delta(b=2, t=36, d=8, chunk=4))
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    with pinned_knobs({**_launched(fused), "REDUCE": "g2k"}):
        graph = Pipeline.build(["tile/lift", "tile/cut"], select=["lift", "cut"]).run(fused)
    carrying = [node.op for node in graph.nodes.values() if isinstance(node.op, TileOp) and _walks(node.op)]
    assert len(carrying) == 3 and sum(carries_partition(tile) for tile in carrying) == 2

    arrays = run_loops(graph)
    reference = torch.cat(module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))), 1).numpy()
    # The chunks' outputs by chunk order; the bare pin split the consumers' contractions too, so
    # their workspaces sit beside them under longer names.
    chunks = sorted((name for name in arrays if re.fullmatch(r"matmul(_\d+)?", name)), key=lambda name: int(name[7:] or 0))
    np.testing.assert_allclose(np.concatenate([arrays[name] for name in chunks], axis=1), reference, rtol=1e-4, atol=1e-5)


@pytest.mark.known_gap(
    "g2k",
    raises=AssertionError,
    reason=(
        "known gap (#1710, chain-written-out): a traced chain of steps that ends written out is not rolled, so the "
        "kernel holds no recurrence and the split of its steps is not offered; main offers it"
    ),
)
@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("pin", ["g2k", "g6k", "g6k3"])
def test_the_row_substitution_composes_to_its_last_state_on_the_gpu(pin: str) -> None:
    """The prefix owns the kernel's output here, and stores the final state from ordered launches."""
    import torch  # noqa: PLC0415

    from emmy.commands.trace import graph_from_code  # noqa: PLC0415
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_INVERSE.format(n=8))
    # The atoms are the prior's to pick, and the numbers are held to f32: fast math off.
    cuts = _launched(Pipeline.build(LOOP_PASSES).run(graph))
    with pinned_knobs({**cuts, **_scan(graph, pin, cuts), "FAST_MATH": False}):
        graph = Pipeline.build(CUDA_PASSES).run(graph)
    assert sum(node.id.endswith("__probe") for node in graph.nodes.values()) == (pin == "g2k")
    a = (np.random.default_rng(0).standard_normal((2, 8, 8)) * 0.1).astype(np.float32)
    result, _ = run_program(graph, {"a": a})
    (out,) = graph.outputs
    want = module(torch.from_numpy(a)).numpy()
    np.testing.assert_allclose(np.asarray(result.outputs[out]).reshape(want.shape), want, rtol=1e-4, atol=1e-5)
