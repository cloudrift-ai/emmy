"""A carried state: a recurrence whose step reads OTHER cells of its own state.

A scalar ``Accum`` lives inside the loops over the cells, so a step sees only its own cell. A delta
rule's step contracts over the previous state (``k @ S``), which needs the loop over the steps
OUTSIDE the cells and the state kept across them. A recurrence spells that: a subroutine over the step and the
cell whose body reads itself one step back (``recur``), any cell of it, with a seed before the first step.
"""

from __future__ import annotations

from dataclasses import replace
from textwrap import dedent

import numpy as np
import pytest

from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import NotSupported, definitions, recurrence
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.stmt import Body, Load, Loop, Subroutine, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ir import loaded_buffers
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.wire import decode, encode
from tests.compiler.helpers import recurrent, requires_cuda

STEPS, N = 3, 4


def _text(out_index: str, u_index: str = "c, i, j", steps: int = STEPS, stored: str = "own", cell: str = "", w_index: str = "i, k") -> str:
    """``S_c = decay_c * S_{c-1} + W @ S_{c-1} + U_c``, its state stored at each step and read one step back, storing
    in ``out`` each step the state it READ (``own``) or the one it defined (``next``, the roll's store); ``cell``
    names coordinates of the state ahead of its matrix, and ``w_index`` where the step reads its map."""
    return f"""
        for c in 0..{steps}:
            decay = load D[c]
            for i in 0..{N}:
                for j in 0..{N}:
                    for k in 0..{N}:
                        w = load W[{w_index}]
                        other = load S[c - 1, {cell}k, j]
                        p = multiply(w, other)
                        mixed <- add(mixed, p)
                    u = load U[{u_index}]
                    own = load S[c - 1, {cell}i, j]
                    kept = multiply(own, decay)
                    moved = add(kept, mixed)
                    next = add(moved, u)
                    S[c, {cell}i, j] = next
                    out[{out_index}] = {stored}
        """


def _step(out_index: str, seed: float | str = 0.0, u_index: str = "c, i, j", steps: int = STEPS, stored: str = "own") -> Body:
    """The step as a recurrence from ``seed``."""
    return recurrent(_text(out_index, u_index, steps, stored), {"S": seed})


def _inputs(seed: float | str = 0.0, batch: int | None = None, steps: int = STEPS, shared: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    arrays = {
        "D": rng.standard_normal(steps).astype(np.float32),
        "W": (rng.standard_normal((*(() if shared else (batch,)), N, N)) * 0.3).astype(np.float32),
        "U": rng.standard_normal((*(() if batch is None else (batch,)), steps, N, N)).astype(np.float32),
    }
    if isinstance(seed, str):
        arrays[seed] = rng.standard_normal((N, N)).astype(np.float32)
    return arrays


def _reference(arrays: dict[str, np.ndarray], seed: float | str = 0.0, stored: str = "own") -> np.ndarray:
    if arrays["U"].ndim == 4:  # a batch of recurrences, one per leading row of U, each under its own map or one shared
        maps = arrays["W"] if arrays["W"].ndim == 3 else [arrays["W"]] * len(arrays["U"])
        return np.stack([_reference({**arrays, "U": u, "W": w}, seed, stored) for u, w in zip(arrays["U"], maps, strict=True)])
    state = arrays[seed].copy() if isinstance(seed, str) else np.full((N, N), seed, np.float32)
    steps = arrays["U"].shape[0]
    want = np.zeros((steps, N, N), np.float32)
    for step in range(steps):
        if stored == "own":
            want[step] = state
        state = arrays["D"][step] * state + arrays["W"] @ state + arrays["U"][step]
        if stored == "next":
            want[step] = state
    return want


@pytest.mark.parametrize("step_major", [True, False], ids=["out[c,i,j]", "out[i,j,c]"])
def test_a_step_reads_other_cells_of_its_own_state(step_major: bool) -> None:
    """Both output layouts: storage order sorts the FREE loops, and sorting the loop over the steps
    under the cells would hand a step cells the previous step has not stored yet."""
    op = LoopOp(body=_step("c, i, j" if step_major else "i, j, c"))

    assert len([target for target in definitions(op.body) if target.seed is not None]) == 1

    arrays = _inputs()
    got = np.asarray(execute_loop_op_cpp(op, arrays, {"out": (STEPS, N, N) if step_major else (N, N, STEPS)}))

    np.testing.assert_allclose(got if step_major else np.moveaxis(got, -1, 0), _reference(arrays), rtol=1e-5, atol=1e-6)


def _graph(seed: float | str = 0.0, steps: int = STEPS, stored: str = "own") -> Graph:
    """The step as a graph; a named ``seed`` is an input tensor of the state's shape the loop starts from."""
    graph = Graph()
    inputs = [("D", (steps,)), ("W", (N, N)), ("U", (steps, N, N)), *([(seed, (N, N))] if isinstance(seed, str) else [])]
    for name, shape in inputs:
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    names = [name for name, _ in inputs]
    graph.add_node(
        LoopOp(body=_step("c, i, j", seed, steps=steps, stored=stored)),
        names,
        Tensor("out", (steps, N, N), "f32"),
        node_id="out",
    )
    graph.inputs, graph.outputs = names, ["out"]
    return graph


def _batched_graph(batch: int = 2, steps: int = STEPS, shared: bool = True) -> Graph:
    """The step under a FREE loop outside the carrying one — one recurrence per row of the batch,
    ``U`` and ``out`` carrying the batch coordinate first. The roll never makes this shape (its
    batch loops sit inside the step, as cells); the lift takes it all the same. The rows of the batch read one
    map (``shared``) or each its own."""
    graph = Graph()
    for name, shape in (("D", (steps,)), ("W", (N, N) if shared else (batch, N, N)), ("U", (batch, steps, N, N))):
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    step = _text("b, c, i, j", u_index="b, c, i, j", steps=steps, cell="b, ", w_index="i, k" if shared else "b, i, k").strip("\n")
    body = recurrent(f"for b in 0..{batch}:\n" + "\n".join("    " + line for line in step.splitlines()), {"S": 0.0})
    graph.add_node(LoopOp(body=body), ["D", "W", "U"], Tensor("out", (batch, steps, N, N), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["D", "W", "U"], ["out"]
    return graph


def test_a_carrying_loop_under_an_outer_loop_keeps_that_coordinate_in_its_port() -> None:
    """The classic buffer is indexed ``(time, *outer, *cells)``, so the port the lift adds spells
    the outer coordinate too; the serial form the classic schedule lifts writes that port at that
    rank, keeps the kernel's bound I/O, and the register program declines the shape."""
    from importlib import import_module

    serial_form = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").serial_form
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_batched_graph())
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    tile: TileOp = node.op

    assert tile.carries and [axis.extent.as_static() for axis in tile.place.free] == [2, N, N]
    (state,) = (tensor for tensor in node.outputs if tensor.name != "out")
    port = tuple(dim.as_static() for dim in state.shape)
    (stored,) = tile.states
    # The port keeps the outer coordinate beside the state's cells, each where the state's store has it.
    assert port == (STEPS, *(tile.axis_of(cell.name).extent.as_static() for cell in stored.write.index[1:]))
    assert sorted(port[1:]) == sorted((2, N, N))
    serial = serial_form(tile, node.id)
    assert serial.inputs == tile.inputs and serial.outputs == tile.outputs
    (spec,) = (spec for spec in serial.output_specs if spec.write.output == state.name)
    assert len(spec.write.index) == len(state.shape)
    assert [axis.extent for axis in serial.place.serial] == [axis.extent for axis in tile.place.serial]

    arrays = _inputs(batch=2)
    for closed in (LoopOp(body=tile.loop_body), LoopOp(body=serial.loop_body)):
        shapes = {"out": (2, STEPS, N, N), state.name: port}
        got = execute_loop_op_cpp(closed, arrays, {name: shape for name, shape in shapes.items() if name in closed.outputs})
        got = dict(zip(closed.outputs, got if isinstance(got, tuple) else (got,), strict=True))["out"]
        np.testing.assert_allclose(np.asarray(got), _reference(arrays), rtol=1e-5, atol=1e-6)


def test_a_loop_around_the_carrying_one_adds_no_cell_the_state_already_names() -> None:
    """A cut's consumer is formed again with its grid loops outside the loop that carries the state. A state whose
    cell names such a loop's coordinate has that cell already: given it a second time, the state has more cells
    than its seed has dims, and the serial form cannot read the seed."""
    from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op

    step = """
        for t in 0..3:
            for r in 0..4:
                old = load S[t - 1, b, r]
                scale = load x[b, r]
                new = multiply(old, scale)
                S[t, b, r] = new
                out[b, r] = new
    """
    graph = Graph()
    for name in ("x", "S0"):
        graph.add_node(InputOp(), [], Tensor(name, (2, 4), "f32"), node_id=name)
    body = recurrent(f"for b in 0..2:{step}", {"S": "S0"})
    graph.add_node(LoopOp(body=body), ["x", "S0"], Tensor("out", (2, 4), "f32"), node_id="out")

    tile = lift_loop_op(graph.nodes["out"].op)

    (state,) = tile.states
    assert len(state.write.index) == 3


def _unit_seeded_graph() -> Graph:
    """The step over a state with a size-one leading dim, started from a seed tensor of that shape, as the Sinkhorn
    loop of DeepSeek V4's hyper-connections is."""
    graph = Graph()
    inputs = [("D", (STEPS,)), ("W", (N, N)), ("U", (STEPS, N, N)), ("S0", (1, N, N))]
    for name, shape in inputs:
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    names = [name for name, _ in inputs]
    lines = _text("c, i, j", cell="z, ").splitlines()
    at = next(index for index, line in enumerate(lines) if "for i in" in line)
    indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    text = "\n".join((*lines[:at], f"{indent}for z in 0..1:", *(f"    {line}" for line in lines[at:])))
    step = LoopOp(body=recurrent(text, {"S": "S0"}))
    graph.add_node(step, names, Tensor("out", (STEPS, N, N), "f32"), node_id="out")
    graph.inputs, graph.outputs = names, ["out"]
    return graph


def test_the_serial_form_reads_a_seed_at_every_dim_the_seed_has() -> None:
    """The lift keeps a state's cells alone and drops the coordinate a size-one dim pins to 0; the seed
    tensor keeps that dim, so the serial form reads it with a 0 there. Read at the cells alone, the
    address loses its strides and the first step starts from the wrong cells."""
    from importlib import import_module

    serial_form = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").serial_form
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_unit_seeded_graph())
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    (state,) = (tensor for tensor in node.outputs if tensor.name != "out")
    serial = LoopOp(body=serial_form(node.op, node.id).loop_body)

    arrays = {**_inputs(), "S0": np.random.default_rng(1).standard_normal((1, N, N)).astype(np.float32)}
    shapes = {"out": (STEPS, N, N), state.name: tuple(dim.as_static() for dim in state.shape)}
    got = execute_loop_op_cpp(serial, arrays, {name: shape for name, shape in shapes.items() if name in serial.outputs})
    got = dict(zip(serial.outputs, got if isinstance(got, tuple) else (got,), strict=True))["out"]
    np.testing.assert_allclose(np.asarray(got), _reference({**arrays, "S0": arrays["S0"][0]}, "S0"), rtol=1e-5, atol=1e-6)


def test_a_state_the_term_stores_every_step_needs_no_port() -> None:
    """The roll stores a rolled recurrence's state at every step beside its own return, so that output holds
    every step: the lift adds no buffer for the state, and the serial form reads the output one step back,
    the seed before the first step. A step storing the state it READ keeps the port (the tests above)."""
    from importlib import import_module

    serial_form = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").serial_form
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph(stored="next"))
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    assert node.op.carries and [tensor.name for tensor in node.outputs] == ["out"]
    serial = serial_form(node.op, node.id)
    assert {load.input for load in serial.loop_body.iter() if isinstance(load, Load)} == {"D", "W", "U", "out"}
    assert {write.output for write in serial.loop_body.iter() if isinstance(write, Write)} == {"out"}

    arrays = _inputs()
    got = execute_loop_op_cpp(LoopOp(body=serial.loop_body), arrays, {"out": (STEPS, N, N)})
    np.testing.assert_allclose(np.asarray(got), _reference(arrays, stored="next"), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("read", ["c", "1 <= c ? c - 1 : 0"])
def test_a_kernel_that_reads_another_step_than_the_one_before_is_not_launched_once_a_step(read: str) -> None:
    """An output mixes the state at the step the same loop stores, or at the first step where there is none before. A
    launch a step finds in the state's buffer the step before alone, and the seed ahead of the first, so this kernel
    runs its steps itself."""
    from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op, serial_form

    seen = f"""
        for c in 0..{STEPS}:
            for i in 0..{N}:
                for j in 0..{N}:
                    for k in 0..{N}:
                        w = load W[i, k]
                        other = load S[{read}, k, j]
                        p = multiply(w, other)
                        mixed <- add(mixed, p)
                    seen[c, i, j] = mixed
        """
    body = recurrent(dedent(_text("c, i, j", stored="next")) + dedent(seen), {"S": 0.0})
    lifted = lift_loop_op(LoopOp(body=body))
    assert lifted.own_buffers and not lifted.carries
    (state,) = lifted.own_buffers
    shapes = {"out": (STEPS, N, N), "seen": (STEPS, N, N), state: (STEPS + 1, N, N)}
    bound = replace(lifted, outputs={name: Tensor(name, shape, "f32") for name, shape in shapes.items()})
    serial = LoopOp(body=serial_form(bound, "seen").loop_body)

    arrays = _inputs()
    got = dict(zip(serial.outputs, execute_loop_op_cpp(serial, arrays, shapes), strict=True))
    states = _reference(arrays, stored="next")
    at = [c if read == "c" else max(c - 1, 0) for c in range(STEPS)]
    np.testing.assert_allclose(got["out"], states, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got["seen"], np.einsum("ik,ckj->cij", arrays["W"], states[at]), rtol=1e-5, atol=1e-6)


def test_a_store_under_a_size_one_axis_is_still_the_states_own() -> None:
    """A size-one dim of the output is a ``0`` in the store, or an extent-one axis where the lift bound it back.
    Either way it holds one position and is no coordinate of the state, so the store still holds every step of the
    state and the kernel keeps no second buffer for it."""
    from emmy.compiler.pipeline.passes.tile._fromloop import stored_form, stored_states

    def stored(unit: str, head: str = "") -> bool:
        """Whether the per-step store keeps the body's one state, which its recurrence names by its content."""
        cells = f"""
            for i in 0..{N}:
                for j in 0..{N}:
                    own = load S[c - 1, i, j]
                    next = multiply(own, 2.0)
                    S[c, i, j] = next
                    out[c, {unit}, i, j] = next
        """
        nest = f"{head}\n" + "\n".join(f"    {line}" for line in cells.splitlines()) if head else cells
        body = recurrent(f"for c in 0..{STEPS}:\n" + "\n".join(f"    {line}" for line in dedent(nest).splitlines()), {"S": 0.0})
        plain, states = stored_form(body)
        (loop,) = (stmt for stmt in plain if isinstance(stmt, Loop))
        (state,) = states
        return set(stored_states(loop, (), states)) == {state}

    assert stored("0")
    assert stored("_row", "for _row in 0..1:")
    assert not stored("b", "for b in 0..2:"), "a coordinate of two positions the state does not have"


def test_the_lift_carries_the_state_in_the_term() -> None:
    """The kernel's term is one step and the loop that carries the state its serial axis: the state is a store of
    the kernel into a buffer of its own, over the two free coordinates the block is indexed by, with the loop's
    seed; the step's ``W @ S`` stays a contraction, its B a slab over the state one step back. The node gains the
    state's port for the classic realization, and the closed program spells the carrying loop outside the cells."""
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph())
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    tile: TileOp = node.op

    assert tile.carries and [axis.extent.as_static() for axis in tile.place.serial] == [STEPS]
    carry, seed = tile.states[0].write, tile.states[0].seed
    cells = [entry.name for entry in carry.index[1:]]
    assert str(seed.body).strip().endswith("0.0") and [tile.axis_of(cell).extent.as_static() for cell in cells] == [N, N]
    assert {axis.name for axis in tile.place.free} == set(cells)
    (state,) = (tensor for tensor in node.outputs if tensor.name != "out")
    assert tuple(dim.as_static() for dim in state.shape) == (STEPS, N, N) and lifted.outputs == ["out"]
    assert not [load for load in loaded_buffers(tile.op) if load.input == state.name], "the term reads no buffer of the node"
    (mix,) = (site.node for site in tile.sites if site.node.axis is not None)
    assert mix.as_contraction() is not None and any(
        slab is not None and slab.load.input == carry.output for slab in map(Fold.as_slab, mix.operands)
    )

    arrays = _inputs()
    closed = LoopOp(body=tile.loop_body)
    got = np.asarray(execute_loop_op_cpp(closed, arrays, {"out": (STEPS, N, N)}))
    np.testing.assert_allclose(got, _reference(arrays), rtol=1e-5, atol=1e-6)


def test_the_classic_realization_is_filed_under_the_kernel_its_fork_was_offered() -> None:
    """The classic schedule runs the serial form, a term of its own, but the kernel stays the lifted
    one — the tile its schedule fork was offered, the nearest unscheduled tile on the rewrite chain
    (``kernel_tile``): its measurements are filed under that tile's identity, so a measured row vouches
    at the fork that offered the schedule, and the definition a row stores computes that identity again."""
    from emmy.compiler.ir.cuda.ir import CudaOp  # noqa: PLC0415
    from emmy.compiler.pipeline.search.bench_record import kernel_row  # noqa: PLC0415
    from emmy.compiler.pipeline.search.dataset import KernelDef  # noqa: PLC0415
    from emmy.compiler.wire import kernel_identity, kernel_tile  # noqa: PLC0415

    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph())
    (tile,) = (node.op.with_io(lifted, node) for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    compiled = Pipeline.build(CUDA_PASSES).run(_graph())
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    scheduled = next(ancestor for ancestor in op.source_chain() if isinstance(ancestor, TileOp))

    assert scheduled.place.serial, "the classic schedule realizes the serial form"
    identity = tile.identity_key(structural=False, with_io=True)
    assert scheduled.identity_key(structural=False, with_io=True) != identity, "the serial form is another term"
    assert kernel_tile(op).schedule is None and kernel_identity(op) == kernel_identity(scheduled) == identity
    row = kernel_row(kernel_tile(op))
    assert KernelDef(loop_ir=row.loop_ir, formed=row.formed).exact_identity == identity


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(
    ("batched", "stored"), [(False, "own"), (True, "own"), (False, "next")], ids=["root", "under-an-outer-loop", "no-port"]
)
def test_the_lifted_step_runs_one_launch_per_step_on_the_gpu(batched: bool, stored: str) -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415

    arrays = _inputs(batch=2 if batched else None)
    result, _ = run_program(Pipeline.build(CUDA_PASSES).run(_batched_graph() if batched else _graph(stored=stored)), arrays)

    want = _reference(arrays, stored=stored)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(want.shape), want, rtol=1e-5, atol=1e-6)


def _fold_then_read() -> LoopOp:
    """``S`` summed over the steps, then a tail loop reading what the last step left — the smallest
    body with one carrying loop and one loop that carries nothing."""
    return LoopOp(
        body=recurrent(
            """
            for c in 0..3:
                for i in 0..4:
                    u = load U[c, i]
                    own = load S[c - 1, i]
                    next = add(own, u)
                    S[c, i] = next
            for r in 0..4:
                last = load S[2, r]
                out[r] = last
            """,
            {"S": 0.0},
        )
    )


def test_the_last_step_is_what_a_read_sees_after_the_loop_closes() -> None:
    op = _fold_then_read()

    update = np.arange(STEPS * N, dtype=np.float32).reshape(STEPS, N)
    got = np.asarray(execute_loop_op_cpp(op, {"U": update}, {"out": (N,)}))

    np.testing.assert_allclose(got, update.sum(0))


def test_a_state_carried_inside_the_step_of_another_starts_from_its_seed_at_every_step() -> None:
    """A loop that carries ``T`` under the loop that carries ``S``: the cell of ``T`` names the outer step, so each
    outer step runs the inner steps again, from that step's slice of the seed, and reads the state they leave."""
    chunks, rows = 3, 3
    op = LoopOp(
        body=recurrent(
            f"""
            for c in 0..{chunks}:
                decay = load D[c]
                for r in 0..{rows}:
                    for i in 0..{N}:
                        for j in 0..{N}:
                            for k in 0..{N}:
                                w = load W[c, i, k]
                                other = load T[r - 1, c, k, j]
                                p = multiply(w, other)
                                mixed <- add(mixed, p)
                            own = load T[r - 1, c, i, j]
                            next = add(own, mixed)
                            T[r, c, i, j] = next
                for i2 in 0..{N}:
                    for j2 in 0..{N}:
                        for k2 in 0..{N}:
                            t = load T[{rows - 1}, c, i2, k2]
                            s = load S[c - 1, k2, j2]
                            q = multiply(t, s)
                            m <- add(m, q)
                        own2 = load S[c - 1, i2, j2]
                        kept = multiply(own2, decay)
                        nxt = add(kept, m)
                        S[c, i2, j2] = nxt
                        out[c, i2, j2] = nxt
            """,
            {"T": "A", "S": "B"},
        )
    )
    rng = np.random.default_rng(0)
    arrays = {
        "D": rng.standard_normal(chunks).astype(np.float32),
        "W": (rng.standard_normal((chunks, N, N)) * 0.3).astype(np.float32),
        "A": rng.standard_normal((chunks, N, N)).astype(np.float32),
        "B": rng.standard_normal((N, N)).astype(np.float32),
    }

    got = np.asarray(execute_loop_op_cpp(op, arrays, {"out": (chunks, N, N)}))

    state, want = arrays["B"], np.zeros((chunks, N, N), np.float32)
    for c in range(chunks):
        solved = arrays["A"][c]
        for _ in range(rows):
            solved = solved + arrays["W"][c] @ solved
        state = arrays["D"][c] * state + solved @ state
        want[c] = state
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_a_state_stored_off_its_cell_is_no_recurrence() -> None:
    """A recurrence is one value per step and cell, so its storing kernel stores the state at the step and the cell's
    own coordinates. A store at any other position is no such value, and reading it as a recurrence is refused."""
    body = parse_body(
        """
        for t in 0..3:
            for i in 0..4:
                p = load s[t - 1, i]
                x = load a[t, i]
                v = x * p
                s[t, 2 * i] = v
                out[t, i] = v
        """
    )
    seed = Subroutine("seed", (Axis("i", 4),), Body((Load(("seed",), "s0", (Var("i"),)),)), "seed")
    with pytest.raises(NotSupported, match="'s' is not stored one value per cell"):
        recurrence(body, "s", seed)


def test_a_carried_state_round_trips_the_wire() -> None:
    body = LoopOp(body=_step("c, i, j")).body

    assert LoopOp(body=decode(encode(body))).body == body
