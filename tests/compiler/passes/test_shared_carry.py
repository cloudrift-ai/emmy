"""A shared carried state preserves old cells across every chunk of an ordered update."""

import os
from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.backend.cuda.backend import CudaBackend
from emmy.compiler.context import Context
from emmy.compiler.dtype import F16, F32, F64
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.kernel import Smem
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body, Cond, Load, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.state import own_cells
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import stored_form
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, recurrent, requires_cuda, state_pins, statements, text

#: A row both terms take: the kernel in one launch offers no cooperative reduce inside its steps.
_PINS = {"PLACE": "fuse", "WORK": "t512", "REDUCE": "", "FAST_MATH": True}


def _scan(graph=None) -> str:
    """Where a row spells the state's storage: at the state, by its content. The step stages an operand too, masked or
    not: the normal form reads a masked step's operands as the unmasked step does, so both have the two stage sites."""
    (key,) = state_pins(_graph() if graph is None else graph, {"STAGE": ""})
    return key


def _body(n=40, *, masked=True, extra_reader=False, last=False, batch_inside=False, seed_turned=False):
    """``batch_inside`` keeps the state with its batch between its row and its column: the same step, another store.
    ``seed_turned`` reads the seed from a tensor that keeps the column ahead of the row, the state as it is."""
    row = f"t + {n - 5}"
    predicate = f"r < {row} + 1 && {row} <= r && c < {row}"
    owner = f"{predicate} ? b : 0" if masked else "b"
    cell = "    " * 6
    value = f"next = select:\n{cell}    updated when {predicate}\n{cell}    old when true" if masked else "next = copy(updated)"
    extra = f"\n{cell}other[t, b, r, c] = sum" if extra_reader else ""

    def at(batch, row_, column) -> str:
        return f"{row_}, {batch}, {column}" if batch_inside else f"{batch}, {row_}, {column}"

    body = parse_body(
        f"""
        for t in 0..3:
            for b in 0..2:
                for r in 0..{n}:
                    for c in 0..{n}:
                        for k in 0..{n}:
                            left = load state[t - 1, {at(owner, row if masked else "r", "k")}]
                            right = load state[t - 1, {at(owner, "k", "c")}]
                            product = multiply(left, right)
                            sum <- add(sum, product) over k
                        old = load state[t - 1, {at("b", "r", "c")}]
                        updated = add(old, sum)
                        {value}
                        state[t, {at("b", "r", "c")}] = next
                        out[{"" if last else "t, "}b, r, c] = next{extra}
        """
    )
    if not seed_turned:
        return recurrent(body, {"state": "seed"})
    from emmy.compiler.ir.loop.analysis import BodyAnalysis  # noqa: PLC0415
    from emmy.compiler.ir.loop.assembly import recurrence  # noqa: PLC0415
    from emmy.compiler.ir.stmt import Subroutine  # noqa: PLC0415

    ((write, scope),) = ((write, scope) for write, scope in BodyAnalysis.from_body(body).writes if write.output == "state")
    axes = {axis.name: axis for axis in scope.enclosing}
    cell = tuple(axes[entry.name] for entry in write.index[1:])
    batch, row_, column = (Var(axis.name) for axis in cell)
    return recurrence(body, "state", Subroutine("seed", cell, Body((Load(("seed",), "seed", (batch, column, row_)),)), "seed"))


def _graph(dtype=F32, *, masked=True, n=40, last=False, batch_inside=False, seed_turned=False):
    """The scan storing every step's state, or (``last``) the state it ends with alone."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("seed", (n, 2, n) if batch_inside else (2, n, n), dtype), node_id="seed")
    out = Tensor("out", (2, n, n) if last else (3, 2, n, n), dtype)
    body = _body(n, masked=masked, last=last, batch_inside=batch_inside, seed_turned=seed_turned)
    graph.add_node(LoopOp(body=body), ["seed"], out, node_id="out")
    graph.inputs, graph.outputs = ["seed"], ["out"]
    return graph


def _out_cells(body) -> tuple[str, ...]:
    """The loops ``body`` stores ``out`` at, in the order the fixture wrote that store. A test names a cell of the
    state by them: where a cell stands in the state's own store is the recurrence's order, which follows its content."""
    (store,) = (store for store in body.iter_of_type(Write) if store.output == "out")
    return tuple(entry.name for entry in store.index)


def test_discarded_clamps_do_not_change_the_state_owner():
    """The batch is the state's own on every path that consumes a read, a clamped coordinate included. So is the
    column: the step folds over the row alone."""
    # A recurrence names its state by its content: the body's one state.
    plain, states = stored_form(_body(), used=True)
    (state,) = states.values()
    _, batch, row, column = _out_cells(plain)
    assert set(own_cells(plain, state.store, states)) == {batch, column}
    plain, states = stored_form(_body(extra_reader=True), used=True)
    (state,) = states.values()
    assert own_cells(plain, state.store, states) == (), "an unmasked reader can observe the other batch"


@pytest.mark.parametrize("read", ["the row it defines", "the row before"])
@pytest.mark.parametrize(("steps", "batch", "n"), [(1, 1, 1), (1, 2, 2), (2, 1, 2), (2, 2, 3), (3, 2, 5), (6, 3, 8)])
def test_every_term_of_a_masked_walk_computes_the_kernel(read: str, steps: int, batch: int, n: int):
    """The terms a schedule takes read the state where a step uses it: at the side of a clamp its mask takes, and from
    the seed where no step has changed the cell. Run on the host, each gives what the kernel gives. A read of the row
    the step before defined is of the state in every one."""
    pytest.importorskip("cppyy")
    from emmy.compiler.ir.loop.runner import execute_loop_op_cpp  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import schedule_terms  # noqa: PLC0415

    row = f"t + {n - steps}"
    source = row if read == "the row it defines" else f"0 < {row} ? {row} - 1 : 0"
    mask = f"r == {row} && c < {row} + 1"
    body = f"""
        for t in 0..{steps}:
            for b in 0..{batch}:
                for r in 0..{n}:
                    for c in 0..{n}:
                        for k in 0..{n}:
                            left = load state[t - 1, {mask} ? b : 0, {source}, k]
                            right = load state[t - 1, {mask} ? b : 0, k, {mask} ? c : 0]
                            product = multiply(left, right)
                            sum <- add(sum, product) over k
                        old = load state[t - 1, b, r, c]
                        updated = add(old, sum)
                        next = select:
                            updated when {mask}
                            old when true
                        state[t, b, r, c] = next
                        out[t, b, r, c] = next
        """
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("seed", (batch, n, n), F32), node_id="seed")
    out = Tensor("out", (steps, batch, n, n), F32)
    graph.add_node(LoopOp(body=recurrent(parse_body(body), {"state": "seed"})), ["seed"], out, node_id="out")
    graph.inputs, graph.outputs = ["seed"], ["out"]
    arrays = {"seed": (np.random.default_rng(0).standard_normal((batch, n, n)) * 0.5).astype(np.float32)}
    want = execute_loop_op_cpp(graph.nodes["out"].op, arrays, {"out": (steps, batch, n, n)})

    ctx = Context.from_target((7, 0))
    tile = Pipeline.build(["tile/lift"]).run(graph, ctx=ctx).nodes["out"].op
    terms = schedule_terms(tile, ctx, "out")
    assert len(terms) == (2 if steps > 1 else 1), "one step is no loop to launch a kernel along"
    for term in terms:
        run = LoopOp(body=term.tile.stored_body)
        shapes = {name: tuple(dim.as_static() for dim in tile.outputs[name].shape) for name in run.outputs}
        got = dict(zip(run.outputs, execute_loop_op_cpp(run, arrays, shapes), strict=True))
        np.testing.assert_allclose(got["out"], want, rtol=1e-5, atol=1e-6)
        ((port, _),) = ((name, shape) for name, shape in shapes.items() if name != "out")
        reads = {str(load.index[-2]) for load in run.body.loads if load.input == port}
        if steps > 1:
            # Two loops over the rows may go by two names, so this is the least the steps read.
            assert len(reads) >= (2 if read == "the row it defines" else 3), "the rows of the state the steps read"


def _port_untouched(kernels) -> bool:
    """Whether the kernel reads and writes the state's port nowhere: each step's state is the one the block holds."""
    touched = {s.input for s in statements(kernels, Load)} | {s.output for s in statements(kernels, Write)}
    ports = {name.removesuffix("__held") for name in touched if name.endswith("__held")}
    return bool(ports) and not touched & ports


def test_shared_storage_reads_the_seed_where_no_step_has_been():
    """A schedule reads the seed where no step has been: a step's coefficients come from the row it is about
    to define, which no earlier step touched. The block holds the cells of the state that are its own in shared
    memory, filled from the seed; it reads that row from the seed, and every read of the state comes from what it
    holds."""
    plain, _ = stored_form(LoopOp(body=_body()).body, used=True)
    assert [load.input for load in plain.loads].count("seed") == 1, "the coefficient's row is read as the seed's"

    with pinned_knobs({**_PINS, _scan(): "d1/smem"}):
        compiled, kernels = compile_with_kernels(_graph(), ctx=Context.from_target((7, 0)))
    assert _port_untouched(kernels)


def test_shared_storage_reads_a_seed_tensor_laid_out_another_way_than_the_state():
    """Which dim of the seed tensor a cell of the state stands at is what the seed's own index says. A seed tensor
    that keeps the column ahead of the row fills the same shared state, and the steps read only what it holds."""
    scan = _scan(_graph(seed_turned=True))
    with pinned_knobs({**_PINS, scan: "d1/smem"}):
        compiled, kernels = compile_with_kernels(_graph(seed_turned=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert not op.serial and op.knobs[scan] == "d1/smem"
    assert _port_untouched(kernels)


@requires_cuda
def test_a_seed_tensor_laid_out_another_way_seeds_the_same_shared_state():
    backend = CudaBackend()
    programs = []
    for turned in (True, False):
        with pinned_knobs({**_PINS, "WORK": "t128", "REDUCE": "", _scan(_graph(seed_turned=turned)): "d1/smem"}):
            programs.append(Pipeline.build(CUDA_PASSES).run(_graph(seed_turned=turned), ctx=Context.probe()))
    array = (np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03).astype(np.float32)
    turned = backend.run(programs[0], input_data={"seed": np.ascontiguousarray(array.transpose(0, 2, 1))})[0].outputs["out"]
    np.testing.assert_array_equal(turned, backend.run(programs[1], input_data={"seed": array})[0].outputs["out"])


def test_shared_storage_keeps_the_steps_inside_one_launch():
    """Each block holds its cells of the state in shared memory and runs every step: the launch takes no step, and
    the state's port, which no other kernel reads, leaves the node."""
    with pinned_knobs({**_PINS, _scan(): "d1/smem"}):
        compiled, kernels = compile_with_kernels(_graph(), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert not op.serial
    assert op.arg_order == ("seed", "out")
    assert op.knobs[_scan()] == "d1/smem"
    (kernel,) = kernels.values()
    assert [smem.name for smem in statements(kernel, Smem) if smem.name.endswith("__held")]
    assert len(compiled.nodes["out"].outputs) == 1


def test_both_terms_spell_the_state_at_one_key_and_the_step_s_operand_at_its_own_route():
    """The scan stages an operand inside its step. The kernel in one launch reads it one loop deeper than the kernel
    launched once a step, so the operand's key follows each term's nest; the state's key is the kernel's, whatever
    storage it takes: global memory or shared memory in one launch, ``serial`` launched once a step."""
    from emmy.compiler.ir.schedule.classic.schedule import classic_keys  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import schedule_terms  # noqa: PLC0415

    ctx = Context.from_target((7, 0))
    tile = Pipeline.build(["tile/lift"]).run(_graph(), ctx=ctx).nodes["out"].op
    offered = {
        tuple(key for key in classic_keys(term.tile) if key.startswith("STAGE")): tuple(stage.spell() for stage in term.state_stages)
        for term in schedule_terms(tile, ctx, "out")
    }
    assert offered == {("STAGE@map.2/map.1/inner", _scan()): ("", "d1/smem"), ("STAGE@map.1/inner", _scan()): ("serial",)}


def test_shared_storage_requires_room_for_the_state():
    target = replace(Context.from_target((7, 0)), max_dynamic_smem=10000)
    compiled = Pipeline.build(CUDA_PASSES).run(_graph(), ctx=target)
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert op.knobs[_scan()] != "d1/smem", "the schedule offers no shared storage the card has no room for"


def test_recorded_shared_storage_is_picked_again_without_a_pin(tmp_path):
    from emmy import config
    from emmy.compiler.pipeline.search.golden import GoldenFile, record_greedy_pick, sole_evidence
    from tests.compiler.helpers import inventory_document

    card = "Tesla V100-SXM2-16GB"
    document = inventory_document(_graph(), (7, 0), gpu_name=card)
    path = tmp_path / "state.json"
    document.dump(path)
    target = document.targets()[0]
    with pinned_knobs({**_PINS, _scan(): "d1/smem"}):
        compiled = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((7, 0), gpu_name=card), db=None)
        nodes = [n for n in compiled.nodes.values() if isinstance(n.op, CudaOp)]
        record_greedy_pick(
            path,
            document.rows[0].name,
            decisions=[],
            kernels=[(n.op, 1.0, 1.0, None) for n in nodes],
            reference_backend="same-input-greedy",
        )
    measured = GoldenFile.load(path)
    assert measured.rows[-1].knobs[_scan()] == "d1/smem"
    with sole_evidence([measured]), config.strict_evidence_override(True):
        replay = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((7, 0), gpu_name=card), db=None)
    [op] = [n.op for n in replay.nodes.values() if isinstance(n.op, CudaOp)]
    assert op.knobs[_scan()] == "d1/smem" and not op.serial


def test_launched_once_a_step_the_kernel_reads_the_state_s_port_one_launch_back():
    """The lift gives the state a port on the node. Launched once a step, each launch reads the state the launch
    before stored in it, and stores the next."""
    lifted = Pipeline.build(["tile/lift"]).run(_graph(), ctx=Context.from_target((7, 0)))
    (port,) = [t.name for t in lifted.nodes["out"].outputs if t.name != "out"]
    with pinned_knobs({**_PINS, _scan(): "serial"}):
        compiled, kernels = compile_with_kernels(_graph(), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    (kernel,) = kernels.values()
    assert op.serial and "__acc" not in text(kernel)
    assert [load for load in statements(kernel, Load) if load.input == port]
    assert [store for store in statements(kernel, Write) if store.output == port]


@requires_cuda
def test_shared_storage_keeps_intermediate_casts():
    graph = _graph()

    def cast_snapshot(body):
        stmts = []
        for stmt in body:
            if isinstance(stmt, Write):
                stmts.extend(parse_body(f"f16 narrowed = copy({stmt.value})"))
                stmt = stmt.replace(values=("narrowed",))
            elif stmt.nested():
                stmt = stmt.with_bodies(tuple(cast_snapshot(b) for b in stmt.nested()))
            stmts.append(stmt)
        return Body(stmts)

    graph.nodes["out"].op = replace(graph.nodes["out"].op, body=cast_snapshot(graph.nodes["out"].op.body))
    array = (np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03).astype(np.float32)
    outputs = []
    for storage in ("", "d1/smem"):
        with pinned_knobs({**_PINS, _scan(graph): storage}):
            compiled = Pipeline.build(CUDA_PASSES).run(graph, ctx=Context.probe())
        outputs.append(CudaBackend().run(compiled, input_data={"seed": array})[0].outputs["out"])
    np.testing.assert_array_equal(*outputs)
    np.testing.assert_array_equal(outputs[0], outputs[0].astype(np.float16).astype(np.float32))


@requires_cuda
def test_shared_state_does_not_round_the_seed_before_its_first_use():
    graph = _graph(F64)
    array = np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03
    outputs = []
    for storage in ("", "d1/smem"):
        with pinned_knobs({**_PINS, _scan(graph): storage}):
            compiled = Pipeline.build(CUDA_PASSES).run(graph, ctx=Context.probe())
        outputs.append(CudaBackend().run(compiled, input_data={"seed": array})[0].outputs["out"])
    np.testing.assert_array_equal(*outputs)


@requires_cuda
@pytest.mark.parametrize("dtype", [F32, F16], ids=["f32", "f16"])
@pytest.mark.parametrize("masked", [True, False], ids=["selected", "full"])
def test_shared_state_matches_the_global_state_on_the_same_inputs(dtype, masked):
    graph = _graph(dtype, masked=masked)
    backend = CudaBackend()
    candidates = []
    for storage in ("", "d1/smem"):
        with pinned_knobs({**_PINS, _scan(graph): storage}):
            candidates.append(Pipeline.build(CUDA_PASSES).run(graph, ctx=Context.probe()))
    for seed in (0, 1):
        array = (np.random.default_rng(seed).standard_normal((2, 40, 40)) * 0.03).astype(dtype.np)
        outputs = [backend.run(program, input_data={"seed": array})[0].outputs["out"] for program in candidates]
        np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("masked", [True, False], ids=["selected", "full"])
def test_a_state_stored_with_its_batch_inside_takes_shared_storage(masked):
    """Where the batch stands in the state's store is a layout. The step is the same, so a block owns the same
    batch and shared memory holds the same matrix: the kernel runs its steps inside one launch, as the scan with its
    batch first does."""
    with pinned_knobs({**_PINS, _scan(_graph(masked=masked, batch_inside=True)): "d1/smem"}):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(masked=masked, batch_inside=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert not op.serial and op.knobs[_scan(_graph(masked=masked, batch_inside=True))] == "d1/smem"


@requires_cuda
@pytest.mark.parametrize("masked", [True, False], ids=["selected", "full"])
def test_a_state_stored_with_its_batch_inside_matches_the_one_stored_batch_first(masked):
    backend = CudaBackend()
    programs = []
    for inside, storage in ((True, "d1/smem"), (False, "")):
        # A row every card offers: the shared one must be realized, or the two programs are one kernel twice.
        with pinned_knobs({**_PINS, "WORK": "t128", "REDUCE": "", _scan(_graph(masked=masked, batch_inside=inside)): storage}):
            programs.append(Pipeline.build(CUDA_PASSES).run(_graph(masked=masked, batch_inside=inside), ctx=Context.probe()))
    (shared_op,) = (node.op for node in programs[0].nodes.values() if isinstance(node.op, CudaOp))
    assert not shared_op.serial and shared_op.knobs[_scan(_graph(masked=masked, batch_inside=True))] == "d1/smem"
    array = (np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03).astype(np.float32)
    turned = backend.run(programs[0], input_data={"seed": np.ascontiguousarray(array.transpose(1, 0, 2))})[0].outputs["out"]
    np.testing.assert_array_equal(turned, backend.run(programs[1], input_data={"seed": array})[0].outputs["out"])


def _column_step(n=32):
    """Each step divides every column of the state by its sum: the step folds over the row and repeats over the
    column, which stands behind the row in the state's store."""
    body = parse_body(
        f"""
        for t in 0..3:
            for r in 0..{n}:
                for c in 0..{n}:
                    for k in 0..{n}:
                        other = load state[t - 1, k, c]
                        total <- add(total, other) over k
                    old = load state[t - 1, r, c]
                    next = divide(old, total)
                    state[t, r, c] = next
                    out[t, r, c] = next
        """
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("seed", (n, n), F32), node_id="seed")
    graph.add_node(LoopOp(body=recurrent(body, {"state": "seed"})), ["seed"], Tensor("out", (3, n, n), F32), node_id="out")
    graph.inputs, graph.outputs = ["seed"], ["out"]
    return graph


def test_a_block_owns_a_cell_the_step_repeats_over_though_it_stands_behind_the_one_it_folds():
    """The batch is the cells the step repeats over, wherever they stand: a step that folds over the row of its state
    and repeats over the column gives each column a block of its own, which holds that column alone."""
    from emmy.compiler.pipeline.passes.tile._fromloop import own_ports, own_shared_shapes, ported  # noqa: PLC0415

    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_column_step())
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    tile = ported(node.op.with_io(lifted, node), own_ports(node.op, node.id))
    assert [axis.extent for axis in tile.place.free if axis.extent != 1] == [32], "a block a column"
    ((_, shape),) = own_shared_shapes(tile).items()
    assert shape[1:] == (32,), "shared memory holds one column: the rows of it, a slot a step"


@requires_cuda
def test_a_block_a_column_matches_the_ordered_launches():
    backend = CudaBackend()
    programs = []
    for storage in ("d1/smem", "serial"):
        with pinned_knobs({"PLACE": "fuse", "FAST_MATH": False, "STAGE": storage}):
            programs.append(Pipeline.build(CUDA_PASSES).run(_column_step(), ctx=Context.probe()))
    (shared_op,) = (node.op for node in programs[0].nodes.values() if isinstance(node.op, CudaOp))
    assert not shared_op.serial and shared_op.knobs[_scan(_column_step())] == "d1/smem"
    assert shared_op.grid[0] == (32,), "one block a column, where the place of the column gave one block for the state"
    seed = (np.random.default_rng(0).random((32, 32)) + 0.1).astype(np.float32)
    held, launched = (backend.run(program, input_data={"seed": seed})[0].outputs["out"] for program in programs)
    np.testing.assert_allclose(held, launched, rtol=1e-6)
    np.testing.assert_allclose(held[-1].sum(0), np.ones(32), rtol=1e-5)


@pytest.mark.parametrize("storage", ["d1/smem", "serial", ""])
def test_a_bare_stage_pin_names_the_state_where_it_is_the_kernel_s_one_stage_site(storage: str) -> None:
    """A state's key is its route, so a bare ``STAGE`` pin names one site of the kernel, and here the state is the
    only one: it takes the value, the empty one keeping its steps in one launch."""
    with pinned_knobs({"PLACE": "fuse", "FAST_MATH": False, "STAGE": storage}):
        compiled = Pipeline.build(CUDA_PASSES).run(_column_step(), ctx=Context.from_target((12, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert op.knobs[_scan(_column_step())] == storage and bool(op.serial) == (storage == "serial")


def test_ordered_launches_store_a_scan_s_last_state_at_the_last_launch_alone():
    """A store the step does not index is stored over by the next launch, so only the last launch writes it."""
    with pinned_knobs({**_PINS, _scan(_graph(last=True)): "serial"}):
        compiled, kernels = compile_with_kernels(_graph(last=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    (kernel,) = kernels.values()
    assert op.serial and op.knobs[_scan(_graph(last=True))] == "serial"
    ((step, _),) = op.serial
    last = BinaryExpression("==", Var(step), Literal(2, "int"))
    guarded = {id(store) for cond in statements(kernel, Cond) if cond.cond == last for store in cond.nested()[0].iter()}
    stores = [store for store in statements(kernel, Write) if store.output == "out"]
    assert stores and all(id(store) in guarded for store in stores)


@requires_cuda
@pytest.mark.parametrize("storage", ["", "d1/smem"], ids=["global", "shared"])
@pytest.mark.parametrize("masked", [True, False], ids=["selected", "full"])
def test_a_scan_that_keeps_its_last_state_matches_the_last_step_of_one_that_keeps_all(storage, masked):
    array = (np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03).astype(np.float32)
    outputs = []
    for last in (False, True):
        # A row every card since Volta realizes, so the storage under test is the one compiled.
        with pinned_knobs({**_PINS, "WORK": "t128", "REDUCE": "", _scan(_graph(masked=masked, last=last)): storage}):
            compiled = Pipeline.build(CUDA_PASSES).run(_graph(masked=masked, last=last), ctx=Context.probe())
        (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
        assert op.knobs[_scan(_graph(masked=masked, last=last))] == storage
        outputs.append(CudaBackend().run(compiled, input_data={"seed": array})[0].outputs["out"])
    np.testing.assert_array_equal(outputs[0][2], outputs[1])


def _renamed_graph():
    """:func:`_graph` with every buffer under another name: the seed ``h0`` and the output ``ys``."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("h0", (2, 40, 40), F32), node_id="h0")
    graph.add_node(
        LoopOp(body=_body()).rename_buffers({"seed": "h0", "out": "ys"}), ["h0"], Tensor("ys", (3, 2, 40, 40), F32), node_id="ys"
    )
    graph.inputs, graph.outputs = ["h0"], ["ys"]
    return graph


def test_a_state_s_key_is_its_content_whatever_its_buffers_are_named_and_whatever_the_hash_seed() -> None:
    """A state's storage is addressed by what it stores: the same key under two namings of the program's buffers, and
    in a process of another hash seed."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    key = _scan()
    assert key.startswith("STAGE@s_") and _scan(_renamed_graph()) == key
    probe = "from tests.compiler.passes.test_shared_carry import _scan, _renamed_graph; print(_scan(), _scan(_renamed_graph()))"
    for seed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        printed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=env).stdout.split()
        assert printed[-2:] == [key, key], seed
