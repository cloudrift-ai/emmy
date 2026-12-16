"""A shared carried state preserves old cells across every chunk of an ordered update."""

from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.backend.cuda.backend import CudaBackend
from emmy.compiler.context import Context
from emmy.compiler.dtype import F16, F32, F64
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.kernel import KernelOp, Sync
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Body, Cond, Load, Loop, Write, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.state import own_cells
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import carried_program, shared_state, stored_form
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, recurrent, requires_cuda, statements, text

shared = import_module("emmy.compiler.pipeline.passes.lowering.materialize.035_shared_carry")
_PINS = {"PLACE": "fuse", "WORK": "t512", "REDUCE": "coop-t/n8/v4", "FAST_MATH": True}
#: Where a row spells the state's storage: at the carrying fold. The step stages an operand too, masked or not: the
#: normal form reads a masked step's operands as the unmasked step does, so both have the two stage sites.
_SCAN = "STAGE@map.1/scan"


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
                            sum <- add(sum, product)
                        old = load state[t - 1, {at("b", "r", "c")}]
                        updated = add(old, sum)
                        {value}
                        state[t, {at("b", "r", "c")}] = next
                        out[{"" if last else "t, "}b, r, c] = next{extra}
        """
    )
    if not seed_turned:
        return recurrent(body, {"state": "seed"})
    from emmy.compiler.ir.expression import Var  # noqa: PLC0415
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
    column: the step folds over the row alone. It is the batch a block owns, and the column is the row of the matrix
    the product reads the state as, which shared memory holds."""
    # A recurrence names its state by its content: the body's one state.
    plain, states = stored_form(_body())
    (state,) = states.values()
    _, batch, row, column = _out_cells(plain)
    assert set(own_cells(plain, state.store, states)) == {batch, column}
    plain, states = stored_form(_body(extra_reader=True))
    (state,) = states.values()
    assert own_cells(plain, state.store, states) == (), "an unmasked reader can observe the other batch"
    # Shared storage's batch is what the step repeats over: the column is the state's own, and no batch.
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph())
    (tile,) = (node.op.with_io(lifted, node) for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    _, carried, owned = carried_program(tile)
    assert owned == _out_cells(tile.stored_body)[1:2]


def test_shared_storage_serves_a_read_of_the_seed_from_the_state_it_holds():
    """The normal form reads the seed where no step has been: a step's coefficients come from the row it is about
    to define, which no earlier step touched. The state the block holds still is the seed there, so the kernel reads
    the seed buffer once, to fill that state, and every read of the step comes from shared memory."""
    plain, _ = stored_form(LoopOp(body=_body()).body)
    assert [load.input for load in plain.loads].count("seed") == 1, "the normal form spells the coefficient's row as the seed's"

    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
        _, kernels = compile_with_kernels(_graph(), ctx=Context.from_target((7, 0)))
    assert [load.input for load in statements(kernels, Load)].count("seed") == 1


def test_shared_storage_serves_a_read_of_a_seed_tensor_laid_out_another_way_than_the_state():
    """Which dim of the seed tensor a cell of the state stands at is what the seed's own index says. A seed tensor
    that keeps the column ahead of the row is read once all the same, and the step's reads of it come from the state
    the block holds."""
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
        compiled, kernels = compile_with_kernels(_graph(seed_turned=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert not op.serial and op.knobs[_SCAN] == "d1/smem"
    assert [load.input for load in statements(kernels, Load)].count("seed") == 1


@requires_cuda
def test_a_seed_tensor_laid_out_another_way_seeds_the_same_shared_state():
    backend = CudaBackend()
    programs = []
    for turned in (True, False):
        with pinned_knobs({**_PINS, "WORK": "t128", "REDUCE": "coop-t/v2", _SCAN: "d1/smem"}):
            programs.append(Pipeline.build(CUDA_PASSES).run(_graph(seed_turned=turned), ctx=Context.probe()))
    array = (np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03).astype(np.float32)
    turned = backend.run(programs[0], input_data={"seed": np.ascontiguousarray(array.transpose(0, 2, 1))})[0].outputs["out"]
    np.testing.assert_array_equal(turned, backend.run(programs[1], input_data={"seed": array})[0].outputs["out"])


def test_shared_storage_keeps_the_ordered_loop_inside_one_launch():
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
        compiled, kernels = compile_with_kernels(_graph(), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert not op.serial
    assert op.arg_order == ("seed", "out")
    assert op.knobs[_SCAN] == "d1/smem"
    (kernel,) = kernels.values()
    assert "_carry_copy" in text(kernel)
    assert "__acc" not in text(kernel)
    assert len(compiled.nodes["out"].outputs) == 1


def test_a_launch_keeps_the_batch_wherever_it_stands_on_the_grid():
    """A launch keeps the axes of the state's batch, and a block loops over the rest. A kernel whose step is a
    contraction with no row of its own gets a size-one row bound ahead of its grid: it holds no cell, and stays
    with the launch. The batch need not stand first."""
    row, batch, rows, columns = Axis("_row", 1), Axis("b", 2), Axis("r", 40), Axis("c", 40)
    assert shared._launched((batch, rows, columns), ("b",)) == ((batch,), (rows, columns))
    assert shared._launched((row, batch, rows, columns), ("b",)) == ((row, batch), (rows, columns))
    assert shared._launched((rows, batch, columns), ("b",)) == ((batch,), (rows, columns))
    assert shared._launched((rows, columns), ()) == ((), (rows, columns))


def test_shared_storage_requires_room_for_both_states_and_the_combine():
    target = replace(Context.from_target((7, 0)), max_dynamic_smem=10000)
    compiled = Pipeline.build(CUDA_PASSES).run(_graph(), ctx=target)
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert op.serial and op.knobs[_SCAN] == "", "the schedule offers no shared storage the card has no room for"


def test_recorded_shared_storage_is_picked_again_without_a_pin(tmp_path):
    from emmy import config
    from emmy.compiler.pipeline.search.golden import GoldenFile, record_greedy_pick, sole_evidence
    from tests.compiler.helpers import inventory_document

    card = "Tesla V100-SXM2-16GB"
    document = inventory_document(_graph(), (7, 0), gpu_name=card)
    path = tmp_path / "state.json"
    document.dump(path)
    target = document.targets()[0]
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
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
    assert measured.rows[-1].knobs[_SCAN] == "d1/smem"
    with sole_evidence([measured]), config.strict_evidence_override(True):
        replay = Pipeline.build(CUDA_PASSES).run(target.program({}), ctx=Context.from_target((7, 0), gpu_name=card), db=None)
    [op] = [n.op for n in replay.nodes.values() if isinstance(n.op, CudaOp)]
    assert op.knobs[_SCAN] == "d1/smem" and not op.serial


def _selected_stores() -> Body:
    return parse_body(
        """
        f32 a = load x[i]
        f32 neg = negative(a)
        f32 b = load fallback[i]
        chosen = select:
            neg when i < 3
            b when true
        f32 out[i] = chosen
        f32 other[i] = chosen
        """
    )


def test_selected_stores_evaluate_only_the_chosen_private_cone():
    body = _selected_stores()
    changed = shared._guard_stores(body)
    (branch,) = changed
    assert isinstance(branch, Cond)
    assert [s.input for s in branch.body if isinstance(s, Load)] == ["x"]
    assert [s.input for s in branch.else_body if isinstance(s, Load)] == ["fallback"]
    inputs = {"x": np.arange(6, dtype=np.float32), "fallback": np.arange(10, 16, dtype=np.float32)}
    outputs = {"out": (6,), "other": (6,)}
    for candidate in (body, changed):
        op = KernelOp(body=parse_body("for i in 0..6:\n" + "\n".join(f"    {line}" for line in str(candidate).splitlines())))
        for result in execute_loop_op_cpp(op, inputs, outputs):
            np.testing.assert_array_equal(result, np.array([0, -1, -2, 13, 14, 15], dtype=np.float32))


@pytest.mark.parametrize("unsafe", ["reload", "sync", "atomic", "extra_reader", "index_reader"])
def test_selected_stores_keep_memory_effects_and_other_readers(unsafe):
    stmts = list(_selected_stores())
    if unsafe == "reload":
        stmts.insert(2, *parse_body("x[i] = replacement"))
    elif unsafe == "sync":
        stmts.insert(2, Sync())
    elif unsafe == "atomic":
        (stmts[-1],) = parse_body("f32 other[i] += chosen")
    elif unsafe == "extra_reader":
        stmts.extend(parse_body("f32 used = abs(chosen)"))
    else:
        (stmts[-1],) = parse_body("f32 other[chosen] = chosen")
    body = Body(stmts)
    assert shared._guard_stores(body) == body


def test_a_state_the_term_stores_every_step_has_no_port():
    """The step stores its next state into ``out`` at the step and the cell, so that output holds every
    step: the lift adds no buffer of its own, and the ordered launches read ``out`` one step back."""
    lifted = Pipeline.build(["tile/lift"]).run(_graph(), ctx=Context.from_target((7, 0)))
    assert [t.name for t in lifted.nodes["out"].outputs] == ["out"]
    with pinned_knobs({**_PINS, "STAGE": ""}):
        compiled, kernels = compile_with_kernels(_graph(), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    (kernel,) = kernels.values()
    assert op.serial and op.arg_order == ("seed", "out") and "__acc" not in text(kernel)
    reads = [load for load in statements(kernel, Load) if load.input == "out"]
    assert reads and statements(kernel, Write), "the lagged read is a read of the term's own output"


@requires_cuda
def test_parallel_snapshot_copy_keeps_intermediate_casts():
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
        with pinned_knobs({**_PINS, "STAGE": storage}):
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
        with pinned_knobs({**_PINS, "STAGE": storage}):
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
        with pinned_knobs({**_PINS, "STAGE": storage}):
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
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(masked=masked, batch_inside=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    assert not op.serial and op.knobs[_SCAN] == "d1/smem"


@requires_cuda
@pytest.mark.parametrize("masked", [True, False], ids=["selected", "full"])
def test_a_state_stored_with_its_batch_inside_matches_the_one_stored_batch_first(masked):
    backend = CudaBackend()
    programs = []
    for inside, storage in ((True, "d1/smem"), (False, "")):
        # A row every card offers: the shared one must be realized, or the two programs are one kernel twice.
        with pinned_knobs({**_PINS, "WORK": "t128", "REDUCE": "coop-t/v2", _SCAN: storage}):
            programs.append(Pipeline.build(CUDA_PASSES).run(_graph(masked=masked, batch_inside=inside), ctx=Context.probe()))
    (shared_op,) = (node.op for node in programs[0].nodes.values() if isinstance(node.op, CudaOp))
    assert not shared_op.serial and shared_op.knobs[_SCAN] == "d1/smem"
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
                        total <- add(total, other)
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
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_column_step())
    (tile,) = (node.op.with_io(lifted, node) for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    program = carried_program(tile)
    _, carried, owned = program
    _, row, column = _out_cells(tile.stored_body)
    assert owned == (column,)
    assert shared_state(tile, program)[1] == (32,), "shared memory holds one column: the rows of it"


@requires_cuda
def test_a_block_a_column_matches_the_ordered_launches():
    backend = CudaBackend()
    programs = []
    for storage in ("d1/smem", ""):
        with pinned_knobs({"PLACE": "fuse", "FAST_MATH": False, "STAGE": storage}):
            programs.append(Pipeline.build(CUDA_PASSES).run(_column_step(), ctx=Context.probe()))
    (shared_op,) = (node.op for node in programs[0].nodes.values() if isinstance(node.op, CudaOp))
    assert not shared_op.serial and shared_op.knobs["STAGE"] == "d1/smem"
    assert shared_op.grid[0] == (32,), "one block a column, where the place of the column gave one block for the state"
    seed = (np.random.default_rng(0).random((32, 32)) + 0.1).astype(np.float32)
    held, launched = (backend.run(program, input_data={"seed": seed})[0].outputs["out"] for program in programs)
    np.testing.assert_allclose(held, launched, rtol=1e-6)
    np.testing.assert_allclose(held[-1].sum(0), np.ones(32), rtol=1e-5)


def test_ordered_launches_store_a_scan_s_last_state_at_the_last_launch_alone():
    """A store the step does not index is stored over by the next launch, so only the last launch writes it."""
    with pinned_knobs({**_PINS, "STAGE": ""}):
        compiled, kernels = compile_with_kernels(_graph(last=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    (kernel,) = kernels.values()
    assert op.serial and op.knobs[_SCAN] == ""
    guarded = {id(store) for cond in statements(kernel, Cond) if "2 == " in str(cond.cond) for store in cond.nested()[0].iter()}
    stores = [store for store in statements(kernel, Write) if store.output == "out"]
    assert stores and all(id(store) in guarded for store in stores)


def test_shared_storage_stores_a_scan_s_last_state_once_and_copies_only_the_row_the_last_step_changed():
    """With no step's state to keep, the shared layout stores the state after its loop over the steps, and a
    step's copy between the two buffers covers the one row the step before it wrote, not the whole state."""
    with pinned_knobs({**_PINS, "STAGE": "d1/smem"}):
        compiled, kernels = compile_with_kernels(_graph(last=True), ctx=Context.from_target((7, 0)))
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    (kernel,) = kernels.values()
    assert not op.serial and op.arg_order == ("seed", "out") and op.knobs[_SCAN] == "d1/smem"
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph(last=True))
    ((step,),) = (node.op.place.serial for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    (steps,) = (loop for loop in statements(kernel, Loop) if loop.axis.name == step.name)
    assert not [store for store in steps.body.iter() if isinstance(store, Write) and store.output == "out"]
    (closing,) = (loop for loop in statements(kernel, Loop) if loop.axis.name == "_carry_last")
    assert [store.output for store in closing.body.iter() if isinstance(store, Write)] == ["out"]
    (copy,) = (loop for loop in statements(kernel, Loop) if loop.axis.name == "_carry_copy")
    assert tuple(map(str, copy.range)) == (f"thread_idx.x + 40 * {step.name} + 1360", f"40 * {step.name} + 1400")


@requires_cuda
@pytest.mark.parametrize("storage", ["", "d1/smem"], ids=["global", "shared"])
@pytest.mark.parametrize("masked", [True, False], ids=["selected", "full"])
def test_a_scan_that_keeps_its_last_state_matches_the_last_step_of_one_that_keeps_all(storage, masked):
    array = (np.random.default_rng(0).standard_normal((2, 40, 40)) * 0.03).astype(np.float32)
    outputs = []
    for last in (False, True):
        # A row every card since Volta realizes, so the storage under test is the one compiled.
        with pinned_knobs({**_PINS, "WORK": "t128", "REDUCE": "coop-t/v2", _SCAN: storage}):
            compiled = Pipeline.build(CUDA_PASSES).run(_graph(masked=masked, last=last), ctx=Context.probe())
        (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
        assert op.knobs[_SCAN] == storage
        outputs.append(CudaBackend().run(compiled, input_data={"seed": array})[0].outputs["out"])
    np.testing.assert_array_equal(outputs[0][2], outputs[1])


@pytest.mark.parametrize("spelled", ["i < s + 3 && s + 2 <= i", "s + 2 == i", "i - s == 2", "s + 3 > i && i >= s + 2"])
def test_a_row_range_is_read_from_a_test_however_the_test_is_spelled(spelled):
    """The lowering once read a row range from two bounds alone, and walked every row when the normal form wrote
    them as the equality they are. It asks the test's integer polyhedron, which answers the same for each spelling."""
    from emmy.compiler.ir.expression import parse

    shared = import_module("emmy.compiler.pipeline.passes.lowering.materialize.035_shared_carry")
    low, high = shared._bounds(parse(spelled), "i", {"s"})
    assert (str(low), str(high)) == ("s + 2", "s + 3")
    assert shared._bounds(parse(spelled), "i", set()) == (None, None), "a bound over a name the reader does not allow"
