"""A state kept in register fragments (``STAGE@<state>=d1/reg``) by the kernel launched once a step: the steps as one loop
inside the CTA."""

from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.backend.cuda.backend import CudaBackend
from emmy.compiler.context import Context
from emmy.compiler.dtype import BF16, F32
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.atom import ATOM_REGISTRY
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.kernel.ir import GMEM, FragmentApply, FragmentLoad, FragmentRepack, MmaSyncPtx, RegStore
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.schedule import Stage
from emmy.compiler.ir.schedule.classic.schedule import classic_state_tile_keys
from emmy.compiler.ir.stmt import Loop, Write
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.passes.lowering.kernel._registers import Unresident, resident_walk
from emmy.compiler.pipeline.passes.tile._row import _resident_tiles, launched, one_step
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, recurrent, requires_cuda, state_pins, statements

_HEADS, _STEPS = 2, 3

#: The atoms registers keep a state for, each with how far its recurrence may stand from the 64-bit one: ten bits
#: of mantissa an operand for halves and TF32, eight for bfloat16, and f32's own for the split.
_ATOMS = {
    "mma_m16n8k16_f16_f32": 2e-3,
    "mma_m16n8k16_f16_f16": 2e-3,
    "mma_m16n8k16_bf16_f32": 8e-3,
    "mma_m16n8k8_tf32_f32": 2e-3,
    "mma_m16n8k8_tf32x3_f32": 2e-6,
}


def _turned_seed(text: str):
    """The recurrence of ``text`` from a seed tensor that keeps the value ahead of the key, where the state's cells
    stand key first: the seed is read at its own index."""
    from emmy.compiler.ir.expression import Var  # noqa: PLC0415
    from emmy.compiler.ir.loop.analysis import BodyAnalysis  # noqa: PLC0415
    from emmy.compiler.ir.loop.assembly import recurrence  # noqa: PLC0415
    from emmy.compiler.ir.stmt import Body, Load, Subroutine, parse_body  # noqa: PLC0415

    body = parse_body(text)
    ((write, scope),) = ((write, scope) for write, scope in BodyAnalysis.from_body(body).writes if write.output == "acc0")
    axes = {axis.name: axis for axis in scope.enclosing}
    cell = tuple(axes[entry.name] for entry in write.index[1:])
    head, key, value = (Var(axis.name) for axis in cell)
    return recurrence(body, "acc0", Subroutine("seed", cell, Body((Load(("seed",), "s", (head, value, key)),)), "seed"))


def _graph(
    n: int = 32, *, row_first: bool = False, seed_turned: bool = False, weight: str | None = None, batched: bool = False, weights=F32
) -> Graph:
    """A delta rule over ``_STEPS`` tokens: ``S = clamp(g) * S + k (v - k S) / 16``, every step's state stored.
    ``row_first`` keeps the state with its cells the other way round, the value ahead of the key: the same step.
    ``seed_turned`` keeps the state as it is and reads its seed from a tensor laid out the other way round.
    ``weight`` is the index of ``w`` in a step that is a product of a weight and the state instead,
    ``S = clamp(g) * S + w S / 16``, with ``a2`` the state's key and ``a4`` the product's, and
    ``weights`` its type.
    ``batched`` keeps the state, its seed and the output under a batch of one sequence, as a model does."""
    text = f"""
for a0 in 0..{_STEPS}:
  for a1 in 0..{_HEADS}:
    in0 = load g[a1, a0]
    v0 = maximum(0.0, in0)
    v1 = minimum(0.5, v0)
    for a2 in 0..{n}:
      in1 = load k[a1, a0, a2]
      v2 = 0.0625 * in1
      for a3 in 0..{n}:
        for a4 in 0..{n}:
          in2 = load k[a1, a0, a4]
          v3 = 0.0625 * in2
          v4 = load acc0[a0 - 1, a1, a4, a3]
          v5 = v3 * v4
          acc1 <- add(acc1, v5) over a4
        in3 = load v[a1, a0, a3]
        v6 = in3 - acc1
        v7 = v6 * v2
        v8 = load acc0[a0 - 1, a1, a2, a3]
        v9 = v1 * v8
        v10 = v7 + v9
        out[a0, a1, a2, a3] = v10
        acc0[a0, a1, a2, a3] = v10
"""
    if weight is not None:
        text = f"""
for a0 in 0..{_STEPS}:
  for a1 in 0..{_HEADS}:
    in0 = load g[a1, a0]
    v0 = maximum(0.0, in0)
    v1 = minimum(0.5, v0)
    for a2 in 0..{n}:
      for a3 in 0..{n}:
        for a4 in 0..{n}:
          in2 = load w[a1, {weight.format(last=n - 1)}]
          v4 = load acc0[a0 - 1, a1, a4, a3]
          v5 = in2 * v4
          acc1 <- add(acc1, v5) over a4
        v7 = 0.0625 * acc1
        v8 = load acc0[a0 - 1, a1, a2, a3]
        v9 = v1 * v8
        v10 = v7 + v9
        out[a0, a1, a2, a3] = v10
        acc0[a0, a1, a2, a3] = v10
"""
    if row_first:
        text = text.replace("a1, a4, a3]", "a1, a3, a4]").replace("acc0[a0 - 1, a1, a2, a3]", "acc0[a0 - 1, a1, a3, a2]")
        text = text.replace("acc0[a0, a1, a2, a3]", "acc0[a0, a1, a3, a2]")
    if batched:
        text = text.replace("acc0[a0 - 1, ", "acc0[a0 - 1, b, ").replace("acc0[a0, ", "acc0[a0, b, ").replace("out[a0, ", "out[a0, b, ")
        steps, *lines = text.strip().splitlines()
        text = "\n".join((steps, "  for b in 0..1:", *(f"  {line}" for line in lines)))
    body = _turned_seed(text) if seed_turned else recurrent(text, {"acc0": "s"})
    graph = Graph()
    shapes = {"g": (_HEADS, _STEPS), "k": (_HEADS, _STEPS, n), "s": (_HEADS, n, n), "v": (_HEADS, _STEPS, n)}
    if weight is not None:
        shapes = {"g": shapes["g"], "w": (_HEADS, n, n), "s": shapes["s"]}
    one = (1,) if batched else ()
    shapes["s"] = (*one, *shapes["s"])
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, weights if name == "w" else F32), node_id=name)
    graph.add_node(LoopOp(body=body), list(shapes), Tensor("out", (_STEPS, *one, _HEADS, n, n), F32), node_id="out")
    graph.inputs, graph.outputs = list(shapes), ["out"]
    return graph


def _row(n: int, atom: str = "mma_m16n8k16_f16_f32", **layout) -> dict:
    """A register row of the kernel whole: no cut, and no split across the sequence, whose pieces hold no state."""
    pins = {"FAST_MATH": True, "PLACE": "fuse", "WORK": "w2x1", "TILE": f"{atom}/f1x{n // 8}/k4"}
    return {**pins, **state_pins(_graph(n, **layout), {"REDUCE": "", "STAGE": "d1/reg"}, pins=pins)}


def _feed(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "g": rng.uniform(-0.2, 0.8, (_HEADS, _STEPS)).astype(np.float32),
        "k": (rng.standard_normal((_HEADS, _STEPS, n)) * 0.3).astype(np.float32),
        "s": (rng.standard_normal((_HEADS, n, n)) * 0.3).astype(np.float32),
        "v": (rng.standard_normal((_HEADS, _STEPS, n)) * 0.3).astype(np.float32),
    }


def _reference(feed: dict, *, row_first: bool = False) -> np.ndarray:
    state, out = feed["s"].astype(np.float64), []
    if row_first:  # the seed is read at the state's cells, the value ahead of the key
        state = state.transpose(0, 2, 1)
    for t in range(_STEPS):
        k, v = feed["k"][:, t].astype(np.float64) / 16, feed["v"][:, t].astype(np.float64)
        gate = np.clip(feed["g"][:, t].astype(np.float64), 0.0, 0.5)[:, None, None]
        read = np.einsum("hk,hkv->hv", k, state)
        state = k[:, :, None] * (v - read)[:, None, :] + gate * state
        out.append(state)
    return np.stack(out)


def _lifted(n: int, **layout) -> TileOp:
    """The kernel as lifted, which runs its steps itself, bound to its node's buffers as the schedule reads it."""
    graph = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph(n, **layout))
    (node,) = (node for node in graph.nodes.values() if isinstance(node.op, TileOp))
    return replace(node.op, outputs=dict(zip(node.buffer_names(), node.outputs, strict=True)))


def _one_step(n: int, **layout) -> TileOp:
    """The kernel lifted as one step of its state: the form registers keep the state of."""
    step = one_step(_lifted(n, **layout))
    assert step is not None, "the kernel can be launched once a step"
    return step


def test_the_steps_run_as_one_loop_and_the_state_has_no_store():
    """The kernel holds the step loop itself, so the launch takes no step coordinate; it stores the output every
    step and never the state; and the node keeps the output alone."""
    n = 32
    with pinned_knobs(_row(n)):
        compiled, kernels = compile_with_kernels(_graph(n), ctx=Context.from_target((12, 0)))
    (kernel,) = kernels.values()
    (step,) = _one_step(n).place.serial
    (loop,) = [stmt for stmt in statements(kernel, Loop) if stmt.axis.name == step.name]
    assert not kernel.serial and not statements(kernel, Write)
    assert {store.dst_buffer for store in statements(kernel, RegStore)} == {"out"}
    assert isinstance(loop.body[-1], FragmentApply) and loop.body[-1].in_place, "the state's fragments are overwritten last"
    assert [tensor.name for node in compiled.nodes.values() if node.id == "out" for tensor in node.outputs] == ["out"]


def test_the_row_and_the_column_are_what_the_step_does_with_a_cell_not_where_it_stands():
    """The step folds over the key, so the key is the state's column; a product takes the value from the state
    alone, so the value is its row. A state stored with the value ahead of the key has the same matrix: the same
    column and row, wherever its store keeps them."""
    for state in (_one_step(32).resident_state, _one_step(32, row_first=True).resident_state):
        # The output is stored head by key by value: its matrix does not follow the state's store.
        (out,) = state.outputs
        _, head, key, value = (entry.name for entry in out.write.index)
        assert state.matrix(out.write.index) == (2, 3)
        column, row = state.matrix(state.carry.index)
        assert (state.carry.index[column].name, state.carry.index[row].name) == (key, value) and state.batch == (head,)


def test_a_batch_of_one_is_no_cell_of_the_state():
    """A model keeps its state under a batch of one sequence, which every store reads at zero. Registers hold the same
    matrix, and the row lowers to one loop over the steps."""
    state = _one_step(32, batched=True).resident_state
    assert (len(state.carry.index), state.matrix(state.carry.index)) == (5, (3, 4))
    with pinned_knobs(_row(32, batched=True)):
        _, kernels = compile_with_kernels(_graph(32, batched=True), ctx=Context.from_target((12, 0)))
    (kernel,) = kernels.values()
    assert not statements(kernel, Write) and {store.dst_buffer for store in statements(kernel, RegStore)} == {"out"}


def test_a_value_that_does_not_read_the_column_is_computed_once():
    """``k S`` reads the state's row and no column, so it is one product for every column block of the state:
    its atom steps number the product's axis over ``atom_k``, not that times the column blocks."""
    n, atom = 32, ATOM_REGISTRY["mma_m16n8k16_f16_f32"]
    body = resident_walk(_one_step(n), atom, 2, 4).body
    assert len(list(body.iter_of_type(MmaSyncPtx))) == n // atom.atom_k
    # The same holds for a read of memory: ``g`` and ``v`` read no column, so each is one block, and ``k`` at the
    # state's column is a block for each.
    reads = [arg.buffer for stmt in body.iter_of_type(FragmentApply) for arg in stmt.args if arg.kind == GMEM]
    assert (reads.count("g"), reads.count("v")) == (1, 1) and reads.count("k") > n // atom.atom_n


def test_a_state_the_fragments_do_not_tile_is_not_offered():
    """Sixteen rows a warp and eight columns a fragment: a state of 24 rows has no register row, and the builder
    says why."""
    assert _one_step(24).resident_state is None
    with pytest.raises(Unresident, match="whole fragments"):
        resident_walk(_one_step(24), ATOM_REGISTRY["mma_m16n8k16_f16_f32"], 2, 4)


@pytest.mark.parametrize("name", _ATOMS)
def test_a_states_fragments_become_the_operands_of_the_atom_that_reads_them(name):
    """The repack is told which atom it serves: halves for a 16-bit one, each at that atom's own format, and the
    f32 elements as they are for a TF32 one. Left untold it packed halves for every atom, and a bfloat16 product
    read them as bfloat16."""
    atom = ATOM_REGISTRY[name]
    body = resident_walk(_one_step(32), atom, 2, 4).body
    repacks = list(body.iter_of_type(FragmentRepack))
    assert repacks and {repack.ab_dtype for repack in repacks} == {atom.ab_dtype}
    # An operand of 32-bit floats is the columns of one accumulator; a pair of halves takes two.
    assert {len(repack.srcs) for repack in repacks if repack.role == "a"} == {atom.atom_k // atom.atom_n}


def test_registers_offer_an_atom_that_rounds_the_state_under_its_gate_and_the_split_elsewhere():
    """The state and what it is multiplied by are f32. An atom of 16-bit operands rounds both, and a TF32 one reads ten
    bits of them, so each is offered where its gate allows, as at any product. Where TF32 is not allowed the catalog
    offers the split, which loses nothing. What a card's fragments can hold is the same whatever the gates say, and a
    row that names an atom gets it."""
    from emmy.compiler.ir.schedule.classic import ClassicProblem

    tile, ctx = _lifted(32), Context.from_target((12, 0))
    serial = launched(tile, "out")
    tiles = _resident_tiles(serial, ctx)
    assert {plan.atom.name for plan in tiles} >= {"mma_m16n8k16_f16_f32", "mma_m16n8k8_tf32_f32", "mma_m16n8k8_tf32x3_f32"}
    serial = serial.scheduled()

    def offered(row=None, **gates) -> set[str]:
        problem = ClassicProblem(serial, ctx, row=row or {}, state_stages=(Stage(transport="reg"),), state_tiles=tiles, **gates)
        return {kernel.state_tile.atom.name for kernel in problem.kernel_site.kernels if kernel.state_tile is not None}

    rounding = {"mma_m16n8k16_f16_f32", "mma_m16n8k16_bf16_f32"}
    assert offered(allow_tf32=False, allow_f32_as_bf16=False, allow_f16_accumulate=False) == {"mma_m16n8k8_tf32x3_f32"}
    assert offered(allow_tf32=True, allow_f32_as_bf16=True, allow_f16_accumulate=False) == {*rounding, "mma_m16n8k8_tf32_f32"}
    assert offered(allow_tf32=True, allow_f32_as_bf16=False) == {"mma_m16n8k8_tf32_f32"}
    (key,) = classic_state_tile_keys(serial)
    (split,) = (plan for plan in tiles if plan.atom.name == "mma_m16n8k8_tf32x3_f32" and plan.spell().endswith("/k4"))
    assert offered(row={key: split.spell()}, allow_tf32=True) >= {"mma_m16n8k8_tf32x3_f32"}


def test_a_state_times_a_16_bit_weight_takes_that_weights_atom_whatever_the_gates():
    """A product with a bfloat16 operand is a bfloat16 atom's, as anywhere else. A half would round the weight."""
    from emmy.compiler.ir.schedule.classic import ClassicProblem

    tile, ctx = _lifted(32, weight=_WEIGHTS["forward"], weights=BF16), Context.from_target((12, 0))
    serial = launched(tile, "out")
    states = {"state_stages": (Stage(transport="reg"),), "state_tiles": _resident_tiles(serial, ctx)}
    problem = ClassicProblem(serial.scheduled(), ctx, allow_tf32=False, allow_f16_accumulate=False, **states)
    offered = {kernel.state_tile.atom.name for kernel in problem.kernel_site.kernels if kernel.state_tile is not None}
    assert offered == {"mma_m16n8k16_bf16_f32", "mma_m16n8k8_tf32x3_f32"}


@requires_cuda
@pytest.mark.parametrize("atom", _ATOMS)
@pytest.mark.parametrize("n", [32, 64])
def test_a_state_in_registers_matches_the_recurrence(atom, n):
    with pinned_knobs(_row(n, atom)):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(n), ctx=Context.probe())
    backend = CudaBackend()
    for seed in (0, 1):
        feed = _feed(n, seed)
        got = np.asarray(backend.run(compiled, input_data=dict(feed))[0].outputs["out"], dtype=np.float64)
        np.testing.assert_allclose(got, _reference(feed), atol=_ATOMS[atom])


@requires_cuda
def test_a_state_under_a_batch_of_one_matches_the_recurrence():
    atom = "mma_m16n8k16_f16_f32"
    with pinned_knobs(_row(32, atom, batched=True)):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(32, batched=True), ctx=Context.probe())
    feed = _feed(32)
    got = CudaBackend().run(compiled, input_data={**feed, "s": feed["s"][None]})[0].outputs["out"]
    want = _reference(feed)
    np.testing.assert_allclose(np.asarray(got, dtype=np.float64).reshape(want.shape), want, atol=_ATOMS[atom])


@requires_cuda
def test_a_seed_tensor_keeps_its_own_layout_whatever_order_the_cells_of_the_state_stand_in():
    """The fragments are seeded from the seed tensor at the seed's own index, the block's rows and columns standing
    for the state's matrix. A seed tensor that keeps the value ahead of the key seeds the same state as one laid out
    as the state is."""
    atom = "mma_m16n8k16_f16_f32"
    with pinned_knobs(_row(32, atom, seed_turned=True)):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(32, seed_turned=True), ctx=Context.probe())
    feed = _feed(32)
    got = np.asarray(CudaBackend().run(compiled, input_data=dict(feed))[0].outputs["out"], dtype=np.float64)
    np.testing.assert_allclose(got, _reference(feed, row_first=True), atol=_ATOMS[atom])


@requires_cuda
def test_a_state_stored_with_its_row_ahead_of_its_column_runs_in_registers_too():
    atom = "mma_m16n8k16_f16_f32"
    with pinned_knobs(_row(32, atom, row_first=True)):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(32, row_first=True), ctx=Context.probe())
    feed = _feed(32)
    got = np.asarray(CudaBackend().run(compiled, input_data=dict(feed))[0].outputs["out"], dtype=np.float64)
    np.testing.assert_allclose(got, _reference(feed, row_first=True), atol=_ATOMS[atom])


#: A weight read straight from memory, and the same weight read with the state's key walked backwards.
_WEIGHTS = {"forward": "a2, a4", "backward": "{last} - a2, a4"}


@pytest.mark.parametrize("weight", _WEIGHTS)
def test_a_weight_whose_rows_walk_backwards_is_packed_from_its_own_block(weight):
    """A fragment's rows run forward from memory. A weight read with the key walked backwards strides its rows by
    minus its row length: the fragment loader takes no such read, so the product packs the weight from its own block,
    and the forward read stays a load straight from memory. The backward read built a load whose row stride was
    negative, which the statement refuses, and the compile ended."""
    n, atom = 32, ATOM_REGISTRY["mma_m16n8k16_f16_f32"]
    body = resident_walk(_one_step(n, weight=_WEIGHTS[weight]), atom, 2, 4).body
    direct = [(load.src_buffer, load.ldm) for load in body.iter_of_type(FragmentLoad)]
    assert direct == ([("w", n)] * (n // 8) * (n // atom.atom_k) if weight == "forward" else [])


@requires_cuda
@pytest.mark.parametrize("weight", _WEIGHTS)
def test_a_weight_whose_rows_walk_backwards_matches_on_the_gpu(weight):
    """Each spelling is right against its own reference and wrong against the other's: the backward read is no
    forward read in disguise."""
    n, atom = 32, "mma_m16n8k16_f16_f32"
    with pinned_knobs(_row(n, atom, weight=_WEIGHTS[weight])):
        compiled = Pipeline.build(CUDA_PASSES).run(_graph(n, weight=_WEIGHTS[weight]), ctx=Context.probe())
    rng = np.random.default_rng(0)
    feed = {"g": _feed(n)["g"], "w": (rng.standard_normal((_HEADS, n, n)) * 0.3).astype(np.float32), "s": _feed(n)["s"]}
    got = np.asarray(CudaBackend().run(compiled, input_data=dict(feed))[0].outputs["out"], dtype=np.float64)

    def reference(spelling: str) -> np.ndarray:
        w = feed["w"].astype(np.float64)[:, :: 1 if spelling == "forward" else -1]
        state, out = feed["s"].astype(np.float64), []
        for t in range(_STEPS):
            gate = np.clip(feed["g"][:, t].astype(np.float64), 0.0, 0.5)[:, None, None]
            state = np.einsum("hjk,hkv->hjv", w, state) / 16 + gate * state
            out.append(state)
        return np.stack(out)

    (other,) = set(_WEIGHTS) - {weight}
    np.testing.assert_allclose(got, reference(weight), atol=_ATOMS[atom])
    assert np.abs(got - reference(other)).max() > 10 * _ATOMS[atom]
