"""An unrolled recurrence rolls into one kernel that carries its state, where fusion would have inlined it.

A chunked delta rule traces as a Python loop, so fused whole, chunk ``j``'s consumer re-derives every
earlier state. The fusion stage reads the chain of states instead: one step between two of them, the
steps one body at a stride, and replaces them with one kernel that carries the state.
The numerics are checked against eager PyTorch. Steps that are not one body at a stride, and chains
that re-derive no state when fused whole, stay available for ordinary fusion.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Loop
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, Pipeline
from tests.compiler.helpers import compile_with_kernels, requires_cuda, statements, text

_DELTA = """
import torch, torch.nn as nn
class Delta(nn.Module):
    # the inter-chunk half of a gated delta rule: S carried across chunks of C tokens
    def forward(self, q, k, v, g):
        B, T, D = q.shape
        C = {chunk}
        S = torch.zeros(B, D, D, dtype=q.dtype)
        outs = []
        for c in range(T // C):
            qc, kc, vc = q[:, c*C:(c+1)*C], k[:, c*C:(c+1)*C], v[:, c*C:(c+1)*C]
            gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]
            outs.append(qc @ S)
            S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc
        return {ret}
m = Delta()
m(torch.randn({b}, {t}, {d}), torch.randn({b}, {t}, {d}), torch.randn({b}, {t}, {d}), torch.randn({b}, {t}))
"""


def _delta(b: int = 2, t: int = 16, d: int = 8, chunk: int = 4, cat: bool = False) -> str:
    """The delta rule returning every chunk's output as its own tensor, or (``cat``) joined into one."""
    return _DELTA.format(b=b, t=t, d=d, chunk=chunk, ret="torch.cat(outs, 1)" if cat else "tuple(outs)")


def _carriers(graph) -> list[LoopOp]:
    return [node.op for node in graph.nodes.values() if isinstance(node.op, LoopOp) and node.op.body.carries]


@pytest.mark.parametrize(
    ("expression", "want"),
    [
        ("0.5*x*(1+torch.tanh(0.797*(x+0.044*x*x*x)))", lambda x: 0.5 * x * (1 + np.tanh(0.797 * (x + 0.044 * x * x * x)))),
        ("torch.tanh(torch.tanh(torch.tanh(torch.tanh(x))))", lambda x: np.tanh(np.tanh(np.tanh(np.tanh(x))))),
    ],
)
def test_a_chain_that_re_derives_no_state_fuses_without_carried_state(expression: str, want) -> None:
    from emmy.compiler.backend.numpy import NumpyBackend

    graph, _, _ = graph_from_code(f"x=torch.randn(8);{expression}")
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    kernels = [node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp)]
    assert len(kernels) == 1 and not _carriers(fused)

    x = np.linspace(-2, 2, 8, dtype=np.float32)
    backend = NumpyBackend()
    got = next(iter(backend.run(backend.compile(fused), input_data={"x": x})[0].outputs.values()))
    np.testing.assert_allclose(got, want(x), rtol=1e-6, atol=1e-6)


def test_an_unrolled_delta_rule_rolls_into_one_kernel_that_carries_its_state() -> None:
    graph, _, _ = graph_from_code(_delta())
    graph = Pipeline.build(LOOP_PASSES).run(graph)

    (rolled,) = _carriers(graph)
    (steps,) = (stmt for stmt in rolled.body if isinstance(stmt, Loop))
    # Four chunks: the last chunk's state is never read, so three steps are carried.
    assert steps.axis.extent.as_static() == 3 and list(steps.carries) == [carry.name for carry in rolled.body.carries]
    # Every input is read at a step-relative offset, and the state is stored once per step.
    states = {carry.name for carry in rolled.body.carries}
    assert all(steps.axis.name in load.index[1].free_vars() for load in rolled.body.loads if load.input not in states)
    (store,) = rolled.outputs
    # Each consumer reads ONE stored step: nothing re-derives an earlier state.
    readers = [node.op for node in graph.nodes.values() if isinstance(node.op, LoopOp) and store in node.inputs]
    reads = sorted(load.index[0].value for op in readers for load in op.body.loads if load.input == store)
    assert reads == [0, 1, 2] and all(len(op.body.accums) == 1 for op in readers)


def test_a_step_with_a_float_offset_rolls() -> None:
    """The literal abstraction lifts integer anchors alone: a step's float offset (an epsilon the normal form spells
    inside the sum) stays as spelled instead of truncating to an integer, so the first step advanced zero times is
    still the first step and the chain rolls."""
    code = _delta().replace("S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc", "S = S * torch.exp(gc) + kc.transpose(1, 2) @ vc + 1e-3")
    graph, _, _ = graph_from_code(code)
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    assert len(_carriers(graph)) == 1


def _run(graph) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {}
    for node in graph.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp):
            tensor = node.outputs[0]
            shape = tuple(dim.as_static() for dim in tensor.shape)
            fill = rng.standard_normal(shape) * 0.5 if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[tensor.name] = fill.astype(np.float32)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, TileOp):
            # The serial axis is the outermost loop of the closed program, so a read one launch
            # back sees every cell the previous step stored.
            loop = LoopOp(body=node.op.loop_body)
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(loop, arrays, shapes)
            arrays.update(zip(loop.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    return arrays


def _chunks(arrays: dict[str, np.ndarray]) -> np.ndarray:
    names = sorted((name for name in arrays if name.startswith("matmul")), key=lambda name: int(name.split("_")[1]) if "_" in name else 0)
    return np.concatenate([arrays[name] for name in names], axis=1)


@pytest.mark.parametrize(("b", "t", "d", "chunk"), [(1, 6, 4, 2), (2, 16, 8, 4)])
def test_the_rolled_kernel_matches_eager(b: int, t: int, d: int, chunk: int) -> None:
    graph, _, (module, _, _) = graph_from_code(_delta(b, t, d, chunk))
    graph = Pipeline.build(["tile/lift"], select=["lift"]).run(Pipeline.build(LOOP_PASSES).run(graph))
    assert sum(node.op.carries for node in graph.nodes.values() if isinstance(node.op, TileOp)) == 1

    arrays = _run(graph)

    reference = torch.cat(module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))), 1).numpy()
    np.testing.assert_allclose(_chunks(arrays), reference, rtol=1e-4, atol=1e-5)


_SINKHORN = """
import torch, torch.nn as nn
class Sinkhorn(nn.Module):
    # alternating row and column normalization, from a softmax rather than a zero state
    def forward(self, scores):
        x = torch.softmax(scores, dim=-1)
        for _ in range({iters}):
            x = x / x.sum(-1, keepdim=True)
            x = x / x.sum(-2, keepdim=True)
        return x
m = Sinkhorn()
m(torch.randn({n}, {r}, {c}))
"""

_PREFIX = """
import torch, torch.nn as nn
class Prefix(nn.Module):
    # row k of the output is the sum of the first k + 1 rows of the input plus the row before it: an
    # in-place chain that reads its state a row back, and whose masks and reduction extents grow by
    # one each step
    def forward(self, x):
        out = torch.zeros({t}, {d})
        for k in range(1, {t}):
            out = out.clone()
            out[k] = x[:k + 1].sum(0) + out[k - 1]
        return out
m = Prefix()
m(torch.randn({t}, {d}))
"""


def _lifted_output(code: str, *inputs: str) -> tuple[np.ndarray, np.ndarray]:
    """The program's output through the rolled kernel, run as Loop IR after the lift, beside eager."""
    graph, _, (module, _, _) = graph_from_code(code)
    graph = Pipeline.build(["tile/lift"], select=["lift"]).run(Pipeline.build(LOOP_PASSES).run(graph))
    assert sum(node.op.carries for node in graph.nodes.values() if isinstance(node.op, TileOp)) == 1
    arrays = _run(graph)
    reference = module(*(torch.from_numpy(arrays[name]) for name in inputs)).numpy()
    (out,) = graph.outputs
    return arrays[out].reshape(reference.shape), reference


def test_a_recurrence_from_a_traced_state_with_alternating_steps_rolls_and_matches_eager() -> None:
    """Sinkhorn: the state is the softmax rather than zeros, so the seed is a buffer the rolled
    kernel reads before its first step, and a row step and a column step alternate, so the step
    the chain repeats is two states long. Unrolled and fused, every step would re-derive every
    earlier one through two reductions: the binding blowup the splicer's cap was written for."""
    graph, _, _ = graph_from_code(_SINKHORN.format(iters=4, n=2, r=3, c=3))
    (rolled,) = _carriers(Pipeline.build(LOOP_PASSES).run(graph))
    (steps,) = (stmt for stmt in rolled.body if isinstance(stmt, Loop))
    (carry,) = rolled.body.carries
    assert steps.axis.extent.as_static() == 4 and isinstance(carry.seed, str), "four two-state steps from the softmax"

    got, reference = _lifted_output(_SINKHORN.format(iters=4, n=2, r=3, c=3), "scores")
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)


def test_a_chain_whose_masks_and_extents_grow_with_the_step_rolls_and_matches_eager() -> None:
    """The step's mask bounds are literals that advance by one each step, and its reduction covers
    one more row: the rolled loop runs at the widest extent and skips past each step's own bound."""
    graph, _, _ = graph_from_code(_PREFIX.format(t=6, d=4))
    (rolled,) = _carriers(Pipeline.build(LOOP_PASSES).run(graph))
    assert any(isinstance(stmt, Loop) and stmt.carries for stmt in rolled.body)

    got, reference = _lifted_output(_PREFIX.format(t=6, d=4), "x")
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)


_INVERSE = """
import torch, torch.nn as nn
class Inverse(nn.Module):
    # forward substitution, a row a step: the inverse of a unit lower triangular matrix, as a chunked
    # gated delta rule computes it. A step reads rows of its state above the one it writes.
    def forward(self, a):
        a = a.tril(-1)
        for i in range(1, {n}):
            row = a[..., i, :i].clone()
            sub = a[..., :i, :i].clone()
            a = a.clone()
            a[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        return a + torch.eye({n})
m = Inverse()
m(torch.randn(2, {n}, {n}) * 0.1)
"""


def test_a_scan_whose_states_only_the_next_step_reads_stores_the_last_one_alone() -> None:
    """Nothing reads a row substitution's state but the next row's, so the rolled kernel's store has the
    state's shape, with no step axis: each step stores over the last one's."""
    graph, _, _ = graph_from_code(_INVERSE.format(n=8))
    rolled = Pipeline.build(LOOP_PASSES).run(graph)
    ((scan, store),) = ((node.op, node.outputs) for node in rolled.nodes.values() if isinstance(node.op, LoopOp) and node.op.body.carries)
    (steps,) = (stmt for stmt in scan.body if isinstance(stmt, Loop))
    assert steps.axis.extent.as_static() > 2, "the rows between the first step's and the reader's roll"
    assert [tuple(dim.as_static() for dim in tensor.shape) for tensor in store] == [(2, 8, 8)]

    got, reference = _lifted_output(_INVERSE.format(n=8), "a")
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)


_NESTED = """
import torch, torch.nn as nn
class Delta(nn.Module):
    # a chunked delta rule whose step solves its chunk by forward substitution, a row a step: a recurrence over
    # the rows of a chunk inside the step of the recurrence over the chunks
    def forward(self, q, k, v, g, s0):
        C = {chunk}
        S = s0
        eye = torch.eye(C, dtype=q.dtype)
        outs = []
        for c in range(q.shape[1] // C):
            qc, kc, vc = q[:, c*C:(c+1)*C], k[:, c*C:(c+1)*C], v[:, c*C:(c+1)*C]
            gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]
            inv = -(kc @ kc.transpose(1, 2)).tril(-1)
            for i in range(1, C):
                row = inv[:, i, :i].clone()
                sub = inv[:, :i, :i].clone()
                inv[:, i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
            u = (inv + eye) @ (vc - kc @ S)
            outs.append(qc @ S + (qc @ kc.transpose(1, 2)).tril() @ u)
            S = S * torch.exp(gc) + kc.transpose(1, 2) @ u
        return torch.cat(outs, 1), S
m = Delta()
m(torch.randn(1, {t}, {d}), torch.randn(1, {t}, {d}), torch.randn(1, {t}, {d}), torch.randn(1, {t}), torch.randn(1, {d}, {d}))
"""


def test_a_recurrence_inside_the_step_of_another_rolls_into_one_kernel_and_matches_eager() -> None:
    """The rows of a chunk roll first, into a kernel that carries the solve from a seed the chunk computes. The
    chunks then roll over steps that each hold that kernel: one kernel carries both states, stores the seed of
    the inner one ahead of its rows, and starts it from that seed at every chunk."""
    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=8, chunk=8))
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    (rolled,) = _carriers(graph)
    (chunks,) = (loop for loop in rolled.body if isinstance(loop, Loop) and loop.carries)
    (rows,) = (loop for loop in statements(rolled, Loop) if loop.carries and loop is not chunks)
    (inner,) = (carry for carry in rolled.body.carries if carry.seed in rolled.outputs)
    assert (chunks.axis.extent.as_static(), rows.axis.extent.as_static()) == (4, 5), "every chunk a step, and the rows between"
    assert text(rolled.body).index(f"{inner.seed}[") < text(rolled.body).index(f"seed {inner.seed}")

    rng = np.random.default_rng(0)
    arrays = {}
    for node in graph.nodes.values():
        if isinstance(node.op, InputOp | ConstantOp):
            shape = tuple(dim.as_static() for dim in node.outputs[0].shape)
            fill = rng.standard_normal(shape) * 0.3 if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[node.outputs[0].name] = fill.astype(np.float32)
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        if isinstance(node.op, LoopOp):
            shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
            result = execute_loop_op_cpp(node.op.expanded, arrays, shapes)
            arrays.update(zip(node.op.outputs, result if isinstance(result, tuple) else (result,), strict=True))

    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for name, want in zip(graph.outputs, reference, strict=True):
        np.testing.assert_allclose(arrays[name], want.numpy(), rtol=1e-4, atol=1e-5)


def test_the_lift_cuts_a_recurrence_out_of_the_step_of_another_and_matches_eager() -> None:
    """A Tile kernel's term is one step, so it holds no loop that carries a state. The rows read nothing the chunks
    carry: one kernel stores their seed for every chunk, one carries them with the chunk among the state's cells,
    and the kernel that carries the chunks reads the state each chunk's rows end with."""
    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=8, chunk=8))
    graph = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph)

    rows, chunks = (
        node.op for node_id in graph.topological_order() if isinstance((node := graph.nodes[node_id]).op, TileOp) and node.op.carries
    )
    assert [axis.extent.as_static() for axis in (*rows.place.serial, *chunks.place.serial)] == [5, 4]
    (seed,) = (carry.seed for carry in rows.loop_body.carries)
    assert graph.buffer(seed).shape[0].as_static() == 4, "the seed of every chunk"
    assert not graph.buffer_users(seed) - {node_id for node_id, node in graph.nodes.items() if node.op is rows}

    arrays = _run(graph)
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for name, want in zip(graph.outputs, reference, strict=True):
        np.testing.assert_allclose(arrays[name].reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_a_recurrence_inside_the_step_of_another_matches_eager_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_NESTED.format(t=32, d=8, chunk=8))
    rng = np.random.default_rng(0)
    arrays = {
        tensor.name: (rng.standard_normal(tuple(dim.as_static() for dim in tensor.shape)) * 0.3).astype(np.float32)
        for tensor in map(graph.buffer, graph.inputs)
    }

    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(CUDA_PASSES).run(graph), arrays)

    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "s0")))
    for got, want in zip(result.outputs.values(), reference, strict=True):
        np.testing.assert_allclose(np.asarray(got).reshape(want.shape), want.numpy(), rtol=1e-4, atol=1e-5)


def test_steps_that_are_not_one_body_at_a_stride_do_not_roll() -> None:
    """The second chunk decays by a different tensor, so its step is not the first step read one
    stride later. Rolling it would fold ``h`` where the program said ``g``."""
    code = (
        _delta()
        .replace("def forward(self, q, k, v, g):", "def forward(self, q, k, v, g, h):")
        .replace("gc = g[:, c*C:(c+1)*C].sum(1)[:, None, None]", "gc = (g if c % 2 == 0 else h)[:, c*C:(c+1)*C].sum(1)[:, None, None]")
        .replace("torch.randn(2, 16))", "torch.randn(2, 16), torch.randn(2, 16))")
    )
    graph, _, _ = graph_from_code(code)

    assert not _carriers(Pipeline.build(LOOP_PASSES).run(graph))


def _read_at(offset: int, scale: str = "g") -> str:
    return f"for a0 in 0..4:\n  in0 = load x[a0 + {offset}]\n  in1 = load {scale}[0]\n  v0 = in0 * in1\n  out[a0] = v0"


def test_the_proof_gives_how_far_each_integer_moves_and_names_what_differs() -> None:
    """Programs are one step where every integer of the first moves as far again in each later one. The proof gives
    the first program at any step, and says which integer or which buffer keeps a program from being one."""
    from importlib import import_module

    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.pipeline import RuleSkipped

    roll = import_module("emmy.compiler.pipeline.passes.loop.fusion._recurrence")
    steps = [LoopOp(body=parse_body(_read_at(4 * index))).body for index in range(3)]
    proved = roll.prove(*steps)
    assert proved.moving == [(0, 4)] and proved.steps == 3
    assert LoopOp(body=proved.at(2)).body.structural_key(structural=False) == steps[2].structural_key(structural=False)
    assert "4 * `step`" in str(LoopOp(body=proved.at("step", 3)).body)
    with pytest.raises(RuleSkipped, match="step 2 .* an integer of step 2 is 9, where 0 moving 4 a step gives 8"):
        roll.prove(steps[0], steps[1], LoopOp(body=parse_body(_read_at(9))).body)
    with pytest.raises(RuleSkipped, match=r"step 1 reads \['h'\] where step 0 reads \['g'\]"):
        roll.prove(steps[0], LoopOp(body=parse_body(_read_at(4, "h"))).body)


_GATED_DELTA_RULE = """
import torch, torch.nn as nn
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
class GatedDeltaRule(nn.Module):
    def forward(self, q, k, v, g, beta):
        out, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=4, use_qk_l2norm_in_kernel=True)
        return out
m = GatedDeltaRule()
m(torch.randn(1, 16, 2, 8), torch.randn(1, 16, 2, 8), torch.randn(1, 16, 2, 8), -torch.rand(1, 16, 2), torch.rand(1, 16, 2))
"""


def test_the_chunked_gated_delta_rule_of_a_real_model_rolls_and_matches_eager() -> None:
    """Qwen3.5's own chunk rule. Its step contracts over the previous state (``k_cumdecay @ S``),
    its zero state enters the first step through a broadcast that belongs to the step, and it keeps
    a second buffer per step (``v_new``) beside the state. Run as Loop IR, where a carrier executes
    as it is spelled."""
    graph, _, (module, _, _) = graph_from_code(_GATED_DELTA_RULE)
    graph = Pipeline.build(LOOP_PASSES).run(graph)

    (rolled,) = _carriers(graph)
    assert len(rolled.outputs) == 2 and any(isinstance(stmt, Loop) and stmt.carries for stmt in rolled.body)

    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {}
    for node_id in graph.topological_order():
        node = graph.nodes[node_id]
        shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
        if isinstance(node.op, InputOp | ConstantOp):
            (shape,) = shapes.values()
            fill = rng.random(shape) if isinstance(node.op, InputOp) else np.full(shape, node.op.value)
            arrays[node.outputs[0].name] = fill.astype(np.float32)
        elif isinstance(node.op, LoopOp):
            result = execute_loop_op_cpp(node.op.expanded, arrays, shapes)
            arrays.update(zip(node.op.outputs, result if isinstance(result, tuple) else (result,), strict=True))
    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g", "beta"))).numpy()
    (out,) = graph.outputs
    np.testing.assert_allclose(arrays[out].reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)


def test_the_rolled_kernel_lowers_to_one_launch_per_step() -> None:
    """The serial axis reaches the CUDA op as a runtime ``int`` and a launch count; the body holds
    no loop over it and reads the previous step behind the guard."""
    graph, _, _ = graph_from_code(_delta())
    lowered, kernels = compile_with_kernels(graph, ctx=Context.from_target((9, 0)))

    ((node_id, step),) = ((node_id, node.op) for node_id, node in lowered.nodes.items() if isinstance(node.op, CudaOp) and node.op.serial)
    ((axis, launches),) = step.serial
    assert launches == 3 and axis in step.runtime_args
    assert not [loop for loop in statements(kernels[node_id], Loop) if loop.axis.name == axis]
    assert axis in text(kernels[node_id]), "the body reads the step it runs"
    assert f"0 < {axis} ? {axis} - 1 : 0" in text(kernels[node_id])  # the comparison in its canonical form


@requires_cuda
@pytest.mark.xdist_group("cuda")
def test_the_rolled_kernel_matches_eager_on_the_gpu() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import pinned_knobs  # noqa: PLC0415

    graph, _, (module, _, _) = graph_from_code(_delta(cat=True))
    rng = np.random.default_rng(0)
    arrays = {name: (rng.standard_normal((2, 16) if name == "g" else (2, 16, 8)) * 0.5).astype(np.float32) for name in ("q", "k", "v", "g")}

    # The schedule is the prior's, and the numbers are held to f32: fast math off, since under it a pick may keep
    # the state in registers behind an atom that reads ten bits of each operand.
    with pinned_knobs({"FAST_MATH": False}):
        result, _ = run_program(Pipeline.build(CUDA_PASSES).run(graph), arrays)

    reference = module(*(torch.from_numpy(arrays[name]) for name in ("q", "k", "v", "g"))).numpy()
    (out,) = result.outputs.values()
    np.testing.assert_allclose(np.asarray(out).reshape(reference.shape), reference, rtol=1e-4, atol=1e-5)
