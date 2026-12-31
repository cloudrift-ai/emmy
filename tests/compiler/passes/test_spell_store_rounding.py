"""``loop/lowering/090_spell_store_rounding`` — a narrowing store's rounding becomes a statement.

The rule that used to live in the fusion splicer, where it was reconstructed from ``Op.source``
provenance and therefore disagreed between an in-process compile and one resumed from serialized
IR. It is a value fact now, so fusion preserves it without knowing it exists.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from emmy.compiler.context import Context
from emmy.compiler.dtype import F16, F32, DataType
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import Accum, Assign, LoopOp, Write
from emmy.compiler.ir.stmt import Body, parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import TILE_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import rootmost_cuts

_RULE = "090_spell_store_rounding"


def _names(stmt) -> tuple[str, ...]:
    """The names an ``Assign``'s value reads as direct operands (a bare-name value is its one operand)."""
    operands = (stmt.value,) if isinstance(stmt.value, Var) else stmt.value.operands
    return tuple(operand.name for operand in operands)


def _is_copy(stmt) -> bool:
    """An ``Assign`` that copies one name: an alias (a bare name) or a typed ``copy`` that spells a rounding."""
    if not isinstance(stmt, Assign):
        return False
    op = stmt.value.operation
    return isinstance(stmt.value, Var) or (op is not None and op.name == "copy" and len(stmt.value.operands) == 1)


def _reduce_kernel() -> LoopOp:
    """``out[a0] = sum_k x[a0, k]`` — the accumulator is unstamped, so it accumulates in f32."""
    return LoopOp(
        body=parse_body(
            """
            for a0 in 0..4:
                for k in 0..16:
                    value = load x[a0, k]
                    acc <- add(acc, value)
                out[a0] = acc
            """
        ),
    )


def _pointwise_kernel() -> LoopOp:
    """``out[a0] = exp(x[a0])`` — an Assign already carries its input's width."""
    return LoopOp(
        body=parse_body(
            """
            for a0 in 0..4:
                value = load x[a0]
                activated = exp(value)
                out[a0] = activated
            """
        ),
    )


def _copy_kernel(source: str, output: str) -> LoopOp:
    return LoopOp(
        body=parse_body(
            f"""
            for a0 in 0..4:
                value = load {source}[a0]
                {output}[a0] = value
            """
        ),
    )


def _add_kernel(left: str, right: str, output: str) -> LoopOp:
    return LoopOp(
        body=parse_body(
            f"""
            for a0 in 0..4:
                left = load {left}[a0]
                right = load {right}[a0]
                sum = add(left, right)
                {output}[a0] = sum
            """
        ),
    )


def _private_reduction_graph(*, public_copy: bool) -> Graph:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 16), F16), node_id="x")
    graph.add_node(InputOp(), [], Tensor("residual", (4,), F16), node_id="residual")
    graph.add_node(
        _reduce_kernel().rename_buffers({"out": "stage"}),
        ["x"],
        Tensor("stage", (4,), F16, transient=True),
        node_id="stage",
    )
    if public_copy:
        graph.add_node(_copy_kernel("stage", "rounded"), ["stage"], Tensor("rounded", (4,), F16), node_id="rounded")
        graph.add_node(
            _add_kernel("rounded", "residual", "out"),
            ["rounded", "residual"],
            Tensor("out", (4,), F16),
            node_id="out",
        )
    else:
        graph.add_node(
            _add_kernel("stage", "residual", "rounded"),
            ["stage", "residual"],
            Tensor("rounded", (4,), F16),
            node_id="rounded",
        )
        graph.add_node(ElementwiseOp("negative"), ["rounded"], Tensor("out", (4,), F16), node_id="out")
    graph.inputs = ["x", "residual"]
    graph.outputs = ["out"]
    return graph


def _run(kernel: LoopOp, out: Tensor, *, input_shape: tuple = (4, 16), consumed: bool = True) -> LoopOp:
    """Compile ``kernel`` writing ``out``. ``consumed`` puts a reader downstream — only then can
    fusion delete the store, which is the whole reason to spell its rounding."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", input_shape, F16), node_id="x")
    graph.add_node(kernel, ["x"], out, node_id="out")
    if consumed:
        graph.add_node(ElementwiseOp("negative"), ["out"], replace(out, name="reader"), node_id="reader")
    graph.outputs = ["reader" if consumed else "out"]
    return Pipeline.build(["loop/lowering"], select=[_RULE]).run(graph).nodes["out"].op


def _conversions(op: LoopOp) -> list[DataType]:
    """The roundings ``op`` spells, read off the kernel written out: the kernel itself holds them in a subroutine."""
    return [s.dtype for s in op.written_out().body.iter() if _is_copy(s) and s.dtype is not None]


def test_narrowing_store_to_a_real_buffer_spells_its_rounding() -> None:
    """f32 accumulator, f16 destination: the store rounds, so the rounding becomes a stmt."""
    op = _run(_reduce_kernel(), Tensor("out", (4,), F16)).written_out()
    assert _conversions(op) == [F16]
    write = next(s for s in op.body.iter() if isinstance(s, Write))
    converted = next(s for s in op.body.iter() if _is_copy(s))
    accum = next(s for s in op.body.iter() if isinstance(s, Accum))
    assert write.value == converted.name  # the store reads the rounded value...
    assert _names(converted) == (accum.name,)  # ...which converts the accumulator


def test_transient_buffer_spells_nothing() -> None:
    """A buffer the source program never materialized has no rounding to preserve."""
    op = _run(_reduce_kernel(), Tensor("out", (4,), F16, transient=True))
    assert _conversions(op) == []


def test_matching_dtype_spells_nothing() -> None:
    """An f32 destination is already the accumulation width."""
    op = _run(_reduce_kernel(), Tensor("out", (4,), F32))
    assert _conversions(op) == []


def test_non_accumulator_value_spells_nothing() -> None:
    """An ``Assign`` chain carries its inputs' width — narrowing it would INVENT a rounding."""
    op = _run(_pointwise_kernel(), Tensor("out", (4,), F16), input_shape=(4,))
    assert _conversions(op) == []


@pytest.mark.parametrize("dtype", [F16, F32])
def test_rule_is_idempotent(dtype: DataType) -> None:
    """The rewritten store reads an Assign, so a second scan finds nothing to do."""
    once = _run(_reduce_kernel(), Tensor("out", (4,), dtype))
    twice = _run(once, Tensor("out", (4,), dtype))
    assert _conversions(twice) == _conversions(once)


def test_unconsumed_store_spells_nothing() -> None:
    """Nothing reads it, so no fusion can delete the Write that already rounds.

    Spelling it there would give a bare reduce a one-statement projection it did not have — a
    cuttable PLACE seam, which a cold fork took, splitting an f16 ``sum`` into the reduce writing
    f32 to a workspace plus a second kernel doing only the convert.
    """
    op = _run(_reduce_kernel(), Tensor("out", (4,), F16), consumed=False)
    assert _conversions(op) == []


def test_public_copy_of_private_reduction_keeps_its_rounding_through_placement() -> None:
    """A decomposition's private accumulator reaches its public f16 boundary through a copy."""
    graph = _private_reduction_graph(public_copy=True)

    fused = Pipeline.build(["loop/lowering", "loop/fusion"]).run(graph)
    kernel = next(node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    assert _conversions(kernel) == [F16]

    with pinned_knobs(rootmost_cuts(graph, Context.from_target((7, 0)))):
        placed = Pipeline.build(TILE_PASSES).run(graph, ctx=Context.from_target((7, 0)))
    tiles = [node.op for node in placed.nodes.values() if isinstance(node.op, TileOp)]
    consumer = next(tile for tile in tiles if "out" in tile.outputs)
    [producer] = [tile for tile in tiles if tile is not consumer]
    copies = [stmt.dtype for stmt in Body(consumer.op.lower()).iter() if _is_copy(stmt)]
    # The rounding is part of the reduction's value: the piece stores it rounded, and its reader converts nothing.
    assert [tensor.dtype for tensor in producer.outputs.values()] == [F16]
    assert copies == []


def test_public_computation_from_private_reduction_stays_full_width() -> None:
    """A private reduction used by public computation is not itself a rounding boundary."""
    fused = Pipeline.build(["loop/lowering", "loop/fusion"]).run(_private_reduction_graph(public_copy=False))
    kernel = next(node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    assert _conversions(kernel) == []


def test_a_reshaped_matmul_result_keeps_its_rounding_into_the_next_matmul() -> None:
    """``(x @ w).reshape(...) @ v`` in f16: composing the reshape into the second matmul's operand map
    deletes the public f16 result, so the first matmul's transient reduce becomes its only storage.
    That buffer's rounding is the source program's, and the fused kernel keeps it."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline import LOOP_PASSES

    code = (
        "torch.matmul(torch.matmul(torch.randn(8, 16, dtype=torch.float16), torch.randn(16, 32, dtype=torch.float16))"
        ".reshape(16, 16), torch.randn(16, 8, dtype=torch.float16))"
    )
    lowered = Pipeline.build(LOOP_PASSES).run(graph_from_code(code)[0], ctx=Context.from_target((12, 0)))
    (kernel,) = [node.op for node in lowered.nodes.values() if isinstance(node.op, LoopOp)]
    assert F16 in _conversions(kernel.written_out())
