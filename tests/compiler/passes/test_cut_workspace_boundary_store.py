"""A placement cut leaves every kernel-boundary store of its pieces reading a value the piece defines.

The cut turns every call of the subroutine it stores into a load of the workspace, in the kernel's stores as in the
values that read it, and each piece is lifted again from its own body. A kernel-boundary store is not part of the
lifted term: ``TileOp.output_specs`` names its stored value as a plain string, reconstituted into a body at lowering.
Cutting a reduction the kernel stores WHOLE leaves that store reading the workspace alone, and a store that named a
value its piece no longer defines was rejected by the assembler a hundred errors deep in the fused W4A4 MLP kernel of
the Qwen3-8B-NVFP4 decode trunk, which cost that tune candidate its measurement.

The oracle is the cut's own postcondition, asked of the fragment it builds rather than at whichever arm lowers it:
every value a piece stores must be one its term defines.
"""

from __future__ import annotations

from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Accum, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, realize


def _lifted(body: str, inputs: dict[str, tuple[int, ...]], outputs: tuple[str, ...]) -> Node:
    """The kernel ``body`` spells, lifted: one node storing ``outputs``, a value per row each."""
    graph = Graph()
    for name, shape in inputs.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, dtype=F32), node_id=name)
    tensors = [Tensor(name, (8,), dtype=F32) for name in outputs]
    graph.add_node(LoopOp(body=parse_body(body)), list(inputs), outputs=tensors, node_id=outputs[0])
    graph.inputs, graph.outputs = list(inputs), list(outputs)
    graph = Pipeline.build(["tile/lift"]).run(graph)
    node = graph.nodes[outputs[0]]
    node.op = node.op.with_io(graph, node)
    return node


def _kernel() -> Node:
    """A two-output kernel over one input: a row sum, and the square of that sum.

    ``total`` is the reduction the kernel stores WHOLE — cutting it stores exactly the value one boundary store is
    written from — while ``squared`` keeps a second output reading it, so the piece that reads the workspace survives
    the cut with work of its own.
    """
    body = """
    for m in 0..8:
        for k in 0..32:
            cell = load x[m, k]
            total <- add(total, cell) over k
        squared = multiply(total, total)
        sum[m] = total
        square[m] = squared
    """
    return _lifted(body, {"x": (8, 32)}, ("sum", "square"))


def _defined(tile: TileOp) -> set[str]:
    """Every value the piece's term defines — its body lowered with NO stores spliced in, so the
    answer is what the kernel has to store FROM, never what a store happens to name."""
    names: set[str] = set()
    pending = list(tile.op.lower(frozenset(axis.name for axis in tile.place.free), (), tile.axes))
    while pending:
        stmt = pending.pop()
        names.update(stmt.defines())
        pending.extend(inner for body in stmt.nested() for inner in body)
    return names


def _reduces(seam) -> bool:
    return seam.target is not None and isinstance(seam.target.body.definitions[seam.target.result], Accum)


def test_a_cut_reduction_the_kernel_stores_whole_keeps_its_boundary_store_readable() -> None:
    node = _kernel()
    seams = [seam for seam in cuttable_seams(node.op) if _reduces(seam)]
    assert seams, "the reduction must be offered as a seam for this shape to arise"

    fragment = realize(node, (seams[0],))
    consumer = next(n for n in fragment.nodes.values() if isinstance(n.op, TileOp) and n.op.op.axis is None)
    assert len(consumer.outputs) == 2, "the piece that reads the workspace stores both outputs"

    defined = _defined(consumer.op)
    stored = {value for spec in consumer.op.output_specs for value in spec.write.values}
    assert stored <= defined, f"the consumer stores values its term never defines: {sorted(stored - defined)}"


def _stored_operand_kernel() -> Node:
    """A kernel that stores a buffer one of its subroutines reads: ``shifted = bias + Σ_k x`` is offered as a seam,
    which the sums over the rows repeat, and the kernel also stores ``bias`` as it read it. Cutting ``shifted`` moves
    its read of ``bias`` into the piece, and the piece that keeps the stores still reads ``bias`` for its own. A
    Qwen3.8 gated DeltaNet layer reaches this shape once earlier cuts leave a stored workspace read beside the value
    that reads it."""
    body = """
    for m in 0..8:
        for k in 0..32:
            cell = load x[m, k]
            total <- add(total, cell) over k
        bias = load b[m]
        shifted = add(bias, total)
        copy[m] = bias
        shift[m] = shifted
    for j in 0..4:
        for m in 0..8:
            for k in 0..32:
                cell = load x[m, k]
                total <- add(total, cell) over k
            bias = load b[m]
            shifted = add(bias, total)
            weight = load w[j, m]
            part = multiply(shifted, weight)
            mixed <- add(mixed, part) over m
        mix[j] = mixed
    """
    return _lifted(body, {"x": (8, 32), "b": (8,), "w": (4, 8)}, ("copy", "shift", "mix"))


def test_no_offered_cut_strands_a_store_of_a_value_its_subroutine_reads() -> None:
    node = _stored_operand_kernel()
    seams = cuttable_seams(node.op)
    assert any(_reduces(seam) for seam in seams), "the reduction stays offered"
    assert any(seam.target is not None and "b" in seam.target.buffers for seam in seams), "and so does the value that reads the bias"
    for seam in seams:
        fragment = realize(node, (seam,))
        for piece in (n.op for n in fragment.nodes.values() if isinstance(n.op, TileOp)):
            stored = {value for spec in piece.output_specs for value in spec.write.values}
            assert stored <= _defined(piece), f"{seam.spelling}: {piece.name} stores {sorted(stored - _defined(piece))} it never defines"
