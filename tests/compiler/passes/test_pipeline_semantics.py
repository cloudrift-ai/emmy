"""Tests for the compile pipeline: decomposition → optimization → fusion → extract.

After the pipeline, every primitive op is inside a LoopOp. Reductions
live as ``Accum + Accum`` on the LoopOp; elementwise ops as
``Assign``; final output as a ``Write``.

Structural fixtures also have a matching ``*_correctness`` test that runs
the pre-pipeline graph and the post-pipeline graph through ``NumpyBackend``
(now that ``LoopOp.forward`` can execute fused kernels) and compares the
outputs — this validates the full decomposition+optimization+fusion chain
preserves semantics without needing a GPU.
"""

from dataclasses import replace

import numpy as np

from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.loop import Accum, Assign, LoopOp, Write
from emmy.compiler.ir.loop.assembly import recurrences
from emmy.compiler.ir.tensor.ir import ElementwiseOp, ReduceOp, ScanOp
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, TILE_PASSES, Pipeline
from emmy.compiler.pipeline.knob import family_value
from emmy.compiler.pipeline.passes.tile._fromloop import running_sums
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, reduce_axis_names, statements

_backend = NumpyBackend()
rng = np.random.default_rng(0)


def _compile(graph: Graph) -> Graph:
    return Pipeline.build(LOOP_PASSES).run(graph)


def _fully_rewrite(graph: Graph) -> Graph:
    """Apply the full pass chain (decomposition → optimization → fusion)."""
    return _compile(graph)


def _run(graph: Graph, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return _backend.run(_backend.compile(graph), input_data=inputs)[0].outputs


def _assert_pipeline_preserves_semantics(make_graph, inputs, *, rtol=1e-5, atol=1e-5):
    """Numpy-execute the original graph and the rewritten graph; outputs must match."""
    before = _run(make_graph(), inputs)
    after = _run(_fully_rewrite(make_graph()), inputs)
    bvals, avals = list(before.values()), list(after.values())
    assert len(bvals) == len(avals)
    for i, (b, a) in enumerate(zip(bvals, avals, strict=True)):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=f"output[{i}]")


def _input(g: Graph, name: str, shape: tuple) -> str:
    return g.add_node(op=InputOp(), inputs=[], output=Tensor(name, shape), node_id=name)


def _spine(value, out=None):
    """The shape of every maximal sum in ``value``, outermost first: its sorted literal coefficients and its offset, one
    entry per affine region (additions, subtractions, negations and literal scales), the analog of one sum statement.
    A term below a non-affine operation (``exp(-x)``) is its own region."""
    out = [] if out is None else out
    op = value.operation
    name = op.name if op is not None else None
    scaled = name == "multiply" and any(isinstance(operand, Literal) for operand in value.operands)
    if name in ("add", "subtract", "negative") or scaled:
        terms: list = []
        offset = _terms(value, 1.0, terms)
        out.append((tuple(sorted(coefficient for coefficient, _ in terms)), offset))
        for _, leaf in terms:
            _spine(leaf, out)
    else:
        for child in value.children():
            _spine(child, out)
    return out


def _terms(value, scale: float, terms: list) -> float:
    """Collect ``value``'s affine terms as ``(coefficient, leaf)`` under ``scale``; the literal offset is returned."""
    if isinstance(value, Literal):
        return scale * float(value.value)
    op = value.operation
    name = op.name if op is not None else None
    operands = value.operands
    if name == "add":
        return sum(_terms(operand, scale, terms) for operand in operands)
    if name == "subtract":
        return _terms(operands[0], scale, terms) + _terms(operands[1], -scale, terms)
    if name == "negative":
        return _terms(operands[0], -scale, terms)
    if name == "multiply" and any(isinstance(operand, Literal) for operand in operands):
        literal, other = sorted(operands, key=lambda operand: not isinstance(operand, Literal))
        return _terms(other, scale * float(literal.value), terms)
    terms.append((scale, value))
    return 0.0


def _operations(body) -> list[str]:
    """The elementwise operations a body computes beyond its sums: every operation node of an ``Assign`` or ``Accum``
    value that is not part of an affine region (an addition, a subtraction, a negation, a literal scale)."""
    names = []
    for stmt in body.iter():
        if not isinstance(stmt, (Assign, Accum)):
            continue
        for node in stmt.value.subterms():
            op = node.operation
            if op is None or op.name in ("add", "subtract", "negative"):
                continue
            if op.name == "multiply" and any(isinstance(operand, Literal) for operand in node.operands):
                continue
            names.append(op.name)
    return names


def _elementwise_fns(body) -> list[str]:
    return _operations(body)


def _affine_shapes(body) -> list[tuple[tuple[float, ...], float]]:
    """Every sum's top-level shape in a body (see ``test_fusion_rules._affine_shapes``)."""
    return sorted(shape for s in body.iter() if isinstance(s, (Assign, Accum)) for shape in _spine(s.value))


def _has_update(body) -> bool:
    return any(isinstance(s, Accum) for s in body.iter())


def _has_write(body) -> bool:
    return any(isinstance(s, Write) for s in body.iter())


def _loop_nodes(graph: Graph) -> list:
    """The Loop kernels of ``graph``, each with its subroutines written out: the statements these tests read."""
    return [replace(n, op=n.op.written_out()) for n in graph.nodes.values() if isinstance(n.op, LoopOp)]


def test_pointwise_add():
    g = Graph()
    _input(g, "x", (4,))
    _input(g, "y", (4,))
    g.add_node(op=ElementwiseOp(op="add"), inputs=["x", "y"], output=Tensor("z", (4,)), node_id="z")
    g.inputs = ["x", "y"]
    g.outputs = ["z"]

    result = _compile(g)
    launches = _loop_nodes(result)
    assert len(launches) == 1
    assert _affine_shapes(launches[0].op.body) == [((1.0, 1.0), 0.0)]
    assert _has_write(launches[0].op.body)


def test_chained_pointwise_fuses_into_one():
    g = Graph()
    _input(g, "x", (4,))
    g.add_node(op=ElementwiseOp("exp"), inputs=["x"], output=Tensor("e", (4,)), node_id="e")
    g.add_node(op=ElementwiseOp("negative"), inputs=["e"], output=Tensor("n", (4,)), node_id="n")
    g.inputs = ["x"]
    g.outputs = ["n"]

    result = _compile(g)
    launches = _loop_nodes(result)
    assert len(launches) == 1
    assert "exp" in _elementwise_fns(launches[0].op.body)
    assert _affine_shapes(launches[0].op.body) == [((-1.0,), 0.0)]


def test_reduce_sum():
    g = Graph()
    _input(g, "x", (4, 8))
    g.add_node(op=ReduceOp(op="sum", axis=-1), inputs=["x"], output=Tensor("r", (4, 1)), node_id="r")
    g.inputs = ["x"]
    g.outputs = ["r"]

    result = _compile(g)
    launches = _loop_nodes(result)
    assert len(launches) == 1
    loop = launches[0].op
    assert _has_update(loop.body)
    assert any(lb.op.name == "add" for lb in loop.body.accums)


def test_scan_sum_lifts_and_preserves_prefix_values():
    def make_graph():
        graph = Graph()
        _input(graph, "x", (2, 4))
        graph.add_node(op=ScanOp(op="sum", axis=-1), inputs=["x"], output=Tensor("out", (2, 4)), node_id="out")
        graph.inputs = ["x"]
        graph.outputs = ["out"]
        return graph

    result = _compile(make_graph())
    launches = _loop_nodes(result)
    assert len(launches) == 1
    # The running sum is a recurrence over the scan axis; the lowered kernel folds it in order.
    (running,) = recurrences(launches[0].op.body)
    assert running.axes[0].extent.as_static() == 4
    _assert_pipeline_preserves_semantics(make_graph, {"x": np.arange(8, dtype=np.float32).reshape(2, 4)}, rtol=0, atol=0)

    _, kernels = compile_with_kernels(make_graph(), ctx=Context.from_target((8, 9)))
    assert len(kernels) == 1
    order = statements(kernels, Accum, Write)
    fold = next(i for i, stmt in enumerate(order) if isinstance(stmt, Accum) and stmt.op.name == "add")
    assert fold < next(i for i, stmt in enumerate(order) if isinstance(stmt, Write) and stmt.output == "out")


def test_scan_after_pointwise_keeps_the_write_inside_its_reduce_loop():
    """Fusion merges an ordered prefix with its producer, and never rebuilds it as one full reduce plus an output
    sweep: the merged kernel holds the running sum as a recurrence, and the lift reads it back as one ordered
    reduction that stores every step."""

    def make_graph():
        graph = Graph()
        _input(graph, "x", (2, 4))
        graph.add_node(op=ElementwiseOp("negative"), inputs=["x"], output=Tensor("neg", (2, 4)), node_id="neg")
        graph.add_node(op=ScanOp(op="sum", axis=-1), inputs=["neg"], output=Tensor("out", (2, 4)), node_id="out")
        graph.inputs = ["x"]
        graph.outputs = ["out"]
        return graph

    result = _compile(make_graph())
    (fused,) = _loop_nodes(result)
    (running,) = recurrences(fused.op.body)
    assert running.buffers == ("x",), "the pointwise producer is a value of the step"
    scan = LoopOp(body=running_sums(fused.op.body)[0])
    reduce_loop = next(loop for loop in scan.body.iter() if getattr(loop, "axis", None) and loop.axis.name in reduce_axis_names(scan.body))
    assert any(isinstance(stmt, Accum) for stmt in reduce_loop.body)
    assert any(isinstance(stmt, Write) for stmt in reduce_loop.body)
    _assert_pipeline_preserves_semantics(make_graph, {"x": np.arange(8, dtype=np.float32).reshape(2, 4)}, rtol=0, atol=0)

    tiled = Pipeline.build(TILE_PASSES).run(make_graph(), ctx=Context.from_target((8, 9)))
    scan_tile = next(node.op for node in tiled.nodes.values() if isinstance(node.op, TileOp) and node.id == "out")
    assert scan_tile.schedule is not None
    assert family_value(scan_tile.knobs, "REDUCE") in ("", "coop")

    with pinned_knobs({"WORK": "t4", "REDUCE": "coop"}):
        pinned = Pipeline.build(TILE_PASSES).run(make_graph(), ctx=Context.from_target((8, 9)))
    pinned_scan = next(node.op for node in pinned.nodes.values() if isinstance(node.op, TileOp) and node.id == "out")
    assert pinned_scan.schedule is not None and pinned_scan.place.is_mapped
    assert family_value(pinned_scan.knobs, "REDUCE") == "coop" and pinned_scan.knobs["WORK"] == "t4"

    _, kernels = compile_with_kernels(make_graph(), ctx=Context.from_target((8, 9)))
    kernel = next(kernel for kernel in kernels.values() if any(write.output == "out" for write in statements(kernel, Write)))
    # Each updated value is stored, or kept under a name of its own that is stored, in the scope that updates it and
    # ahead of the next update. The scope is the loop's body while it rolls, and the kernel's own once the unroll
    # passes write the trips out.
    folds = 0
    for body in (kernel.body, *(nested for stmt in kernel.body.iter() for nested in stmt.nested())):
        pending: set[str] = set()
        kept: set[str] = set()
        for stmt in body:
            if isinstance(stmt, Accum) and stmt.op.name == "add":
                assert stmt.name not in pending, "the prefix store must execute after each accumulator update"
                pending.add(stmt.name)
                folds += 1
            elif isinstance(stmt, Assign) and stmt.value.free_vars() & pending:
                assert isinstance(stmt.value, Var), "the store takes the prefix itself"
                pending -= stmt.value.free_vars()
                kept.add(stmt.name)
            elif isinstance(stmt, Write) and stmt.output == "out":
                pending -= set(stmt.values)
                kept -= set(stmt.values)
        assert not pending and not kept, "the prefix store must execute after each accumulator update"
    assert folds, "the scan folds its prefix"


def test_matmul():
    from emmy.compiler.ir.frontend.ir import MatmulOp

    g = Graph()
    _input(g, "a", (4, 8))
    _input(g, "b", (8, 4))
    g.add_node(op=MatmulOp(), inputs=["a", "b"], output=Tensor("o", (4, 4)), node_id="o")
    g.inputs = ["a", "b"]
    g.outputs = ["o"]

    result = _compile(g)
    launches = _loop_nodes(result)
    has_mul = any("multiply" in _elementwise_fns(k.op.body) for k in launches)
    has_sum = any(any(lb.op.name == "add" for lb in k.op.body.accums) for k in launches)
    assert has_mul
    assert has_sum


def test_mul_fanout_fuses_into_one_multi_output_loop():
    g = Graph()
    _input(g, "a", (4, 8))
    _input(g, "b", (4, 8))
    g.add_node(op=ElementwiseOp("multiply"), inputs=["a", "b"], output=Tensor("m", (4, 8)), node_id="m")
    g.add_node(op=ReduceOp(op="sum", axis=-1), inputs=["m"], output=Tensor("d", (4, 1)), node_id="d")
    g.add_node(op=ElementwiseOp("negative"), inputs=["m"], output=Tensor("n", (4, 8)), node_id="n")
    g.inputs = ["a", "b"]
    g.outputs = ["d", "n"]

    result = _compile(g)
    launches = _loop_nodes(result)
    assert len(launches) == 1
    assert {output.name for output in launches[0].outputs} == {"d", "n"}
    assert _has_update(launches[0].op.body)
    assert ((-1.0,), 0.0) in _affine_shapes(launches[0].op.body)


def test_matmul_op_decomposes_and_fuses():
    from emmy.compiler.ir.frontend.ir import MatmulOp

    g = Graph()
    _input(g, "a", (4, 8))
    _input(g, "b", (8, 4))
    g.add_node(op=MatmulOp(), inputs=["a", "b"], output=Tensor("m", (4, 4)), node_id="m")
    g.inputs = ["a", "b"]
    g.outputs = ["m"]

    result = _compile(g)
    launches = _loop_nodes(result)
    has_reduce = any(_has_update(k.op.body) for k in launches)
    assert has_reduce


def test_compile_produces_kernel_ops():
    g = Graph()
    _input(g, "x", (4,))
    g.add_node(op=ElementwiseOp("exp"), inputs=["x"], output=Tensor("e", (4,)), node_id="e")
    g.inputs = ["x"]
    g.outputs = ["e"]

    result = _compile(g)
    launches = _loop_nodes(result)
    assert len(launches) == 1


# ===================================================================
# Correctness: full rewriter (decomp + opt + fusion) preserves semantics.
# ===================================================================


def test_pointwise_add_correctness():
    def _make():
        g = Graph()
        _input(g, "x", (4,))
        _input(g, "y", (4,))
        g.add_node(op=ElementwiseOp("add"), inputs=["x", "y"], output=Tensor("z", (4,)), node_id="z")
        g.inputs, g.outputs = ["x", "y"], ["z"]
        return g

    x = rng.standard_normal(4).astype(np.float32)
    y = rng.standard_normal(4).astype(np.float32)
    _assert_pipeline_preserves_semantics(_make, {"x": x, "y": y})


def test_chained_pointwise_correctness():
    def _make():
        g = Graph()
        _input(g, "x", (4,))
        g.add_node(op=ElementwiseOp("exp"), inputs=["x"], output=Tensor("e", (4,)), node_id="e")
        g.add_node(op=ElementwiseOp("negative"), inputs=["e"], output=Tensor("n", (4,)), node_id="n")
        g.inputs, g.outputs = ["x"], ["n"]
        return g

    x = rng.standard_normal(4).astype(np.float32)
    _assert_pipeline_preserves_semantics(_make, {"x": x})


def test_reduce_sum_correctness():
    def _make():
        g = Graph()
        _input(g, "x", (4, 8))
        g.add_node(op=ReduceOp(op="sum", axis=-1), inputs=["x"], output=Tensor("r", (4, 1)), node_id="r")
        g.inputs, g.outputs = ["x"], ["r"]
        return g

    x = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_pipeline_preserves_semantics(_make, {"x": x})


def test_matmul_correctness():
    from emmy.compiler.ir.frontend.ir import MatmulOp

    def _make():
        g = Graph()
        _input(g, "a", (4, 8))
        _input(g, "b", (8, 4))
        g.add_node(op=MatmulOp(), inputs=["a", "b"], output=Tensor("o", (4, 4)), node_id="o")
        g.inputs, g.outputs = ["a", "b"], ["o"]
        return g

    a = rng.standard_normal((4, 8)).astype(np.float32)
    b = rng.standard_normal((8, 4)).astype(np.float32)
    _assert_pipeline_preserves_semantics(_make, {"a": a, "b": b}, rtol=1e-4)


def test_mul_fan_out_correctness():
    def _make():
        g = Graph()
        _input(g, "a", (4, 8))
        _input(g, "b", (4, 8))
        g.add_node(op=ElementwiseOp("multiply"), inputs=["a", "b"], output=Tensor("m", (4, 8)), node_id="m")
        g.add_node(op=ReduceOp(op="sum", axis=-1), inputs=["m"], output=Tensor("d", (4, 1)), node_id="d")
        g.add_node(op=ElementwiseOp("negative"), inputs=["m"], output=Tensor("n", (4, 8)), node_id="n")
        g.inputs, g.outputs = ["a", "b"], ["d", "n"]
        return g

    a = rng.standard_normal((4, 8)).astype(np.float32)
    b = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_pipeline_preserves_semantics(_make, {"a": a, "b": b})
