"""Tests for lowering to loops followed by fusion.

The lowering pass wraps each tensor op in a single-op ``LoopOp``. Fusion then
splices maximal downstream regions through one multi-root, SSA-preserving
worklist. Tests verify post-fixpoint structure, shared-producer reuse, and
numeric correctness through ``NumpyBackend``. ``LoopOp.forward`` executes
multi-output fused kernels without a GPU.
"""

from dataclasses import replace

import numpy as np
import pytest

from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.expression import Literal, Var, affine_node, affine_terms, placeholder
from emmy.compiler.ir.frontend.ir import LinearOp, RmsNormOp
from emmy.compiler.ir.loop import Accum, Assign, Load, LoopOp, Select, Write
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp, GatherOp, IndexMapOp, IndexSource, ReduceOp, ScanOp
from emmy.compiler.pipeline import Pipeline
from tests.compiler.helpers import reduce_axis_names, same_computation

rng = np.random.default_rng(0)
_backend = NumpyBackend()


def _fuse(graph: Graph) -> Graph:
    return Pipeline.build(["loop/lowering", "loop/fusion"]).run(graph)


def _run(graph: Graph, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return _backend.run(_backend.compile(graph), input_data=inputs)[0].outputs


def _assert_close(before: dict, after: dict, *, rtol=1e-5, atol=1e-5):
    bvals = list(before.values())
    avals = list(after.values())
    assert len(bvals) == len(avals), f"output count mismatch: {len(bvals)} vs {len(avals)}"
    for i, (b, a) in enumerate(zip(bvals, avals, strict=True)):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=f"output[{i}]")


def _assert_correctness(make_graph, inputs):
    """Run the pre- and post-fusion graph through NumpyBackend; assert outputs match.

    Exercises fusion rules for *semantic* equivalence on top of the
    structural checks in this file — ``LoopOp.forward`` executes the
    lowered and merged kernels numerically against the original tensor-IR
    evaluation.
    """
    g_before = make_graph()
    g_after = _fuse(make_graph())
    before = _run(g_before, inputs)
    after = _run(g_after, inputs)
    _assert_close(before, after)


def _kernel_nodes(graph: Graph) -> list:
    """The fused kernels of ``graph``, each with its subroutines written out: the statements these tests count."""
    return [replace(n, op=n.op.written_out()) for n in graph.nodes.values() if isinstance(n.op, LoopOp)]


def _is_copy(stmt) -> bool:
    """An ``Assign`` that copies one name: an alias (a bare name) or a typed ``copy`` that spells a rounding."""
    if not isinstance(stmt, Assign):
        return False
    op = stmt.value.operation
    return isinstance(stmt.value, Var) or (op is not None and op.name == "copy" and len(stmt.value.operands) == 1)


def _spine(value, out=None):
    """The shape of every maximal sum in ``value``, outermost first: its sorted literal coefficients and its offset, one
    entry per affine region (additions, subtractions, negations and literal scales), the analog of one sum statement.
    A term below a non-affine operation (``exp(-x)``) is its own region."""
    out = [] if out is None else out
    if affine_node(value):
        terms, offset, _ = affine_terms(value)
        out.append((tuple(sorted(coefficient for coefficient, _ in terms)), offset))
        for _, leaf in terms:
            _spine(leaf, out)
    else:
        for child in value.children():
            _spine(child, out)
    return out


def _operations(body) -> list[str]:
    """The elementwise operations a body computes beyond its sums: every operation node of an ``Assign`` or ``Accum``
    value that is not part of an affine region (an addition, a subtraction, a negation, a literal scale)."""
    names = []
    for stmt in body.iter():
        if not isinstance(stmt, (Assign, Accum)):
            continue
        for node in stmt.value.subterms():
            if node.operation is not None and not affine_node(node):
                names.append(node.operation.name)
    return names


def _assign_fns(body) -> list[str]:
    return _operations(body)


def _affine_shapes(body) -> list[tuple[tuple[float, ...], float]]:
    """Every sum's top-level shape in a body: the literal coefficients and the offset of each affine region, sorted —
    the one node the normal form spells a sum, difference, negation or literal scale as."""
    return sorted(shape for s in body.iter() if isinstance(s, (Assign, Accum)) for shape in _spine(s.value))


def _count_copies(body) -> int:
    """Count alias ``Assign`` statements (a value that is a bare name) in a LoopOp body."""
    return sum(1 for s in body.iter() if _is_copy(s))


def _has_update(body) -> bool:
    return any(isinstance(s, Accum) for s in body.iter())


def _local_combine_fns(locals_) -> set[str]:
    return {lb.op.name for lb in locals_ if lb.op is not None}


def test_multisource_indexmap_lowers_unconditional_branch_as_bool():
    """The fallback predicate remains boolean through rendering and Loop IR persistence."""
    import json

    from emmy.compiler.graph import Graph

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("left", (2, 2)), node_id="left")
    graph.add_node(InputOp(), [], Tensor("right", (2, 2)), node_id="right")
    graph.add_node(
        IndexMapOp(
            out_shape=(2, 2),
            sources=(
                IndexSource(
                    input_idx=0,
                    coord_map=(placeholder(0), placeholder(1)),
                    select=placeholder(1).lt(Literal(1, "int")),
                ),
                IndexSource(input_idx=1, coord_map=(placeholder(0), placeholder(1))),
            ),
        ),
        ["left", "right"],
        Tensor("out", (2, 2)),
        node_id="out",
    )
    graph.inputs, graph.outputs = ["left", "right"], ["out"]
    inputs = {
        "left": np.array([[1, 2], [3, 4]], dtype=np.float32),
        "right": np.array([[5, 6], [7, 8]], dtype=np.float32),
    }
    lowered = Pipeline.build(["loop/lowering"]).run(graph)
    select = next(stmt for stmt in _kernel_nodes(lowered)[0].op.body.iter() if isinstance(stmt, Select))
    assert select.branches[-1].select == Literal(True, "bool")
    _assert_close(_run(graph, inputs), _run(lowered, inputs))

    restored = Graph.from_wire(json.loads(json.dumps(lowered.to_wire())))
    restored_select = next(stmt for stmt in _kernel_nodes(restored)[0].op.body.iter() if isinstance(stmt, Select))
    assert restored_select.branches[-1].select == Literal(True, "bool")


# ===================================================================
# Pointwise chain: neg → exp → single kernel
# ===================================================================


def _make_pointwise_chain():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
    g.add_node(ElementwiseOp("negative"), ["x"], Tensor("n", (8,)), node_id="n")
    g.add_node(ElementwiseOp("exp"), ["n"], Tensor("y", (8,)), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    return g


def test_pointwise_chain_fuses_to_one_kernel():
    result = _fuse(_make_pointwise_chain())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1


def test_pointwise_chain_only_kernel_input_constant():
    result = _fuse(_make_pointwise_chain())
    for n in result.nodes.values():
        assert isinstance(n.op, (LoopOp, InputOp, ConstantOp))


def test_pointwise_chain_body_ops():
    result = _fuse(_make_pointwise_chain())
    kernel = _kernel_nodes(result)[0]
    assert "exp" in _assign_fns(kernel.op.body)
    assert _affine_shapes(kernel.op.body) == [((-1.0,), 0.0)]


def test_pointwise_chain_inputs_are_loads():
    from emmy.compiler.ir.loop import Load

    result = _fuse(_make_pointwise_chain())
    kernel = _kernel_nodes(result)[0]
    loads = kernel.op.body.loads
    assert len(loads) >= 1
    assert all(isinstance(ld, Load) for ld in loads)


def test_pointwise_chain_has_write():
    result = _fuse(_make_pointwise_chain())
    kernel = _kernel_nodes(result)[0]
    assert any(isinstance(s, Write) for s in kernel.op)


def test_pointwise_chain_no_residual_copies():
    """After fusion + copy-elimination, no identity ``copy`` Assigns remain."""
    result = _fuse(_make_pointwise_chain())
    kernel = _kernel_nodes(result)[0]
    assert _count_copies(kernel.op.body) == 0


# ===================================================================
# Reconvergent producer DAG: one SSA definition, multiple consumers.
# ===================================================================


def _make_pointwise_diamond():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
    g.add_node(InputOp(), [], Tensor("a", (8,)), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (8,)), node_id="b")
    g.add_node(ElementwiseOp("negative"), ["x"], Tensor("shared", (8,)), node_id="shared")
    g.add_node(ElementwiseOp("add"), ["shared", "a"], Tensor("left", (8,)), node_id="left")
    g.add_node(ElementwiseOp("multiply"), ["shared", "b"], Tensor("right", (8,)), node_id="right")
    g.add_node(ElementwiseOp("add"), ["left", "right"], Tensor("out", (8,)), node_id="out")
    g.inputs, g.outputs = ["x", "a", "b"], ["out"]
    return g


#: The diamond's one output, the shared value given its name once: ``(shared + a) + shared * b``.
_DIAMOND = """
for i in 0..8:
  x = load x[i]
  shared = negative(x)
  a = load a[i]
  left = shared + a
  b = load b[i]
  right = shared * b
  y = left + right
  out[i] = y
"""


def test_reconvergent_dag_fuses_as_one_ssa_region():
    result = _fuse(_make_pointwise_diamond())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1
    assert same_computation(kernels[0].op.body, parse_body(_DIAMOND))


def test_reconvergent_dag_fusion_is_numerically_exact():
    inputs = {name: rng.standard_normal(8).astype(np.float32) for name in ("x", "a", "b")}
    before = _run(_make_pointwise_diamond(), inputs)
    after = _run(_fuse(_make_pointwise_diamond()), inputs)
    _assert_close(before, after)


def test_non_reconvergent_fanout_becomes_one_mimo_kernel():
    graph = _make_pointwise_diamond()
    graph.add_node(ElementwiseOp("exp"), ["shared"], Tensor("escape", (8,)), node_id="escape")
    graph.outputs.append("escape")
    result = _fuse(graph)
    (kernel,) = _kernel_nodes(result)
    assert len(kernel.outputs) == 2
    assert same_computation(kernel.op.body, parse_body(f"{_DIAMOND}  e = exp(shared)\n  escape[i] = e"))
    assert len(result.outputs) == 2


def test_non_reconvergent_mimo_fusion_is_numerically_exact():
    graph = _make_pointwise_diamond()
    graph.add_node(ElementwiseOp("exp"), ["shared"], Tensor("escape", (8,)), node_id="escape")
    graph.outputs.append("escape")
    inputs = {name: rng.standard_normal(8).astype(np.float32) for name in ("x", "a", "b")}
    _assert_close(_run(graph, inputs), _run(_fuse(graph), inputs))


def _make_indexmap_diamond():
    from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import const_bc

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 4)), node_id="x")
    # A scalar bound from outside stays a buffer, where a static one is a literal before fusion.
    shared = const_bc(g, name="one", target_shape=(2, 4), dtype="f32")
    g.add_node(ElementwiseOp("add"), ["x", shared], Tensor("left", (2, 4)), node_id="left")
    g.add_node(ElementwiseOp("multiply"), ["x", shared], Tensor("right", (2, 4)), node_id="right")
    g.add_node(ElementwiseOp("add"), ["left", "right"], Tensor("out", (2, 4)), node_id="out")
    g.inputs, g.outputs = ["x"], ["out"]
    return g


def test_reconvergent_indexmap_is_owned_by_shared_region_merge():
    result = _fuse(_make_indexmap_diamond())
    (kernel,) = _kernel_nodes(result)
    assert sum(isinstance(stmt, Load) and stmt.input == "one" for stmt in kernel.op.body.iter()) == 1


def test_typed_copy_fanout_fuses_after_contraction_halves_join():
    """A fan-out retains its precision copy inside the complete contraction."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 4), "f32"), node_id="x")
    g.add_node(ElementwiseOp("copy"), ["x"], Tensor("narrow", (2, 4), "f16"), node_id="narrow")
    g.add_node(ElementwiseOp("negative"), ["narrow"], Tensor("left", (2, 4), "f16"), node_id="left")
    g.add_node(ElementwiseOp("multiply"), ["narrow", "left"], Tensor("product", (2, 4), "f16"), node_id="product")
    g.add_node(ReduceOp("sum", -1), ["product"], Tensor("out", (2, 1), "f16"), node_id="out")
    g.inputs, g.outputs = ["x"], ["out"]

    result = _fuse(g)
    (kernel,) = _kernel_nodes(result)
    assert any(_is_copy(s) for s in kernel.op.body.iter())
    assert any(isinstance(stmt, Accum) for stmt in kernel.op.body.iter())


# ===================================================================
# Expensive pointwise producer → contraction
# ===================================================================


def _make_activation_linear(activation: str):
    """``activation(x[M,K]) @ w[N,K].T`` with enough N to expose duplication."""
    m, k, n = 2, 16, 16
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (m, k)), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (n, k)), node_id="w")
    g.add_node(ElementwiseOp(activation), ["x"], Tensor("activated", (m, k)), node_id="activated")
    g.add_node(LinearOp(), ["activated", "w"], Tensor("out", (m, n)), node_id="out")
    g.inputs, g.outputs = ["x", "w"], ["out"]
    return g


def _decompose_and_fuse(graph: Graph) -> Graph:
    return Pipeline.build(["frontend/decomposition", "frontend/optimization", "loop/lowering", "loop/fusion"]).run(graph)


def test_transcendental_is_not_duplicated_across_contraction_columns():
    """The exp-once-per-(M,K) decomposition lives at the CUT fork, not in fusion.

    Loop fusion is maximal and schedule-blind, so it inlines exp N-wide into the contraction —
    one kernel, by design. The materialization decision belongs to ``030_cut``: the activated
    operand is a subroutine of the kernel's body, so a seam, and choosing it materializes exp once
    per (M,K) into its own kernel while the contraction reads the workspace back as an ordinary load."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.pure.fold import Fold
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, TILE_PASSES
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    fused = _decompose_and_fuse(_make_activation_linear("exp"))
    assert len(_kernel_nodes(fused)) == 1  # fusion stays maximal: exp is inlined, not a boundary

    def fold_ops(node, acc):
        if isinstance(node, Fold):
            for child in (*node.operands, *node.lift.body):
                fold_ops(child, acc)
        elif isinstance(node, Assign):
            acc.extend(sub.operation.name for sub in node.value.subterms() if sub.operation is not None)
        return acc

    ctx = Context.from_target((12, 0))
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(_make_activation_linear("exp"), ctx=ctx, db=None)
    (root,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    (activated,) = [seam for seam in cuttable_seams(root.op.with_io(lifted, root)) if set(seam.target.buffers) == {"x"}]

    with pinned_knobs({activated.spelling: "cut"}):
        result = Pipeline.build(TILE_PASSES).run(_make_activation_linear("exp"), ctx=ctx)
    kernels = [node for node in result.nodes.values() if isinstance(node.op, TileOp)]
    assert len(kernels) == 2
    exp_kernels = [node for node in kernels if "exp" in fold_ops(node.op.op, [])]
    assert len(exp_kernels) == 1
    assert tuple(dim.as_static() for dim in exp_kernels[0].output.shape) == (2, 16)  # once per (M, K), never N-wide


def test_cheap_activation_still_fuses_into_contraction():
    """The narrow transcendental guard does not become a blanket fusion barrier."""
    result = _decompose_and_fuse(_make_activation_linear("negative"))
    assert len(_kernel_nodes(result)) == 1


def test_multisource_gated_activation_still_fuses_into_contraction():
    """Gated activations remain evidence-controlled serving kernels."""
    g = _make_activation_linear("exp")
    g.add_node(InputOp(), [], Tensor("gate", (2, 16)), node_id="gate")
    g.add_node(ElementwiseOp("multiply"), ["activated", "gate"], Tensor("gated", (2, 16)), node_id="gated")
    g.replace_input("out", "activated", "gated")
    g.inputs.append("gate")

    result = _decompose_and_fuse(g)
    assert len(_kernel_nodes(result)) == 1


def test_packed_gated_activation_still_fuses_into_contraction():
    """SSA fusion must retain the two lanes of a packed gate/up projection."""
    m, k, n = 2, 16, 16
    g = Graph()
    g.add_node(InputOp(), [], Tensor("packed", (m, 2 * k)), node_id="packed")
    g.add_node(InputOp(), [], Tensor("w", (n, k)), node_id="w")
    g.add_node(
        IndexMapOp(out_shape=(m, k), sources=(IndexSource(input_idx=0, coord_map=(placeholder(0), placeholder(1))),)),
        ["packed"],
        Tensor("gate", (m, k)),
        node_id="gate",
    )
    g.add_node(
        IndexMapOp(
            out_shape=(m, k),
            sources=(IndexSource(input_idx=0, coord_map=(placeholder(0), placeholder(1) + Literal(k, "int"))),),
        ),
        ["packed"],
        Tensor("up", (m, k)),
        node_id="up",
    )
    g.add_node(ElementwiseOp("tanh"), ["gate"], Tensor("activated", (m, k)), node_id="activated")
    g.add_node(ElementwiseOp("multiply"), ["activated", "up"], Tensor("gated", (m, k)), node_id="gated")
    g.add_node(LinearOp(), ["gated", "w"], Tensor("out", (m, n)), node_id="out")
    g.inputs, g.outputs = ["packed", "w"], ["out"]

    inputs = {
        "packed": rng.standard_normal((m, 2 * k)).astype(np.float32),
        "w": rng.standard_normal((n, k)).astype(np.float32),
    }
    before = _run(g, inputs)
    result = _decompose_and_fuse(g)
    assert len(_kernel_nodes(result)) == 1
    _assert_close(before, _run(result, inputs))


# ===================================================================
# Copy elimination: transitive alias chain + port-ref rewriting
# ===================================================================


def _make_rms_norm_like():
    """A 4-op fused graph (mul → reduce_sum → div → mul-by-weight) that
    produces many bridge copies during merge — the realistic target of the
    copy-elimination pass."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(ConstantOp(name="w"), [], Tensor("w", (4, 8)), node_id="w")
    g.add_node(ElementwiseOp("multiply"), ["x", "x"], Tensor("sq", (4, 8)), node_id="sq")
    g.add_node(ReduceOp("sum", -1), ["sq"], Tensor("red", (4, 1)), node_id="red")
    g.add_node(ElementwiseOp("multiply"), ["red", "red"], Tensor("sqr", (4, 1)), node_id="sqr")
    g.inputs, g.outputs = ["x", "w"], ["sqr"]
    return g


def test_rms_norm_like_no_residual_copies():
    result = _fuse(_make_rms_norm_like())
    kernel = _kernel_nodes(result)[0]
    assert _count_copies(kernel.op.body) == 0, "copy-elimination must clear all bridge copies"


def test_rms_norm_like_correctness():
    x = rng.standard_normal((4, 8)).astype(np.float32)
    w = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_correctness(_make_rms_norm_like, {"x": x, "w": w})


def test_rms_norm_like_is_one_sum_of_squares_squared():
    result = _fuse(_make_rms_norm_like())
    kernel = _kernel_nodes(result)[0]
    meant = "for i in 0..4:\n  for k in 0..8:\n    x = load x[i, k]\n    q = x * x\n    s <- add(s, q) over k\n  y = s * s\n  sqr[i, 0] = y"
    assert same_computation(kernel.op.body, parse_body(meant))


# ===================================================================
# Reduce chain: mul → reduce_sum (contraction)
# ===================================================================


def _make_contraction():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (4, 8)), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (4, 8)), node_id="b")
    g.add_node(ElementwiseOp("multiply"), ["a", "b"], Tensor("m", (4, 8)), node_id="m")
    g.add_node(ReduceOp("sum", -1), ["m"], Tensor("y", (4, 1)), node_id="y")
    g.inputs, g.outputs = ["a", "b"], ["y"]
    return g


def test_contraction_fuses_to_one_kernel():
    result = _fuse(_make_contraction())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1


def test_contraction_body_has_mul_and_sum():
    result = _fuse(_make_contraction())
    kernel = _kernel_nodes(result)[0]
    assert "multiply" in _assign_fns(kernel.op.body)
    assert _has_update(kernel.op.body)
    assert "add" in _local_combine_fns(kernel.op.body.accums)


# ===================================================================
# bilinear fold + epilogue: mul → sum → add(bias)
# ===================================================================


def _make_contraction_with_epilogue():
    from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to

    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (4, 8)), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (4, 8)), node_id="b")
    g.add_node(InputOp(), [], Tensor("bias", (4, 1)), node_id="bias")
    g.add_node(ElementwiseOp("multiply"), ["a", "b"], Tensor("m", (4, 8)), node_id="m")
    g.add_node(ReduceOp("sum", -1), ["m"], Tensor("s", (4, 1)), node_id="s")
    g.add_node(ElementwiseOp("add"), ["s", broadcast_to(g, "bias", (4, 1))], Tensor("y", (4, 1)), node_id="y")
    g.inputs, g.outputs = ["a", "b", "bias"], ["y"]
    return g


def test_contraction_epilogue_fuses_to_one_kernel():
    result = _fuse(_make_contraction_with_epilogue())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1


def test_contraction_epilogue_body_has_add():
    result = _fuse(_make_contraction_with_epilogue())
    kernel = _kernel_nodes(result)[0]
    assert _affine_shapes(kernel.op.body) == [((1.0, 1.0), 0.0)]


# ===================================================================
# A scan downstream: the running sum joins the region
# ===================================================================


def _make_contraction_then_scan():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (4, 8)), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (4, 8)), node_id="b")
    g.add_node(ElementwiseOp("multiply"), ["a", "b"], Tensor("m", (4, 8)), node_id="m")
    g.add_node(ReduceOp("sum", -1), ["m"], Tensor("s", (4, 1)), node_id="s")
    g.add_node(ElementwiseOp("exp"), ["s"], Tensor("e", (4, 1)), node_id="e")
    g.add_node(ScanOp("sum", 0), ["e"], Tensor("y", (4, 1)), node_id="y")
    g.inputs, g.outputs = ["a", "b"], ["y"]
    return g


def test_a_scan_joins_the_region_that_feeds_it():
    """A scan is a recurrence over its axis: each step adds its input to the step before. A recurrence is a value
    like any other, so the contraction and the pointwise op upstream are the value its step adds, and the whole
    chain is one kernel."""
    from emmy.compiler.ir.loop.assembly import recurrences

    (kernel,) = _kernel_nodes(_fuse(_make_contraction_then_scan()))
    assert len(recurrences(kernel.op.body)) == 1
    meant = """
sub start(j in 0..1) -> z:
  z = 0.0
sub running(t in 0..4, j in 0..1) -> total seed start[]:
  before = recur(t - 1, j)
  for k in 0..8:
    a = load a[t, k]
    b = load b[t, k]
    p = a * b
    s <- add(s, p) over k
  e = exp(s)
  total = before + e
for i in 0..4:
  v = call running[a, b](i, 0)
  y[i, 0] = v
"""
    assert same_computation(kernel.op.body, parse_body(meant))


def test_contraction_then_scan_correctness():
    _assert_correctness(
        _make_contraction_then_scan,
        {"a": rng.standard_normal((4, 8)).astype(np.float32), "b": rng.standard_normal((4, 8)).astype(np.float32)},
    )


# ===================================================================
# Softmax: reduce_max → sub → exp → reduce_sum → div
# ===================================================================


def _make_softmax():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(ReduceOp("maximum", -1), ["x"], Tensor("mx", (4, 1)), node_id="mx")
    g.add_node(ElementwiseOp("subtract"), ["x", "mx"], Tensor("subtract", (4, 8)), node_id="subtract")
    g.add_node(ElementwiseOp("exp"), ["subtract"], Tensor("exp", (4, 8)), node_id="exp")
    g.add_node(ReduceOp("sum", -1), ["exp"], Tensor("sm", (4, 1)), node_id="sm")
    g.add_node(ElementwiseOp("divide"), ["exp", "sm"], Tensor("out", (4, 8)), node_id="out")
    g.inputs, g.outputs = ["x"], ["out"]
    return g


def test_softmax_only_kernel_input_constant():
    result = _fuse(_make_softmax())
    for n in result.nodes.values():
        assert isinstance(n.op, (LoopOp, InputOp, ConstantOp))


def test_softmax_body_covers_all_ops():
    result = _fuse(_make_softmax())
    all_fns = set()
    shapes = []
    for k in _kernel_nodes(result):
        all_fns |= set(_assign_fns(k.op.body))
        all_fns |= _local_combine_fns(k.op.body.accums)
        shapes += _affine_shapes(k.op.body)
    assert {"exp", "divide"} <= all_fns
    assert ((-1.0, 1.0), 0.0) in shapes, shapes  # the shift ``x - max``
    assert {"add", "maximum"} <= all_fns


# ===================================================================
# Single elementwise: identity case
# ===================================================================


def test_single_elementwise_fuses():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
    g.add_node(ElementwiseOp("negative"), ["x"], Tensor("y", (8,)), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    result = _fuse(g)
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1


# ===================================================================
# SSA invariants: unique names, defined-before-use
# ===================================================================


def test_ssa_invariants_hold():
    """LoopOp.__post_init__ validates SSA; this just confirms no crash."""
    result = _fuse(_make_softmax())
    for k in _kernel_nodes(result):
        # Re-validate explicitly
        defined = set()
        for decl in k.op.body.accums:
            defined.add(decl.name)
        from emmy.compiler.ir.loop import Accum, Load

        for s in k.op:
            if isinstance(s, Assign):
                for arg in s.deps():
                    assert arg in defined, f"arg {arg!r} not defined before use in {s.name}"
                defined.add(s.name)
            elif isinstance(s, (Load, Accum)):
                defined.add(s.name)
            elif isinstance(s, Write):
                assert s.value in defined


# ===================================================================
# Correctness: pre-fusion vs post-fusion numeric equivalence via NumpyBackend.
# ===================================================================


def test_pointwise_chain_correctness():
    x = rng.standard_normal(8).astype(np.float32)
    _assert_correctness(_make_pointwise_chain, {"x": x})


def test_contraction_correctness():
    a = rng.standard_normal((4, 8)).astype(np.float32)
    b = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_correctness(_make_contraction, {"a": a, "b": b})


def test_contraction_epilogue_correctness():
    a = rng.standard_normal((4, 8)).astype(np.float32)
    b = rng.standard_normal((4, 8)).astype(np.float32)
    bias = rng.standard_normal((4, 1)).astype(np.float32)
    _assert_correctness(_make_contraction_with_epilogue, {"a": a, "b": b, "bias": bias})


def test_softmax_correctness():
    x = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_correctness(_make_softmax, {"x": x})


def test_single_elementwise_correctness():
    def _make():
        g = Graph()
        g.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
        g.add_node(ElementwiseOp("negative"), ["x"], Tensor("y", (8,)), node_id="y")
        g.inputs, g.outputs = ["x"], ["y"]
        return g

    x = rng.standard_normal(8).astype(np.float32)
    _assert_correctness(_make, {"x": x})


# ===================================================================
# Sibling reductions: axis aliasing collapses them into one kernel.
# ===================================================================


def _make_sibling_reductions():
    """``s = sum(x, -1); m = max(x, -1); out = s + m`` — two reduces over x
    feeding one elementwise. With reduce-axis aliasing, fuses into one kernel
    with two accumulators sharing one reduce axis."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(ReduceOp("sum", -1), ["x"], Tensor("s", (4, 1)), node_id="s")
    g.add_node(ReduceOp("maximum", -1), ["x"], Tensor("m", (4, 1)), node_id="m")
    g.add_node(ElementwiseOp("add"), ["s", "m"], Tensor("out", (4, 1)), node_id="out")
    g.inputs, g.outputs = ["x"], ["out"]
    return g


def test_sibling_reductions_fuse_to_one_kernel():
    result = _fuse(_make_sibling_reductions())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1, f"expected 1 kernel, got {len(kernels)}"


def test_sibling_reductions_are_the_two_folds_of_one_loop():
    result = _fuse(_make_sibling_reductions())
    kernel = _kernel_nodes(result)[0]
    meant = """
for i in 0..4:
  for k in 0..8:
    x = load x[i, k]
    s <- add(s, x) over k
    m <- maximum(m, x) over k
  y = s + m
  out[i, 0] = y
"""
    assert same_computation(kernel.op.body, parse_body(meant))


def test_sibling_reductions_have_both_accumulators():
    result = _fuse(_make_sibling_reductions())
    kernel = _kernel_nodes(result)[0]
    combine_fns = _local_combine_fns(kernel.op.body.accums)
    assert {"add", "maximum"} <= combine_fns


def test_sibling_reductions_correctness():
    x = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_correctness(_make_sibling_reductions, {"x": x})


# ===================================================================
# Softmax: multi-port producer consumption + reduce-axis aliasing.
# ===================================================================


def test_softmax_fuses_to_one_kernel():
    """Softmax's two-reduce pattern (max sweep → sub → exp → sum sweep → div)
    fuses into a single kernel with two accumulators sharing one reduce axis."""
    result = _fuse(_make_softmax())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1, f"expected 1 kernel, got {len(kernels)}"


def test_softmax_walks_its_row_twice():
    """The sum reads the maximum, so the two loops over the row stay two, each with an axis of its own."""
    result = _fuse(_make_softmax())
    kernel = _kernel_nodes(result)[0]
    reduce_axes = [a for a in kernel.op.axes if a.name in reduce_axis_names(kernel.op.body)]
    assert [a.extent.as_static() for a in reduce_axes] == [8, 8]


def test_softmax_has_both_accumulators():
    result = _fuse(_make_softmax())
    kernel = _kernel_nodes(result)[0]
    combine_fns = _local_combine_fns(kernel.op.body.accums)
    assert {"add", "maximum"} <= combine_fns, f"missing accumulators: {combine_fns}"


# ===================================================================
# Multi-output shared index-map fan-out.
#
# Separate consumers are roots of one MIMO region. Their common index map and
# any equal-coordinate upstream compute remain one SSA definition.
# ===================================================================


def _is_pure_indexmap(op: LoopOp) -> bool:
    return not any(isinstance(s, (Assign, Accum)) for s in op.body.iter())


def _pure_indexmap_kernels(graph: Graph) -> list:
    return [n for n in _kernel_nodes(graph) if _is_pure_indexmap(n.op)]


def _loads_from(op: LoopOp) -> set[str]:
    return {ld.input for ld in op.body.loads}


def _make_shared_const_broadcast(*, scalar_dtype="f32", value=1.0):
    """A scalar ``const_bc(1.0)`` broadcast feeding two elementwise consumers —
    the headline case: torch.export folds attention-mask / RoPE scaffolding to
    scalar broadcasts that fan out (Qwen3 GQA query + key paths)."""
    from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import const_bc

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(InputOp(), [], Tensor("y", (4, 8)), node_id="y")
    bc = const_bc(g, name="one", value=value, target_shape=(4, 8), dtype=scalar_dtype)
    g.add_node(ElementwiseOp("multiply"), ["x", bc.id], Tensor("c1", (4, 8)), node_id="c1")
    g.add_node(ElementwiseOp("add"), ["y", bc.id], Tensor("c2", (4, 8)), node_id="c2")
    g.inputs, g.outputs = ["x", "y"], ["c1", "c2"]
    return g


def test_shared_const_broadcast_no_pure_indexmap_remains():
    """After fusion the shared constant broadcast is gone — no pure-indexmap copy kernel."""
    result = _fuse(_make_shared_const_broadcast())
    assert _pure_indexmap_kernels(result) == []


def test_shared_const_broadcast_consumers_load_constant_directly():
    """The MIMO kernel loads the constant directly and shares the broadcast."""
    # A scalar bound from outside stays a buffer; a static one is a literal before fusion.
    result = _fuse(_make_shared_const_broadcast(value=None))
    (kernel,) = _kernel_nodes(result)
    assert len(kernel.outputs) == 2
    assert "one" in _loads_from(kernel.op)


@pytest.mark.parametrize("scalar_dtype", ["f16", "f32"])
def test_shared_const_broadcast_correctness(scalar_dtype):
    x = rng.standard_normal((4, 8)).astype(np.float32)
    y = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_correctness(lambda: _make_shared_const_broadcast(scalar_dtype=scalar_dtype), {"x": x, "y": y})


def test_shared_const_broadcast_lowers_as_one_mimo_cuda_kernel():
    from emmy.compiler.ir.cuda import CudaOp
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from tests.compiler.helpers import compile_with_kernels

    # Kept whole: with no evidence the placement prior decides whether to cut the two outputs apart.
    with pinned_knobs({"PLACE": "fuse"}):
        result, kernels = compile_with_kernels(_make_shared_const_broadcast())
    (kernel,) = [node for node in result.nodes.values() if isinstance(node.op, CudaOp)]
    assert kernel.buffer_names() == ("c1", "c2")
    assert sorted(kernel.op.arg_order[-2:]) == ["c1", "c2"]  # the launcher binds by name
    assert {name: tensor.dtype.name for name, tensor in kernels[kernel.id].outputs.items()} == {"c1": "f32", "c2": "f32"}


def _make_shared_transpose():
    """A transpose (general layout op) feeding two elementwise consumers —
    covers the non-constant pure-indexmap path."""
    from emmy.compiler.ir.expression import placeholder
    from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import single_indexmap

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    # out[i, j] = x[j, i] — transpose (4, 8) -> (8, 4).
    t = single_indexmap(g, "x", out_shape=(8, 4), coord_map=(placeholder(1), placeholder(0)), name="xt")
    g.add_node(ElementwiseOp("exp"), [t.id], Tensor("c1", (8, 4)), node_id="c1")
    g.add_node(ElementwiseOp("negative"), [t.id], Tensor("c2", (8, 4)), node_id="c2")
    g.inputs, g.outputs = ["x"], ["c1", "c2"]
    return g


def test_shared_transpose_no_pure_indexmap_remains():
    result = _fuse(_make_shared_transpose())
    assert _pure_indexmap_kernels(result) == []


def test_shared_transpose_consumers_index_source_directly():
    """One MIMO kernel reads the transpose source directly for both outputs."""
    result = _fuse(_make_shared_transpose())
    (kernel,) = _kernel_nodes(result)
    assert len(kernel.outputs) == 2
    assert "x" in _loads_from(kernel.op)


def test_shared_transpose_correctness():
    x = rng.standard_normal((4, 8)).astype(np.float32)
    _assert_correctness(_make_shared_transpose, {"x": x})


# ===================================================================
# Data-dependent (gather) producer fused into a multi-read reduce.
#
# A gather lowers to ``in1 = load w[(int)in0, h]`` where ``in0 = load idx`` — a
# Load whose *index* reads SSA ``in0``. When the gather output feeds an
# RMSNorm-like consumer that reads it at two scopes (the variance reduce + the
# normalize), each read inlines the gather and its ``load idx``. Deduping the
# duplicate ``load idx`` must rewire the surviving gather's *index* reference,
# or the second read's index dangles and the canonical renamer collapses it into
# a self-referential Load (``in4 = load w[(int)in4]``) — silently reading a
# constant row instead of ``idx[pos]``. ``Load.deps()`` reporting index SSA +
# Body normalization rewiring kept Loads' indices is what makes this correct.
# ===================================================================


def _make_gather_into_reduce():
    from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to

    V, H, S = 16, 8, 4
    g = Graph()
    g.add_node(InputOp(), [], Tensor("w", (V, H)), node_id="w")
    g.add_node(InputOp(), [], Tensor("idx", (1, S)), node_id="idx")
    g.add_node(GatherOp(axis=0), ["w", "idx"], Tensor("emb", (1, S, H)), node_id="emb")
    # RMSNorm-like: variance reduce reads emb, normalize reads emb again.
    g.add_node(ElementwiseOp("multiply"), ["emb", "emb"], Tensor("sq", (1, S, H)), node_id="sq")
    g.add_node(ReduceOp("sum", -1), ["sq"], Tensor("red", (1, S, 1)), node_id="red")
    g.add_node(ElementwiseOp("multiply"), ["emb", broadcast_to(g, "red", (1, S, H))], Tensor("out", (1, S, H)), node_id="out")
    g.inputs, g.outputs = ["w", "idx"], ["out"]
    return g


def test_gather_into_reduce_no_pure_indexmap():
    """The gather fuses into its consumers — no standalone copy kernel survives
    (it would, if the data-dependent index couldn't be carried across the fuse)."""
    result = _fuse(_make_gather_into_reduce())
    assert _pure_indexmap_kernels(result) == []


def test_gather_into_reduce_correctness():
    w = rng.standard_normal((16, 8)).astype(np.float32)
    idx = rng.integers(0, 16, size=(1, 4)).astype(np.float32)
    _assert_correctness(_make_gather_into_reduce, {"w": w, "idx": idx})


def _make_repeated_projection_read():
    """A reduction producer consumed twice by one pointwise node."""
    m, k, n = 2, 8, 6
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (m, k)), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (n, k)), node_id="w")
    g.add_node(LinearOp(), ["x", "w"], Tensor("projection", (m, n)), node_id="projection")
    g.add_node(ElementwiseOp("multiply"), ["projection", "projection"], Tensor("square", (m, n)), node_id="square")
    g.inputs, g.outputs = ["x", "w"], ["square"]
    return g


def test_equal_coordinate_projection_reads_share_one_reduction():
    """The splicer shares identical demands instead of treating every repeated read as duplication."""
    result = _decompose_and_fuse(_make_repeated_projection_read())
    kernels = _kernel_nodes(result)
    assert len(kernels) == 1
    assert sum(isinstance(stmt, Accum) for stmt in kernels[0].op.body.iter()) == 1


def test_repeated_projection_read_fusion_is_correct():
    x = rng.standard_normal((2, 8)).astype(np.float32)
    w = rng.standard_normal((6, 8)).astype(np.float32)
    _assert_correctness(_make_repeated_projection_read, {"x": x, "w": w})


def _make_norm_linear():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 8)), node_id="x")
    g.add_node(InputOp(), [], Tensor("nw", (8,)), node_id="nw")
    g.add_node(InputOp(), [], Tensor("w", (6, 8)), node_id="w")
    g.add_node(RmsNormOp(eps=1e-6), ["x", "nw"], Tensor("normalized", (2, 8)), node_id="normalized")
    g.add_node(LinearOp(), ["normalized", "w"], Tensor("out", (2, 6)), node_id="out")
    g.inputs, g.outputs = ["x", "nw", "w"], ["out"]
    return g


def test_single_read_norm_linear_still_fuses():
    """The repeated-reduce guard must not block the intended computed-A norm→linear cone."""
    result = _decompose_and_fuse(_make_norm_linear())
    assert len(_kernel_nodes(result)) == 1


def _make_projection_norm():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 8)), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (6, 8)), node_id="w")
    g.add_node(InputOp(), [], Tensor("nw", (6,)), node_id="nw")
    g.add_node(LinearOp(), ["x", "w"], Tensor("projection", (2, 6)), node_id="projection")
    g.add_node(RmsNormOp(eps=1e-6), ["projection", "nw"], Tensor("out", (2, 6)), node_id="out")
    g.inputs, g.outputs = ["x", "w", "nw"], ["out"]
    return g


def test_projection_feeding_rms_fuses_despite_nested_reductions():
    """Recognition coverage is not a fusion gate: projection and RMSNorm form one kernel."""
    result = _decompose_and_fuse(_make_projection_norm())
    kernels = _kernel_nodes(result)
    assert [node.id for node in kernels] == ["out"]


def test_projection_norm_nested_fusion_is_correct():
    inputs = {
        "x": rng.standard_normal((2, 8)).astype(np.float32),
        "w": rng.standard_normal((6, 8)).astype(np.float32),
        "nw": rng.standard_normal((6,)).astype(np.float32),
    }
    _assert_correctness(_make_projection_norm, inputs)


def _make_shared_broadcast_chain():
    """A scalar broadcast (shared) feeding two *further* broadcasts that each feed
    a downstream multiply — mirrors the full-model RoPE/mask shape:
    ``scalar -> [1,1,4,8] (shared) -> {[1,3,4,8], [1,2,4,8]} -> multiply``.

    The intermediate broadcasts are the regression trigger: lowering gives each a
    node id (``loop_<id>``) that differs from its output Tensor name, so when the
    split rule peels one onto a private copy it MUST rename the new node's
    ``Write.output`` to its new id. Forgetting that leaves the node writing the
    old buf — ``splice_graph`` (which assumes Write.output == node id) then can't
    fold it into the downstream multiply, and a pure-indexmap copy survives."""
    from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to
    from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import const_bc

    g = Graph()
    g.add_node(InputOp(), [], Tensor("mq", (1, 3, 4, 8)), node_id="mq")
    g.add_node(InputOp(), [], Tensor("mk", (1, 2, 4, 8)), node_id="mk")
    shared = const_bc(g, name="half", value=0.5, target_shape=(1, 1, 4, 8), dtype="f32")
    bq = broadcast_to(g, shared.id, (1, 3, 4, 8))
    bk = broadcast_to(g, shared.id, (1, 2, 4, 8))
    g.add_node(ElementwiseOp("multiply"), ["mq", bq.id], Tensor("fq", (1, 3, 4, 8)), node_id="fq")
    g.add_node(ElementwiseOp("multiply"), ["mk", bk.id], Tensor("fk", (1, 2, 4, 8)), node_id="fk")
    g.inputs, g.outputs = ["mq", "mk"], ["fq", "fk"]
    return g


def test_shared_broadcast_chain_no_pure_indexmap_remains():
    """Regression: the intermediate broadcasts (node id != output name) must fully
    fold — no pure-indexmap copy left writing a stale buf."""
    result = _fuse(_make_shared_broadcast_chain())
    assert _pure_indexmap_kernels(result) == []


def test_shared_broadcast_chain_correctness():
    mq = rng.standard_normal((1, 3, 4, 8)).astype(np.float32)
    mk = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)
    _assert_correctness(_make_shared_broadcast_chain, {"mq": mq, "mk": mk})


@pytest.mark.parametrize("rows", [4, "num_tokens"])
def test_output_reshape_folds_into_reduce_producer(rows):
    """A graph-output flat-address identity joins its producer's output equivalence cluster.

    The splicer retargets the producer's ``Write`` to the output shape with clean affine indices
    instead of reconstructing its reduction at the flatten's div/mod-indexed loads. A symbolic
    leading dimension — a serving twin's token axis — rides through as itself: the layout the
    proof is about is the static rest, and declining it left every per-head statistic of a
    projection inlined once per output column.
    """
    from emmy.compiler.dim import Dim

    H, D = 3, 8

    def make_graph():
        # Producer: per-head scale-by-row-sum (a reduce + sweep per (row, head) — reduce-heavy).
        producer = LoopOp(
            body=parse_body(
                f"""
                for a0 in 0..{rows}:
                    for a1 in 0..{H}:
                        for a2 in 0..{D}:
                            in0 = load x[a0, a1, a2]
                            acc <- add(acc, in0) over a2
                        for a3 in 0..{D}:
                            in1 = load x[a0, a1, a3]
                            v0 = multiply(in1, acc)
                            y[a0, a1, a3] = v0
                """
            )
        )
        # Consumer: the traced flatten (4, H, D) -> (4, H*D) — a flat-memory identity copy.
        copy = LoopOp(
            body=parse_body(
                f"""
                for b0 in 0..{rows}:
                    for b1 in 0..{H * D}:
                        c0 = load y[b0, b1 / {D}, b1 % {D}]
                        out[b0, b1] = c0
                """
            )
        )
        g = Graph()
        g.add_node(InputOp(), [], Tensor("x", (rows, H, D)), node_id="x")
        g.add_node(producer, ["x"], Tensor("y", (rows, H, D)), node_id="y")
        g.add_node(copy, ["y"], Tensor("out", (rows, H * D)), node_id="out")
        g.inputs, g.outputs = ["x"], ["out"]
        return g

    fused = Pipeline.build(["loop/fusion"]).run(make_graph())
    kernels = _kernel_nodes(fused)
    assert len(kernels) == 1, f"the flatten copy must fold into its producer: {[n.id for n in kernels]}"
    writes = [s for s in kernels[0].op.body.iter() if isinstance(s, Write)]
    assert len(writes) == 1 and writes[0].output == "out"
    idx = writes[0].index
    assert len(idx) == 2, "the retargeted Write indexes the flat output shape"
    assert "/" not in str(idx[1]) and "%" not in str(idx[1]), f"clean affine index expected: {idx[1]}"
    # The producer's loops carry the kernel: no loop over the flat width, under which the reduce
    # would run once per output column.
    assert not any(loop.axis.extent == Dim(H * D) for loop in kernels[0].op.body.loops), "the reduce runs per column"

    if rows == "num_tokens":
        return  # the loop runner binds no symbolic extent; the static row exercises the values
    x = rng.standard_normal((4, H, D)).astype(np.float32)
    before = _run(make_graph(), {"x": x})
    after = _run(fused, {"x": x})
    _assert_close(before, after)


# ===================================================================
# Flash P@V deferral vs residual epilogue: the contraction halves must
# reunite past an exp-bearing residual stream
# ===================================================================


def _make_pending_product_into_exp_residual_add():
    """The mid-fusion state the engine reaches on every transformer layer past the first: the
    decomposed o_proj's sum-reduce already merged into the residual add (which also reads the
    residual stream ``res``), the bare product ``ew`` still materialized, and ``res`` one
    producer hop from an exp (the previous layer's silu sigmoid / softmax). The product must
    still merge into the add's reduce — the flash P@V deferral must not mistake the post-reduce
    residual operand for a V operand (it kept every o_proj product materialized: a (b, s, k, n)
    gmem scratch per layer, 17 GB at S=4096 on the Qwen3 embed trunk)."""
    S, K, N = 4, 8, 6

    ew = LoopOp(
        body=parse_body(
            f"""
            for a0 in 0..{S}:
                for a1 in 0..{K}:
                    for a2 in 0..{N}:
                        i0 = load act[a0, a1]
                        i1 = load w[a2, a1]
                        v0 = multiply(i0, i1)
                        ew[a0, a1, a2] = v0
            """
        )
    )
    e = LoopOp(
        body=parse_body(
            f"""
            for a0 in 0..{S}:
                for a1 in 0..{N}:
                    c0 = load r[a0, a1]
                    c1 = exp(c0)
                    e[a0, a1] = c1
            """
        )
    )
    res = LoopOp(
        body=parse_body(
            f"""
            for a0 in 0..{S}:
                for a1 in 0..{N}:
                    d0 = load r[a0, a1]
                    d1 = load e[a0, a1]
                    d2 = add(d0, d1)
                    res[a0, a1] = d2
            """
        )
    )
    add13 = LoopOp(
        body=parse_body(
            f"""
            for a0 in 0..{S}:
                for a1 in 0..{N}:
                    for a2 in 0..{K}:
                        in0 = load ew[a0, a2, a1]
                        acc0 <- add(acc0, in0) over a2
                    in1 = load res[a0, a1]
                    v1 = add(acc0, in1)
                    y[a0, a1] = v1
            """
        )
    )

    g = Graph()
    g.add_node(InputOp(), [], Tensor("act", (S, K)), node_id="act")
    g.add_node(InputOp(), [], Tensor("w", (N, K)), node_id="w")
    g.add_node(InputOp(), [], Tensor("r", (S, N)), node_id="r")
    g.add_node(ew, ["act", "w"], Tensor("ew", (S, K, N)), node_id="ew")
    g.add_node(e, ["r"], Tensor("e", (S, N)), node_id="e")
    g.add_node(res, ["r", "e"], Tensor("res", (S, N)), node_id="res")
    g.add_node(add13, ["ew", "res"], Tensor("y", (S, N)), node_id="y")
    # ``res`` doubles as a graph output — the residual stream has other readers in the real
    # model, so the exp-bearing chain can never be absorbed into the consumer and the guard
    # decides the product's fate alone.
    g.inputs, g.outputs = ["act", "w", "r"], ["y", "res"]
    return g


def test_pending_product_reunites_past_exp_residual():
    fused = Pipeline.build(["loop/fusion"]).run(_make_pending_product_into_exp_residual_add())
    bare = [n.id for n in _kernel_nodes(fused) if not _has_update(n.op.body) and len(n.output.shape) > 2]
    assert bare == [], f"bare product left materialized: {bare}"


def test_pending_product_exp_residual_correctness():
    act = rng.standard_normal((4, 8)).astype(np.float32)
    w = rng.standard_normal((6, 8)).astype(np.float32)
    r = rng.standard_normal((4, 6)).astype(np.float32)
    _assert_correctness(_make_pending_product_into_exp_residual_add, {"act": act, "w": w, "r": r})


def test_product_reduction_fuses_before_upstream_activation():
    """An activation feeding a decomposed contraction must not strand its M×K×N product."""
    graph = _make_pending_product_into_exp_residual_add()
    graph.rename_node("act", "act_src")
    activation = LoopOp(
        body=parse_body(
            """
            for a0 in 0..4:
                for a1 in 0..8:
                    x = load act_src[a0, a1]
                    xa = tanh(x)
                    act[a0, a1] = xa
            """
        )
    )
    graph.add_node(activation, ["act_src"], Tensor("act", (4, 8)), node_id="act")
    graph.replace_input("ew", "act_src", "act")

    before = graph.copy()
    fused = Pipeline.build(["loop/fusion"]).run(graph)
    bare = [node.id for node in _kernel_nodes(fused) if not _has_update(node.op.body) and len(node.output.shape) > 2]
    assert bare == [], f"activation fusion stranded a product workspace: {bare}"

    inputs = {
        "act_src": rng.standard_normal((4, 8)).astype(np.float32),
        "w": rng.standard_normal((6, 8)).astype(np.float32),
        "r": rng.standard_normal((4, 6)).astype(np.float32),
    }
    _assert_close(_run(before, inputs), _run(fused, inputs))


def test_a_load_that_says_another_type_than_its_buffer_is_refused():
    """A load says the type of the buffer it reads, and the buffer's tensor says it too: the two are one fact. A load
    that says f16 of an f32 buffer is an error, not a conversion, and the rule that types the loads says so."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4,)), node_id="x")
    body = parse_body(
        """
        for a0 in 0..4:
            f16 xv = load x[a0]
            out[a0] = xv
        """
    )
    graph.add_node(LoopOp(body=body), ["x"], Tensor("out", (4,)), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    with pytest.raises(ValueError, match="the load of 'x' says f16, and its buffer is f32"):
        Pipeline.build(["loop/fusion"]).run(graph)
