"""``020_operation_texts`` writes an operation Loop IR does not hold as its text over the ones it does."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from emmy.compiler.backend import torch_ref
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Assign
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.pipeline import LOOP_PASSES, TENSOR_PASSES, Pattern, Pipeline
from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import open_fragment
from emmy.compiler.pipeline.pipeline import Rule

_VALUES = [-8.0, -5.0, -3.0, -1.5, -0.25, 0.0, 0.5, 1.0, 2.75, 5.0, 8.0]
_OTHERS = [2.0, -3.0, -3.0, 1.5, 4.0, 0.0, 0.5, -1.0, 3.0, 5.0, -2.0]
_TORCH = {
    "sigmoid": torch.sigmoid,
    "silu": F.silu,
    "softplus": F.softplus,
    "gelu": F.gelu,
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "relu": torch.relu,
    "square": torch.square,
    "reciprocal": torch.reciprocal,
    "ceil": torch.ceil,
    "fmod": torch.fmod,
    "bitwise_not": torch.bitwise_not,
    "greater": torch.gt,
    "greater_equal": torch.ge,
    "not_equal": torch.ne,
    "logical_and": torch.logical_and,
    "logical_or": torch.logical_or,
}
_TRUTH = ("greater", "greater_equal", "not_equal", "logical_and", "logical_or")
_DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32, "i64": torch.int64, "bool": torch.bool}
_FLOATS = ("sigmoid", "silu", "softplus", "gelu", "gelu_tanh", "relu", "square", "reciprocal", "ceil", *_TRUTH)
_CASES = [(name, dtype) for name in _FLOATS for dtype in ("f16", "bf16", "f32")]
_CASES += [(name, "i64") for name in ("relu", "square", "fmod", "bitwise_not", *_TRUTH)]
_CASES += [(name, "bool") for name in ("bitwise_not", "not_equal", "logical_and", "logical_or")]


def _operation(name: str, dtype: str, count: int = len(_VALUES)) -> Graph:
    """One node of the operation ``name`` over inputs of ``dtype``."""
    graph = Graph()
    names = ["x", "y"][: ElementwiseOp(name).arity]
    for given in names:
        graph.add_node(InputOp(), [], Tensor(given, (count,), dtype), node_id=given)
    graph.add_node(ElementwiseOp(name), names, Tensor("out", (count,), "bool" if name in _TRUTH else dtype), node_id="out")
    graph.inputs, graph.outputs = names, ["out"]
    return graph


def _written(graph: Graph) -> Graph:
    return Pipeline.build(TENSOR_PASSES).run(graph)


def _computed(graph: Graph, *given: torch.Tensor) -> torch.Tensor:
    """``graph`` computed step by step: over floats by torch, each step rounded to the type its node states, and over
    whole numbers and truth values by the NumPy backend, which rounds nothing."""
    if graph.nodes[graph.outputs[0]].output.dtype.name in ("bool", "i64"):
        feed = {
            name: (value.float() if value.is_floating_point() else value).numpy() for name, value in zip(graph.inputs, given, strict=True)
        }
        result = NumpyBackend().run(graph, input_data=feed)[0].outputs[graph.outputs[0]]
        return torch.from_numpy(np.asarray(result)).to(_DTYPES[graph.nodes[graph.outputs[0]].output.dtype.name])
    fn, inputs = torch_ref.build_callable(graph, dict(zip(graph.inputs, given, strict=True)))
    return fn(*inputs)


def _units(got: torch.Tensor, want: torch.Tensor, near: float = 0.0) -> float:
    """The largest distance of two tensors of one half type, in units in the last place, among the values further apart
    than ``near``."""
    ordered = [torch.where(bits < 0, -(bits.int() & 0x7FFF), bits.int()) for bits in (got.view(torch.int16), want.view(torch.int16))]
    return int(torch.where((got.float() - want.float()).abs() <= near, 0, (ordered[0] - ordered[1]).abs()).max())


@pytest.mark.parametrize(("name", "dtype"), _CASES)
def test_a_text_holds_what_loop_ir_does_and_computes_what_torch_does(name, dtype):
    given = [torch.tensor(values).to(_DTYPES[dtype]) for values in (_VALUES, _OTHERS)][: ElementwiseOp(name).arity]
    if name == "fmod":
        given[1] = torch.where(given[1] == 0, 7, given[1])
    written = _written(_operation(name, dtype))
    assert all(node.op.op.in_loop for node in written.nodes.values() if isinstance(node.op, ElementwiseOp))
    got, want = _computed(written, *given), _TORCH[name](*given)
    assert got.dtype == want.dtype
    if dtype in ("f16", "bf16") and name not in _TRUTH:
        # A half is an f32 rounded, and holds what that f32 is held to below: ``1 + erf(-3.5)`` of a ``gelu`` cancels to a
        # value torch itself gives as -1.19e-6 on one CPU and -1.49e-6 on another, 32 units above and 8 below the exact one.
        assert _units(got, want, near=1e-6) <= 1
    elif dtype == "f32" and name not in _TRUTH:
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    else:
        assert got.tolist() == want.tolist()


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize(("name", "at", "true"), [("gelu", -3.0, -0.0040496941), ("softplus", -5.0, 0.0067153485)])
def test_a_composite_below_f32_is_rounded_once(name, at, true, dtype):
    """With each step rounded to the type, ``gelu(-3)`` was -0.00586 at bf16 and ``softplus(-5)`` 0.00778."""
    got = _computed(_written(_operation(name, dtype, 2)), torch.tensor([at, at], dtype=_DTYPES[dtype]))
    assert _units(got, torch.tensor([true, true]).to(_DTYPES[dtype])) <= 1


def test_every_half_of_a_sigmoid_is_within_a_unit_of_torch():
    values = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16).view(torch.float16)
    values = values[values.abs() <= 8]
    got = _computed(_written(_operation("sigmoid", "f16", len(values))), values)
    assert _units(got, torch.sigmoid(values)) <= 1


def test_a_maximum_with_zero_of_a_nan_is_zero():
    """As on the card. Torch gives the NaN."""
    kernel = next(
        node.op for node in Pipeline.build(LOOP_PASSES).run(_operation("relu", "f32", 2)).nodes.values() if isinstance(node.op, LoopOp)
    )
    assert np.asarray(kernel.forward(np.array([np.nan, 2.0], dtype=np.float32))).ravel().tolist() == [0.0, 2.0]


@pytest.mark.parametrize("name", ["not_equal", "bitwise_not", "logical_and", "logical_or"])
def test_the_host_computes_a_truth_value_of_a_kernel(name):
    """The C++ the host runs: ``1 - (x == y)`` declared a truth value."""
    dtype = "bool" if name == "bitwise_not" else "f32"
    kernel = next(
        node.op for node in Pipeline.build(LOOP_PASSES).run(_operation(name, dtype)).nodes.values() if isinstance(node.op, LoopOp)
    )
    given = [torch.tensor(values).to(_DTYPES[dtype]) for values in (_VALUES, _OTHERS)][: len(kernel.inputs)]
    by_name = dict(zip(("x", "y"), given, strict=False))
    got = np.asarray(kernel.forward(*[by_name[given].numpy() for given in kernel.inputs])).ravel().astype(bool)
    assert got.tolist() == _TORCH[name](*given).tolist()


def test_an_operation_another_rule_writes_is_replaced():
    """The rules of the pass run until none applies: a rule that comes after this one may write a composite."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4,)), node_id="x")
    graph.add_node(ElementwiseOp("tanh"), ["x"], Tensor("out", (4,)), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    pipeline = Pipeline.build(TENSOR_PASSES)
    decomposition = pipeline.passes[0]

    def write_sigmoid(match, root, out):
        written = open_fragment(match.graph, root.inputs)
        written.outputs = [written.add_node(ElementwiseOp("sigmoid"), root.inputs, Tensor(out.name, out.shape, out.dtype))]
        return written

    rule = Rule(
        "999_writes_a_sigmoid",
        [Pattern("root", ElementwiseOp, {"fn": "tanh"})],
        write_sigmoid,
        ("match", "root", "out"),
        pass_=decomposition,
    )
    decomposition.rules.append(rule)
    written = pipeline.run(graph)
    names = {node.op.name for node in written.nodes.values() if isinstance(node.op, ElementwiseOp)}
    assert names == {"negative", "exp", "add", "divide"}


def test_the_lift_refuses_an_operation_loop_ir_does_not_hold():
    with pytest.raises(ValueError, match="cannot hold 'arctan'"):
        Pipeline.build(LOOP_PASSES).run(_operation("arctan", "f32"))


def test_a_kernel_states_each_type_of_a_composite():
    """An f16 value is widened once and rounded once, and a square is rounded before anything reads it."""
    for name, last in (("gelu", "multiply"), ("square", None)):
        kernel = next(
            node.op for node in Pipeline.build(LOOP_PASSES).run(_operation(name, "f16")).nodes.values() if isinstance(node.op, LoopOp)
        )
        assigns = [stmt for stmt in kernel.written_out().body.iter() if isinstance(stmt, Assign)]
        assert assigns[0].dtype.name == "f32" and assigns[-1].dtype.name == "f16"
        assert all(stmt.dtype is None or stmt.dtype.name == "f32" for stmt in assigns[:-1])
        assert (assigns[-1].value.operation.name if last else None) == last
