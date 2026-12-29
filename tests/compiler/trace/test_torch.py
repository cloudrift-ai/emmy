"""Tests for the torch_trace module: op handlers, edge cases, and helpers.

Supplements test_torch_trace.py (which only has 2 smoke tests) with
targeted coverage of individual op handlers and helper functions.
These tests require PyTorch.
"""

import pytest

from emmy.compiler.trace.torch import has_torch
from tests.compiler.helpers import requires_cuda

pytestmark = pytest.mark.skipif(not has_torch(), reason="PyTorch not available")


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


def test_get_reduce_axis_from_list():
    """_get_reduce_axis extracts the first axis from a list arg."""
    from emmy.compiler.trace.torch import _get_reduce_axis

    class FakeNode:
        args = [None, [2, 3]]

    assert _get_reduce_axis(FakeNode()) == 2


def test_get_reduce_axis_scalar():
    """_get_reduce_axis handles a scalar axis."""
    from emmy.compiler.trace.torch import _get_reduce_axis

    class FakeNode:
        args = [None, -1]

    assert _get_reduce_axis(FakeNode()) == -1


def test_get_reduce_axis_default():
    """_get_reduce_axis defaults to -1 when no axis arg is present."""
    from emmy.compiler.trace.torch import _get_reduce_axis

    class FakeNode:
        args = [None]

    assert _get_reduce_axis(FakeNode()) == -1


def test_op_name_aten_format():
    """_op_name extracts short name from aten.xxx.yyy targets."""
    from emmy.compiler.trace.torch import _op_name

    # _op_name returns the raw aten short name; ATEN→numpy translation
    # (``mul`` → ``multiply``) happens later in _handle_call_function.
    assert _op_name("aten.mul.Tensor") == "mul"
    assert _op_name("aten.linear.default") == "linear"
    assert _op_name("aten.scaled_dot_product_attention.default") == "scaled_dot_product_attention"


def test_op_name_non_aten():
    """_op_name returns None for non-ATen targets."""
    from emmy.compiler.trace.torch import _op_name

    assert _op_name("some.custom.op") is None
    assert _op_name("prims.convert_element_type.default") is None


def test_resolve_inputs_scalars_become_constants():
    """Scalar args (int, float) are promoted to ConstantOp nodes."""
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.trace.torch import _resolve_inputs

    g = Graph()
    x = g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (4,)), node_id="x")
    node_map = {"x_fx": x}

    class FakeNode:
        name = "test"
        args = []

    # Non-scalar, non-node arg: no constant created.
    class FakeNodeScalar:
        name = "test_s"
        args = []

    # With a scalar arg.
    class FakeNodeWithScalar:
        name = "test_ws"

    FakeNodeWithScalar.args = [type("FN", (), {"name": "x_fx"})(), 1e-5]
    result = _resolve_inputs(FakeNodeWithScalar, node_map, g)
    assert len(result) == 2
    assert result[0] == x
    # Second is a constant node.
    const_node = g.nodes[result[1]]
    assert isinstance(const_node.op, ConstantOp)


# ---------------------------------------------------------------------------
# Module tracing: elementwise ops
# ---------------------------------------------------------------------------


def test_trace_all_elementwise_ops():
    """All supported elementwise ops trace without errors."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    class AllOps(nn.Module):
        def forward(self, x):
            a = torch.neg(x)
            b = torch.exp(a)
            c = torch.abs(b)
            d = torch.tanh(c)
            return d

    m = AllOps()
    x = torch.randn(2, 3)
    g = trace_module(m, (x,))

    fns = {n.op.name for n in g.nodes.values() if isinstance(n.op, ElementwiseOp)}
    assert "negative" in fns
    assert "exp" in fns
    assert "abs" in fns
    assert "tanh" in fns


def test_trace_binary_ops():
    """Binary ops (add, sub, mul, div) trace correctly with two inputs."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    class BinaryOps(nn.Module):
        def forward(self, x, y):
            return (x + y) * (x - y) / (x + 1e-5)

    m = BinaryOps()
    x = torch.randn(4)
    y = torch.randn(4)
    g = trace_module(m, (x, y))

    fns = {n.op.name for n in g.nodes.values() if isinstance(n.op, ElementwiseOp)}
    assert "add" in fns
    assert "subtract" in fns
    assert "multiply" in fns
    assert "divide" in fns


@pytest.mark.parametrize(("mode", "operation"), [(None, "divide"), ("floor", "floor_divide"), ("trunc", "trunc_divide")])
def test_a_division_traces_to_the_quotient_its_rounding_mode_names(mode, operation):
    """``torch.div`` with no rounding mode is the true quotient, with ``"floor"`` its floor and with ``"trunc"`` the
    quotient rounded toward zero."""
    import torch

    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    class Div(torch.nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode

        def forward(self, x, y):
            return torch.div(x, y, rounding_mode=self.mode)

    x, y = torch.tensor([7, -7]), torch.tensor([2, 2])
    g = trace_module(Div(mode), (x, y))
    assert {n.op.name for n in g.nodes.values() if isinstance(n.op, ElementwiseOp)} == {operation}


@pytest.mark.parametrize(
    ("form", "dtype", "scalar", "value"),
    [
        (lambda t: t == 2**53 + 1, "int64", "i64", 2**53 + 1),
        (lambda t: t == 300, "uint8", "u8", 44),
        (lambda t: t + 2**40, "int32", "i32", 0),
        (lambda t: t > 0.5, "int64", "f32", 0.5),
        (lambda t: t > 0.5, "float16", "f32", 0.5),
    ],
)
def test_a_scalar_is_held_as_torch_promotes_it(form, dtype, scalar, value):
    """An integer scalar against an integer tensor is an integer of the tensor's dtype, as torch promotes them, held
    whole and wrapped to that dtype as torch wraps it: 2**53 + 1 stays itself, where a float would round it, and 300
    against a u8 tensor is 44. A float scalar a comparison reads stays an f32 constant."""
    import torch

    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.trace.torch import trace_module

    class Scalar(torch.nn.Module):
        def forward(self, t):
            return form(t)

    g = trace_module(Scalar(), (torch.ones(2, dtype=getattr(torch, dtype)),))
    (constant,) = [n for n in g.nodes.values() if isinstance(n.op, ConstantOp)]
    assert (constant.outputs[0].dtype.name, constant.op.value) == (scalar, value)


_ARGUMENTS = {
    "cat": lambda torch, x: torch.cat([x, x], dim=-1),
    "slice": lambda torch, x: x[..., 1:-1],
    "narrow": lambda torch, x: x.narrow(-1, 1, 2),
    "select": lambda torch, x: x.select(-1, -2),
    "transpose": lambda torch, x: x.transpose(-1, -2),
    "flatten": lambda torch, x: x.unsqueeze(-1).flatten(-2),
    "roll": lambda torch, x: x.roll(-1, -1),
    "sum": lambda torch, x: x.sum(-1, keepdim=True),
    "expand": lambda torch, x: x[:, :1].expand(-1, 4),
    "reshape": lambda torch, x: x.reshape(-1, 2),
    "pad": lambda torch, x: torch.nn.functional.pad(x, (1, -1)),
    "cumsum": lambda torch, x: x.cumsum(-1),
    "softmax": lambda torch, x: x.softmax(-1),
    "add": lambda torch, x: x + (-1),
    "masked_fill": lambda torch, x: x.masked_fill(x > 2, -1),
}
_FLOATS = ("bfloat16", "float16", "float32")


@pytest.mark.parametrize("dtype", [*_FLOATS, "uint8", "int16"])
@pytest.mark.parametrize("form", _ARGUMENTS)
def test_an_argument_of_an_operation_keeps_its_value_at_every_dtype(form, dtype):
    """An integer that is an argument of the operation (an axis, a bound, a size, a pad width) is no element of the
    data and has no tensor dtype to wrap to: ``cat(..., dim=-1)`` of a bf16 or u8 tensor concatenates along the last
    axis, not along axis 65535 or 255. An integer element still takes the tensor's dtype (``add`` and ``masked_fill``
    of -1), and a float dtype holds it as the number it is. Each form runs as eager does."""
    import numpy as np
    import torch

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.dtype import decode_bf16
    from emmy.compiler.trace.torch import trace_module

    if form in ("cumsum", "softmax") and dtype not in _FLOATS:
        pytest.skip("an integer cumsum widens to i64, which the trace refuses; softmax takes a float")

    class Form(torch.nn.Module):
        def forward(self, x):
            return _ARGUMENTS[form](torch, x)

    x = (torch.arange(12).reshape(3, 4) % 5).to(getattr(torch, dtype))
    graph = trace_module(Form(), (x,))
    bf16 = dtype == "bfloat16"
    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: (x.view(torch.uint16) if bf16 else x).numpy()})
    got = next(iter(result.outputs.values()))
    got = decode_bf16(got) if bf16 else got
    want = Form()(x)
    np.testing.assert_allclose(got, (want.float() if bf16 else want).numpy(), rtol=1e-2)


def test_trace_bool_mask_ops():
    """Bool-output mask ops trace: the whole-model explicit-mask construction
    (comparisons feeding torch.where) carries dtype 'bool' on its outputs, and
    the scalar literal a comparison consumes stays f32 — it compares in the
    operand's domain, not bool (the gemma-4 whole-model trace failure)."""
    import torch
    import torch.nn as nn

    from emmy.compiler.dtype import BOOL, F32
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.trace.torch import trace_module

    class MaskedFill(nn.Module):
        def forward(self, x):
            mask = x > 0.5
            return torch.where(mask, x, torch.zeros_like(x))

    m = MaskedFill()
    x = torch.randn(4, 4)
    g = trace_module(m, (x,))

    assert BOOL in {n.output.dtype for n in g.nodes.values()}
    consts = [n for n in g.nodes.values() if isinstance(n.op, ConstantOp) and n.op.value == 0.5]
    assert consts and all(n.output.dtype is F32 for n in consts)


# ---------------------------------------------------------------------------
# Module tracing: reductions
# ---------------------------------------------------------------------------


def test_trace_sum_reduction():
    """aten.sum traces to ReduceOp with correct axis."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ReduceOp
    from emmy.compiler.trace.torch import trace_module

    class SumReduce(nn.Module):
        def forward(self, x):
            return x.sum(dim=-1)

    m = SumReduce()
    x = torch.randn(4, 8)
    g = trace_module(m, (x,))

    reduces = [n for n in g.nodes.values() if isinstance(n.op, ReduceOp)]
    assert len(reduces) >= 1
    assert reduces[0].op.name == "add"


def test_trace_cumsum_as_static_scan_preserves_axis_and_values():
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.tensor.ir import ScanOp
    from emmy.compiler.trace.torch import trace_module

    class CumulativeSum(nn.Module):
        def forward(self, x):
            return torch.cumsum(x, dim=-2)

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    graph = trace_module(CumulativeSum(), (x,))
    scans = [node for node in graph.nodes.values() if isinstance(node.op, ScanOp)]

    assert len(scans) == 1
    assert scans[0].op.name == "add"
    assert scans[0].op.axis == -2
    result, _ = NumpyBackend().run(graph, input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_array_equal(result.outputs[graph.outputs[0]], CumulativeSum()(x).numpy())


def test_trace_cumsum_rejects_dynamic_axis():
    from types import SimpleNamespace

    import torch

    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.trace.torch import _handle_call_function

    graph = Graph()
    source_id = graph.add_node(InputOp(), [], Tensor("x", (2, 3)), node_id="x")
    source = SimpleNamespace(name="x_fx")
    fx_node = SimpleNamespace(
        target=torch.ops.aten.cumsum.default,
        args=(source, SimpleNamespace(name="dynamic_axis")),
        kwargs={},
        meta={"val": torch.empty((2, 3))},
        name="cumsum",
    )

    with pytest.raises(NotImplementedError, match="static integer axis"):
        _handle_call_function(graph, fx_node, {source.name: source_id})


def test_trace_cumsum_rejects_dtype_override():
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class WideningCumulativeSum(nn.Module):
        def forward(self, x):
            return torch.cumsum(x, dim=-1, dtype=torch.float32)

    with pytest.raises(NotImplementedError, match="dtype override"):
        trace_module(WideningCumulativeSum(), (torch.randn(2, 3, dtype=torch.float16),))


def test_a_product_over_an_axis_is_not_traced_as_a_product_of_two_operands():
    """``aten.prod`` has no mapping. Its name is a second name of the multiply a fold by it combines with, and read so
    it would trace to a multiply of the operand by its axis."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class Product(nn.Module):
        def forward(self, x):
            return x.prod(dim=-1)

    with pytest.raises(NotImplementedError, match="aten.prod"):
        trace_module(Product(), (torch.randn(4, 8),))


def test_a_shift_by_the_operator_traces_to_the_right_shift():
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    class Shift(nn.Module):
        def forward(self, x):
            return x >> 3

    graph = trace_module(Shift(), (torch.arange(64),))
    assert [n.op.name for n in graph.nodes.values() if isinstance(n.op, ElementwiseOp)] == ["right_shift"]


def test_trace_max_reduction():
    """aten.amax traces to a reduction by the maximum: ``amax`` is a second name of it."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ReduceOp
    from emmy.compiler.trace.torch import trace_module

    class MaxReduce(nn.Module):
        def forward(self, x):
            return x.amax(dim=-1)

    m = MaxReduce()
    x = torch.randn(4, 8)
    g = trace_module(m, (x,))

    reduces = [n for n in g.nodes.values() if isinstance(n.op, ReduceOp)]
    assert len(reduces) >= 1
    assert reduces[0].op.name == "maximum"


# ---------------------------------------------------------------------------
# Module tracing: structural ops
# ---------------------------------------------------------------------------


def test_trace_reshape():
    """view/reshape traces to ReshapeOp."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import ReshapeOp
    from emmy.compiler.trace.torch import trace_module

    class Reshape(nn.Module):
        def forward(self, x):
            return x.view(2, 6)

    m = Reshape()
    x = torch.randn(3, 4)
    g = trace_module(m, (x,))

    reshapes = [n for n in g.nodes.values() if isinstance(n.op, ReshapeOp)]
    assert len(reshapes) >= 1


def test_trace_flatten_is_reshape():
    """aten.flatten changes rank and must not enter the elementwise fallback."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import ReshapeOp
    from emmy.compiler.trace.torch import trace_module

    class FlattenModule(nn.Module):
        def forward(self, x):
            return x.flatten(2)

    g = trace_module(FlattenModule(), (torch.randn(1, 8, 4, 16),))
    reshapes = [n for n in g.nodes.values() if isinstance(n.op, ReshapeOp)]
    assert len(reshapes) == 1
    assert tuple(reshapes[0].output.shape) == (1, 8, 64)


def test_trace_new_zeros_constructs_declared_shape_and_matches_eager():
    """``Tensor.new_zeros`` constructs a tensor; its source is not an elementwise operand."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class NewZeros(nn.Module):
        def forward(self, x):
            return x.new_zeros((x.shape[0], x.shape[1], 8, 16))

    x = torch.randn(1, 3, 4, 32)
    graph = trace_module(NewZeros(), (x,))
    assert tuple(graph.nodes[graph.outputs[0]].output.shape) == (1, 3, 8, 16)
    assert any(isinstance(node.op, ConstantOp) and node.op.value == 0.0 for node in graph.nodes.values())
    assert isinstance(graph.nodes[graph.outputs[0]].op, IndexMapOp)

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, NewZeros()(x).numpy())


def test_trace_new_full_constructs_declared_shape_and_matches_eager():
    """``Tensor.new_full`` uses a static fill scalar, not receiver values."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.trace.torch import trace_module

    class NewFull(nn.Module):
        def forward(self, x):
            return x.new_full((x.shape[0], x.shape[1], 8, 16), float("-inf"))

    x = torch.randn(1, 3, 4, 32)
    graph = trace_module(NewFull(), (x,))
    fill_nodes = [node for node in graph.nodes.values() if isinstance(node.op, ConstantOp) and node.op.value == float("-inf")]
    assert len(fill_nodes) == 1
    assert tuple(graph.nodes[graph.outputs[0]].output.shape) == (1, 3, 8, 16)

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, NewFull()(x).numpy())


def test_trace_copy_uses_broadcast_source_values_and_matches_eager():
    """``copy_(dest, src)`` produces broadcast source values; destination values are discarded."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Copy(nn.Module):
        def forward(self, template, source):
            return template.new_zeros((1, 3, 8, 16)).copy_(source)

    template = torch.randn(1, 3, 4, 32)
    source = torch.randn(1, 1, 8, 16)
    graph = trace_module(Copy(), (template, source))
    output = graph.nodes[graph.outputs[0]]
    assert isinstance(output.op, IndexMapOp)
    assert tuple(output.output.shape) == (1, 3, 8, 16)

    backend = NumpyBackend()
    input_data = {name: value.numpy() for name, value in zip(graph.inputs, (template, source), strict=True)}
    result, _ = backend.run(backend.compile(graph), input_data=input_data)
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, Copy()(template, source).numpy())


def test_trace_static_local_slice_copies_reach_reads_of_the_base():
    """Sequential writes through static slices of a local tensor reach its later reads, as in eager."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.trace.torch import trace_module

    class CopyThenReadBase(nn.Module):
        def forward(self, template, right_kv, right_gate, shifted_kv, shifted_gate):
            new_kv = template.new_zeros((1, 3, 8, 16))
            new_gate = template.new_full((1, 3, 8, 16), float("-inf"))
            new_kv[:, :, 4:] = right_kv
            new_gate[:, :, 4:] = right_gate
            new_kv[:, 1:, :4] = shifted_kv
            new_gate[:, 1:, :4] = shifted_gate
            return (new_kv * new_gate.softmax(dim=2, dtype=torch.float32).to(new_kv.dtype)).sum(dim=2)

    template = torch.randn(1, 3, 4, 32)
    right_kv = torch.randn(1, 3, 4, 16)
    right_gate = torch.randn(1, 3, 4, 16)
    shifted_kv = torch.randn(1, 2, 4, 16)
    shifted_gate = torch.randn(1, 2, 4, 16)
    values = (template, right_kv, right_gate, shifted_kv, shifted_gate)
    graph = trace_module(CopyThenReadBase(), values)

    backend = NumpyBackend()
    result, _ = backend.run(
        backend.compile(graph), input_data={name: value.numpy() for name, value in zip(graph.inputs, values, strict=True)}
    )
    got = next(iter(result.outputs.values()))
    np.testing.assert_allclose(got, CopyThenReadBase()(*values).numpy(), rtol=1e-6, atol=1e-6)

    lowered = Pipeline.build(LOOP_PASSES).run(graph)
    assert all(isinstance(node.op, (InputOp, ConstantOp, LoopOp)) for node in lowered.nodes.values())


def test_trace_qwen_chunk_recurrence_writes_reach_its_local_bases():
    """Sequential select/slice writes into Qwen's computed attention matrix and local output reach their later reads."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class ChunkRecurrence(nn.Module):
        def forward(self, x):
            attn = -(x @ x.transpose(-1, -2))
            for i in range(1, 4):
                row = attn[..., i, :i].clone()
                sub = attn[..., :i, :i].clone()
                attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
            output = torch.zeros_like(attn)
            output[..., 0, :].copy_(attn[..., 0, :])
            return attn, output

    torch.manual_seed(0)
    x = torch.randn(2, 4, 4)
    graph = trace_module(ChunkRecurrence(), (x,))
    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    with torch.no_grad():
        expected = ChunkRecurrence()(x)
    for got, want in zip(result.outputs.values(), expected, strict=True):
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-5)


def test_trace_treats_empty_static_local_slice_copy_as_noop():
    """An empty local write preserves its base without loading a zero-sized source."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.trace.torch import trace_module

    class EmptyCopy(nn.Module):
        def forward(self, template, source):
            base = template.new_full((2, 5), 3.0)
            base[:, 2:2].copy_(source)
            return base

    values = (torch.randn(1), torch.randn(2, 0))
    graph = trace_module(EmptyCopy(), values)
    backend = NumpyBackend()
    result, _ = backend.run(
        backend.compile(graph), input_data={name: value.numpy() for name, value in zip(graph.inputs, values, strict=True)}
    )
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, EmptyCopy()(*values).numpy())

    lowered = Pipeline.build(LOOP_PASSES).run(graph)
    assert all(isinstance(node.op, (InputOp, ConstantOp, LoopOp)) for node in lowered.nodes.values())


def test_trace_copy_observed_through_preexisting_alias_matches_eager():
    """A view made before the write sees the write, as in eager: functionalization regenerates it from the base."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class CopyThenReadOldView(nn.Module):
        def forward(self, template, source):
            base = template.new_zeros((1, 3, 8, 16))
            old_view = base[:, 1:]
            base[:, 1:].copy_(source)
            return old_view + 1.0

    values = (torch.randn(1, 3, 4, 32), torch.randn(1, 2, 8, 16))
    graph = trace_module(CopyThenReadOldView(), values)
    result, _ = NumpyBackend().run(graph, input_data={name: v.numpy() for name, v in zip(graph.inputs, values, strict=True)})
    np.testing.assert_allclose(result.outputs[graph.outputs[0]], CopyThenReadOldView()(*values).numpy(), rtol=1e-6)


def test_trace_rejects_copy_mutation_through_nonunit_slice():
    """A strided destination is outside the static contiguous-slice update form."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class StridedCopy(nn.Module):
        def forward(self, template, source):
            base = template.new_zeros((1, 4, 8))
            base[:, ::2].copy_(source)
            return base

    with pytest.raises(NotImplementedError, match="slice(_scatter)? requires .*step 1"):
        trace_module(StridedCopy(), (torch.randn(1), torch.randn(1, 2, 8)))


@pytest.mark.parametrize(
    ("shape", "shift", "dim"),
    [
        ((3, 4), 2, 0),
        ((2, 5), -1, 1),
        ((2, 1), 3, 1),
    ],
)
def test_trace_roll_lowers_to_index_map_and_matches_eager(shape, shift, dim):
    """Static roll is finite-domain coordinate remapping for either shift direction."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Roll(nn.Module):
        def forward(self, x):
            return torch.roll(x, shift, dim)

    x = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape)
    graph = trace_module(Roll(), (x,))
    assert isinstance(graph.nodes[graph.outputs[0]].op, IndexMapOp)

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Roll()(x).numpy())


def test_trace_rejects_multidimensional_roll_until_its_regions_are_bounded():
    """The affine lowering stays fail-closed instead of admitting a non-affine modulo map."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class MultiRoll(nn.Module):
        def forward(self, x):
            return torch.roll(x, shifts=(1, 2), dims=(0, 1))

    with pytest.raises(NotImplementedError, match="exactly one dimension"):
        trace_module(MultiRoll(), (torch.randn(3, 4),))


def test_trace_select_lowers_rank_reducing_view_and_matches_eager():
    """Select fixes one input coordinate while removing that axis from the output."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Select(nn.Module):
        def forward(self, x):
            return x.select(1, -1)

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    graph = trace_module(Select(), (x,))
    assert isinstance(graph.nodes[graph.outputs[0]].op, IndexMapOp)

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Select()(x).numpy())


def test_trace_static_arange_uses_range_op_and_replays_as_a_constant_source():
    """Static arange is value construction, not elementwise np.arange over a broadcast stop."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import ConstantOp
    from emmy.compiler.ir.tensor.ir import RangeOp
    from emmy.compiler.loader.binder import evaluate_source_graph
    from emmy.compiler.pipeline import TENSOR_PASSES, Pipeline
    from emmy.compiler.trace.torch import trace_module

    class Positions(nn.Module):
        def forward(self, x):
            return torch.arange(x.shape[-1], device=x.device)

    x = torch.arange(8, dtype=torch.int64).reshape(2, 4)
    graph = trace_module(Positions(), (x,))
    assert any(isinstance(node.op, RangeOp) for node in graph.nodes.values())
    # The stop is read off the call: no scalar constant is traced for it.
    assert not any(isinstance(node.op, ConstantOp) for node in graph.nodes.values())

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Positions()(x).numpy())

    folded = Pipeline.build(TENSOR_PASSES).run(graph)
    [positions] = [
        node.op.source_graph for node in folded.nodes.values() if isinstance(node.op, ConstantOp) and node.op.source_graph is not None
    ]
    np.testing.assert_array_equal(evaluate_source_graph(positions, {}), np.arange(4))


def test_trace_rejects_noninteger_arange():
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class FloatRange(nn.Module):
        def forward(self, x):
            return x + torch.arange(0.0, 2.0, 0.5, device=x.device)

    with pytest.raises(NotImplementedError, match="static integer start, stop, and step"):
        trace_module(FloatRange(), (torch.randn(4),))


@pytest.mark.parametrize(("shape", "dtype"), [((4, 4), "float32"), ((3, 5), "float16")])
def test_trace_static_eye_uses_index_map_and_matches_eager(shape, dtype):
    """Eye is a diagonal coordinate map with typed scalar sources, not an elementwise function."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.tensor.ir import ElementwiseOp, IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Eye(nn.Module):
        def forward(self, x):
            if x.shape[0] == x.shape[1]:
                return x + torch.eye(x.shape[0], dtype=x.dtype, device=x.device)
            return x + torch.eye(x.shape[0], x.shape[1], dtype=x.dtype, device=x.device)

    x = torch.zeros(shape, dtype=getattr(torch, dtype))
    graph = trace_module(Eye(), (x,))
    eye_maps = [node for node in graph.nodes.values() if isinstance(node.op, IndexMapOp) and len(node.op.sources) == 2]
    assert len(eye_maps) == 1
    assert not any(isinstance(node.op, ElementwiseOp) and node.op.fn == "eye" for node in graph.nodes.values())

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    got = next(iter(result.outputs.values()))
    expected = Eye()(x)
    assert got.dtype == expected.numpy().dtype
    np.testing.assert_array_equal(got, expected.numpy())


def test_trace_eye_rejects_symbolic_dimensions():
    """Dynamic eye extents cannot be serialized as static IndexMap output dimensions."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class DynamicEye(nn.Module):
        def forward(self, x):
            return torch.eye(x.shape[0], x.shape[1], dtype=x.dtype, device=x.device)

    rows = torch.export.Dim("rows", min=2, max=8)
    columns = torch.export.Dim("columns", min=2, max=8)
    with pytest.raises(NotImplementedError, match="static integer dimensions"):
        trace_module(
            DynamicEye(),
            (torch.randn(3, 5),),
            dynamic_shapes={"x": {0: rows, 1: columns}},
        )


@pytest.mark.parametrize(
    ("target_name", "kwargs", "message"),
    [
        ("default", {"layout": "sparse"}, "strided layout"),
        ("default", {"pin_memory": True}, "pinned-memory"),
        ("default", {"requires_grad": True}, "unsupported keyword arguments"),
        ("out", {}, "unsupported aten.eye overload"),
    ],
)
def test_trace_eye_rejects_unrepresented_constructor_semantics(target_name, kwargs, message):
    """Eye options without stable tensor-IR fields fail before any invalid node is added."""
    from types import SimpleNamespace

    import torch

    from emmy.compiler.graph import Graph
    from emmy.compiler.trace.torch import _handle_call_function

    if kwargs.get("layout") == "sparse":
        kwargs = {"layout": torch.sparse_coo}
    fx_node = SimpleNamespace(
        target=getattr(torch.ops.aten.eye, target_name),
        args=(3,),
        kwargs=kwargs,
        meta={"val": torch.empty((3, 3))},
        name="eye",
    )
    graph = Graph()
    with pytest.raises(NotImplementedError, match=message):
        _handle_call_function(graph, fx_node, {})
    assert not graph.nodes


def test_trace_ling_mtp_roll_select_fill_reaches_the_rolled_base():
    """Ling's exact MTP token shift: a fill through a select of the rolled base reaches the base."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.trace.torch import trace_module

    class TokenShift(nn.Module):
        def forward(self, input_ids):
            shifted = torch.roll(input_ids, shifts=-1, dims=-1)
            shifted.select(-1, -1).fill_(0)
            return shifted

    input_ids = torch.arange(16, dtype=torch.int64).reshape(2, 8)
    graph = trace_module(TokenShift(), (input_ids,))

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: input_ids.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), TokenShift()(input_ids).numpy())

    lowered = Pipeline.build(LOOP_PASSES).run(graph)
    assert all(isinstance(node.op, (InputOp, ConstantOp, LoopOp)) for node in lowered.nodes.values())


def test_trace_fill_through_input_is_refused_and_through_preexisting_alias_matches_eager():
    """A write into an input is refused; a view made before a local write sees it, as in eager."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class FillInput(nn.Module):
        def forward(self, x):
            x.select(1, -1).fill_(0)
            return x

    class FillThenReadOldView(nn.Module):
        def forward(self, x):
            shifted = torch.roll(x, -1, 1)
            old_view = shifted.select(1, 0)
            shifted.select(1, -1).fill_(0)
            return old_view

    x = torch.randn(2, 8)
    with pytest.raises(NotImplementedError, match="writes an input, parameter or buffer in place"):
        trace_module(FillInput(), (x,))
    graph = trace_module(FillThenReadOldView(), (x,))
    result, _ = NumpyBackend().run(graph, input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_allclose(result.outputs[graph.outputs[0]], FillThenReadOldView()(x).numpy(), rtol=1e-6)


def test_trace_rejects_in_place_write_to_input_parameter_or_buffer():
    """The graph has no write-back, so a dropped in-place write would leave the caller's tensor unchanged."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class AddInput(nn.Module):
        def forward(self, x):
            x.add_(1)
            return x * 3

    class ScaleBuffer(nn.Module):  # the write is never read back, and still changes the module
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(8))

        def forward(self, x):
            self.count.view(2, 4).mul_(2)
            return x + 1

    for module in (AddInput(), ScaleBuffer()):
        with pytest.raises(NotImplementedError, match="writes an input, parameter or buffer in place"):
            trace_module(module, (torch.randn(8),))


@pytest.mark.parametrize(
    "write",
    [
        lambda x, cache: x.add_(1),
        lambda x, cache: cache[:, 1:3].copy_(x[:, :2]),  # slice_scatter
        lambda x, cache: cache[:, 2].copy_(x[:, 0]),  # select_scatter
        lambda x, cache: (x.mul_(3), cache.mul_(2)),
    ],
    ids=["add_", "slice", "select", "two_writes"],
)
def test_trace_functional_returns_each_written_value_after_the_outputs(write):
    """Each write becomes a graph output after the module's own, mapped to the input it updates."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module_functional

    class Write(nn.Module):
        def forward(self, x, cache):
            write(x, cache)
            return x.sum(-1) + cache.sum(-1)

    x, cache = torch.randn(4, 4), torch.randn(4, 4)
    graph, writes = trace_module_functional(Write(), (x, cache))
    expected_inputs = {"x": x.clone(), "cache": cache.clone()}
    expected = Write()(*expected_inputs.values())

    result, _ = NumpyBackend().run(graph, input_data={"x": x.numpy(), "cache": cache.numpy()})
    np.testing.assert_allclose(result.outputs[graph.outputs[0]], expected.numpy(), rtol=1e-6)
    assert set(writes.values()) <= {"x", "cache"} and writes
    for output, name in writes.items():
        assert graph.outputs.index(output) > 0
        np.testing.assert_allclose(result.outputs[output], expected_inputs[name].numpy(), rtol=1e-6)


@pytest.mark.parametrize(
    "write",
    [lambda y: y[:, :2].add_(1), lambda y: y.masked_fill_(y > 0, 0.0)],
    ids=["slice_add_", "masked_fill_"],
)
def test_trace_in_place_write_to_an_intermediate_reaches_its_later_reads(write):
    """A write into the module's own tensor is functionalized like one into an input."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class Write(nn.Module):
        def forward(self, x):
            y = x * 2
            write(y)
            return y

    x = torch.randn(4, 4)
    graph = trace_module(Write(), (x,))
    result, _ = NumpyBackend().run(graph, input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_allclose(result.outputs[graph.outputs[0]], Write()(x).numpy(), rtol=1e-6)


def test_trace_exports_in_inference_grad_mode_without_higher_order_wrapper():
    """A ``no_grad`` helper must export its tensor ops directly, not as a tuple-valued HOP."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class NoGradPair(nn.Module):
        @torch.no_grad()
        def trig(self, x):
            return x.cos(), x.sin()

        def forward(self, x):
            return self.trig(x)

    x = torch.randn(2, 3)
    graph = trace_module(NoGradPair(), (x,))
    assert len(graph.outputs) == 2

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    for got, expected in zip(result.outputs.values(), NoGradPair()(x), strict=True):
        np.testing.assert_allclose(got, expected.numpy(), rtol=1e-6, atol=1e-6)


def test_trace_masked_fill_lowers_to_ternary_where_and_matches_eager():
    """Scalar masked fill preserves ``-inf`` exactly; arithmetic selection would create NaNs."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    class MaskedFill(nn.Module):
        def forward(self, x, mask):
            return x.masked_fill(mask, float("-inf"))

    x = torch.randn(1, 3, 4)
    mask = torch.tensor([[[False, True, False, True]]])
    graph = trace_module(MaskedFill(), (x, mask))
    where_nodes = [node for node in graph.nodes.values() if isinstance(node.op, ElementwiseOp) and node.op.name == "where"]
    assert len(where_nodes) == 1 and where_nodes[0].op.arity == 3

    backend = LoopBackend()
    compiled = backend.compile(graph)
    input_data = {name: value.numpy() for name, value in zip(compiled.inputs, (x, mask), strict=True)}
    result, _ = backend.run(compiled, input_data=input_data)
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, MaskedFill()(x, mask).numpy())


def test_trace_triangular_filters_lower_to_index_maps_and_match_eager():
    """Function and tensor triangular APIs select the last two axes and zero the rest."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class TriangularFilters(nn.Module):
        def forward(self, x):
            return torch.triu(x, diagonal=1), x.tril(diagonal=-1)

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    graph = trace_module(TriangularFilters(), (x,))
    triangular_maps = [node for node in graph.nodes.values() if isinstance(node.op, IndexMapOp) and len(node.op.sources) == 2]
    assert len(triangular_maps) == 2

    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    with torch.no_grad():
        expected = TriangularFilters()(x)
    for got, want in zip(result.outputs.values(), expected, strict=True):
        np.testing.assert_array_equal(got, want.numpy())


def test_trace_transpose():
    """aten.transpose traces to TransposeOp."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import TransposeOp
    from emmy.compiler.trace.torch import trace_module

    class Transpose(nn.Module):
        def forward(self, x):
            return x.transpose(0, 1)

    m = Transpose()
    x = torch.randn(3, 4)
    g = trace_module(m, (x,))

    transposes = [n for n in g.nodes.values() if isinstance(n.op, TransposeOp)]
    assert len(transposes) >= 1


# ---------------------------------------------------------------------------
# Module tracing: linear / matmul decomposition
# ---------------------------------------------------------------------------


def test_trace_linear_produces_linearop():
    """nn.Linear produces a single LinearOp node (not decomposed)."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.trace.torch import trace_module

    linear = nn.Linear(8, 4, bias=False)
    x = torch.randn(2, 8)
    g = trace_module(linear, (x,))

    has_linear = any(isinstance(n.op, LinearOp) for n in g.nodes.values())
    assert has_linear, "Linear should produce a LinearOp node"


def test_trace_linear_with_bias():
    """nn.Linear with bias produces LinearOp with has_bias=True."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.trace.torch import trace_module

    linear = nn.Linear(8, 4, bias=True)
    x = torch.randn(2, 8)
    g = trace_module(linear, (x,))

    linear_nodes = [n for n in g.nodes.values() if isinstance(n.op, LinearOp)]
    assert len(linear_nodes) == 1
    assert linear_nodes[0].op.has_bias, "Linear with bias should have has_bias=True"


def test_trace_bmm_produces_matmul_and_matches_eager():
    """aten.bmm is the fixed-rank spelling of the existing batched MatmulOp."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.frontend.ir import MatmulOp
    from emmy.compiler.trace.torch import trace_module

    class BatchMatmul(nn.Module):
        def forward(self, a, b):
            return torch.bmm(a, b)

    a = torch.randn(2, 3, 4)
    b = torch.randn(2, 4, 5)
    graph = trace_module(BatchMatmul(), (a, b))
    assert sum(isinstance(node.op, MatmulOp) for node in graph.nodes.values()) == 1

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(
        compiled,
        input_data={compiled.inputs[0]: a.numpy(), compiled.inputs[1]: b.numpy()},
    )
    got = next(iter(result.outputs.values()))
    np.testing.assert_allclose(got, torch.bmm(a, b).numpy(), rtol=1e-5, atol=1e-5)


def test_trace_permute_moves_data_and_matches_eager():
    """aten.permute reorders the elements: a TransposeOp over the full permutation, not a reshape of the same bytes.
    A permute that moves only size-1 axes keeps every element in place and stays a reshape."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.frontend.ir import ReshapeOp, TransposeOp
    from emmy.compiler.trace.torch import trace_module

    class Permute(nn.Module):
        def __init__(self, dims):
            super().__init__()
            self.dims = dims

        def forward(self, x):
            return x.permute(*self.dims) * 2.0

    backend = LoopBackend()
    for shape, dims in (((3, 4), (1, 0)), ((2, 3, 4), (2, 0, 1)), ((2, 3, 4), (0, 2, 1)), ((2, 3, 4), (-1, 0, -2))):
        x = torch.randn(*shape)
        graph = trace_module(Permute(dims), (x,))
        assert any(isinstance(node.op, TransposeOp) for node in graph.nodes.values())
        compiled = backend.compile(graph)
        result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
        np.testing.assert_array_equal(next(iter(result.outputs.values())), Permute(dims)(x).numpy())

    graph = trace_module(Permute((1, 0, 2)), (torch.randn(1, 3, 4),))
    assert not any(isinstance(node.op, TransposeOp) for node in graph.nodes.values())
    assert any(isinstance(node.op, ReshapeOp) for node in graph.nodes.values())


def test_trace_default_softplus_is_stable_frontend_op():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    class Softplus(nn.Module):
        def forward(self, x):
            return F.softplus(x)

    graph = trace_module(Softplus(), (torch.randn(2, 8),))
    ops = [node.op.name for node in graph.nodes.values() if isinstance(node.op, ElementwiseOp)]
    assert ops == ["softplus"]


def test_trace_simple_tensor_index_is_gather_and_matches_eager():
    """``table[index]`` is the axis-zero embedding form of GatherOp."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import GatherOp
    from emmy.compiler.trace.torch import trace_module

    class Index(nn.Module):
        def forward(self, table, indices):
            return table[indices]

    table = torch.randn(10, 6)
    indices = torch.tensor([3, 1, 7, 3], dtype=torch.long)
    graph = trace_module(Index(), (table, indices))
    gathers = [node for node in graph.nodes.values() if isinstance(node.op, GatherOp)]
    assert len(gathers) == 1 and gathers[0].op.axis == 0

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(
        compiled,
        input_data={compiled.inputs[0]: table.numpy(), compiled.inputs[1]: indices.numpy()},
    )
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, table[indices].numpy())


# ---------------------------------------------------------------------------
# Module tracing: pass-through ops
# ---------------------------------------------------------------------------


def test_trace_passthrough_ops_no_extra_nodes():
    """contiguous/clone produce no new IR nodes (pass-through)."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class PassThrough(nn.Module):
        def forward(self, x):
            return x.contiguous()

    m = PassThrough()
    x = torch.randn(2, 3)
    g = trace_module(m, (x,))

    # Should just have input(s) — contiguous is a no-op.
    assert len(g.outputs) >= 1


def test_trace_refuses_a_stepped_slice():
    """A slice's step has no index-map form yet; dropping it would read every row."""
    import torch

    from emmy.compiler.trace.torch import trace_module

    class Stepped(torch.nn.Module):
        def forward(self, x):
            return x[:, 1::2] * 2.0

    with pytest.raises(NotImplementedError, match="step 1"):
        trace_module(Stepped(), (torch.randn(2, 8),))


def test_trace_zero_width_pad_is_an_alias():
    """A statically empty pad preserves the input tensor and storage without a copy node."""
    import torch
    import torch.nn.functional as F  # noqa: N812
    from torch import nn

    from emmy.compiler.trace.torch import trace_module

    class EmptyPad(nn.Module):
        def forward(self, x):
            return F.pad(x, (0, 0))

    graph = trace_module(EmptyPad(), (torch.randn(2, 3),))
    assert graph.outputs == graph.inputs
    assert len(graph.nodes) == 1


@pytest.mark.parametrize("length", [1, 16, 63, 64, 65])
def test_trace_chunk_padding_matches_torch(run_graph, dtype, length):
    """Chunk padding preserves every input row and fills only the tail with zero."""
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    from emmy.compiler.trace.torch import trace_module

    class Pad(nn.Module):
        def forward(self, x):
            return F.pad(x + 1, (0, 0, 0, (-x.shape[-2]) % 64))

    x = np.arange(length * 3, dtype=np.float32).reshape(1, length, 3).astype(dtype.np)
    module = Pad()
    graph = trace_module(module, (torch.from_numpy(x),))
    actual = run_graph(graph, {graph.inputs[0]: x})[graph.outputs[0]]
    np.testing.assert_array_equal(actual, module(torch.from_numpy(x)).numpy())


@pytest.mark.parametrize("shape,padding", [((2, 3), (2, 1, 1, 2)), ((0, 3), (0, 0, 1, 2)), ((2, 7), (-3, 0)), ((3, 7), (-2, 1, 1, -1))])
def test_trace_padding_guards_source_coordinates(run_graph, shape, padding):
    """Padding, cropping and empty inputs must never produce an out-of-bounds read."""
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    from emmy.compiler.trace.torch import trace_module

    class Pad(nn.Module):
        def forward(self, x):
            return F.pad(x, padding)

    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    module = Pad()
    graph = trace_module(module, (torch.from_numpy(x),))
    actual = run_graph(graph, {graph.inputs[0]: x})[graph.outputs[0]]
    np.testing.assert_array_equal(actual, module(torch.from_numpy(x)).numpy())


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_trace_empty_module():
    """Identity module produces a valid graph."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class Identity(nn.Module):
        def forward(self, x):
            return x

    m = Identity()
    x = torch.randn(4)
    g = trace_module(m, (x,))

    assert len(g.inputs) >= 1
    assert len(g.outputs) >= 1


def test_trace_multiple_outputs():
    """Module returning a tuple produces multiple graph outputs."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class MultiOut(nn.Module):
        def forward(self, x):
            return x + 1, x * 2

    m = MultiOut()
    x = torch.randn(4)
    g = trace_module(m, (x,))

    assert len(g.outputs) == 2


@pytest.mark.parametrize(
    ("width", "expected_widths", "expected_starts"),
    [
        (6, (2, 2, 2), (0, 2, 4)),
        (7, (3, 3, 1), (0, 3, 6)),
        (2, (1, 1), (0, 1)),
    ],
)
def test_trace_chunk_materializes_static_slices_and_matches_eager(width, expected_widths, expected_starts):
    """Divisible and uneven ``aten.chunk`` outputs become cumulative slices with
    PyTorch's exact output shapes and values."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.frontend.ir import SliceOp
    from emmy.compiler.trace.torch import trace_module

    class Chunk(nn.Module):
        def forward(self, x):
            return torch.chunk(x, 3, dim=1)

    x = torch.arange(2 * width, dtype=torch.float32).reshape(2, width)
    graph = trace_module(Chunk(), (x,))
    slices = [node for node in graph.nodes.values() if isinstance(node.op, SliceOp)]
    assert tuple(node.op.start for node in slices) == expected_starts
    assert tuple(node.output.shape[1].as_static() for node in slices) == expected_widths

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
    for got, expected in zip(result.outputs.values(), torch.chunk(x, 3, dim=1), strict=True):
        np.testing.assert_array_equal(got, expected.numpy())


def test_trace_chunk_getitem_routes_to_selected_slice():
    """A downstream tuple getitem aliases the requested chunk, not the chunk input."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import SliceOp
    from emmy.compiler.trace.torch import trace_module

    class MiddleChunk(nn.Module):
        def forward(self, x):
            return torch.chunk(x, 3, dim=-1)[1]

    graph = trace_module(MiddleChunk(), (torch.randn(2, 7),))
    output = graph.nodes[graph.outputs[0]]
    assert isinstance(output.op, SliceOp)
    assert output.op.start == 3
    assert output.output.shape[-1].as_static() == 3


def test_trace_split_with_sizes_materializes_static_slices_and_matches_eager():
    """Non-uniform static splits use the same cumulative-slice representation as chunk."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.frontend.ir import SliceOp
    from emmy.compiler.trace.torch import trace_module

    class Split(nn.Module):
        def forward(self, x):
            return torch.split(x, (2, 3, 1), dim=-1)

    x = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    graph = trace_module(Split(), (x,))
    slices = [node for node in graph.nodes.values() if isinstance(node.op, SliceOp)]
    assert tuple(node.op.start for node in slices) == (0, 2, 5)
    assert tuple(node.output.shape[-1].as_static() for node in slices) == (2, 3, 1)

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
    for got, expected in zip(result.outputs.values(), torch.split(x, (2, 3, 1), dim=-1), strict=True):
        np.testing.assert_array_equal(got, expected.numpy())


def test_trace_split_by_size_matches_chunk_with_and_without_an_in_place_write():
    """``torch.split`` by one size is the spelling functionalization gives ``chunk``; an in-place write upstream of
    the split changes neither the output slices nor the values (functionalization may re-split per output)."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.frontend.ir import SliceOp
    from emmy.compiler.trace.torch import trace_module

    class Split(nn.Module):
        def forward(self, x):
            return torch.split(x * 2, 3, dim=-1)

    class WrittenThenChunked(nn.Module):
        def forward(self, x):
            y = x * 2
            y.mul_(1)
            return torch.chunk(y, 3, dim=-1)

    x = torch.arange(14, dtype=torch.float32).reshape(2, 7)
    for module in (Split(), WrittenThenChunked()):
        graph = trace_module(module, (x,))
        slices = [graph.nodes[name] for name in graph.outputs]
        assert all(isinstance(node.op, SliceOp) for node in slices)
        assert tuple(node.op.start for node in slices) == (0, 3, 6)
        assert tuple(node.output.shape[-1].as_static() for node in slices) == (3, 3, 1)
        backend = LoopBackend()
        compiled = backend.compile(graph)
        result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
        for got, expected in zip(result.outputs.values(), torch.split(x * 2, 3, dim=-1), strict=True):
            np.testing.assert_array_equal(got, expected.numpy())


def test_trace_unbind_materializes_axis_index_maps_and_matches_eager():
    """Unbind results fix the removed input coordinate to each tuple index."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Unbind(nn.Module):
        def forward(self, x):
            return torch.unbind(x, dim=1)

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    graph = trace_module(Unbind(), (x,))
    maps = [node for node in graph.nodes.values() if isinstance(node.op, IndexMapOp)]
    assert len(maps) == 3
    assert all(tuple(node.output.shape) == (2, 4) for node in maps)

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
    for got, expected in zip(result.outputs.values(), torch.unbind(x, dim=1), strict=True):
        np.testing.assert_array_equal(got, expected.numpy())


def test_trace_repeat_interleave_materializes_index_map_and_matches_eager():
    """A scalar repeat maps each output coordinate back by integer division."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Repeat(nn.Module):
        def forward(self, x):
            return torch.repeat_interleave(x, 2, dim=-1)

    x = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    graph = trace_module(Repeat(), (x,))
    maps = [node for node in graph.nodes.values() if isinstance(node.op, IndexMapOp)]
    assert len(maps) == 1
    assert tuple(maps[0].output.shape) == (2, 2, 6)

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, torch.repeat_interleave(x, 2, dim=-1).numpy())


def test_trace_stack_materializes_multi_source_index_map_and_matches_eager():
    """Stack selects one source by the inserted output-axis coordinate."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Stack(nn.Module):
        def forward(self, x, y, z):
            return torch.stack((x, y, z), dim=1)

    inputs = tuple(torch.arange(8, dtype=torch.float32).reshape(2, 4) + offset for offset in (0, 10, 20))
    graph = trace_module(Stack(), inputs)
    maps = [node for node in graph.nodes.values() if isinstance(node.op, IndexMapOp)]
    assert len(maps) == 1
    assert tuple(maps[0].output.shape) == (2, 3, 4)

    backend = LoopBackend()
    compiled = backend.compile(graph)
    input_data = {name: value.numpy() for name, value in zip(compiled.inputs, inputs, strict=True)}
    result, _ = backend.run(compiled, input_data=input_data)
    got = next(iter(result.outputs.values()))
    np.testing.assert_array_equal(got, torch.stack(inputs, dim=1).numpy())


def test_trace_max_dim_values_lowers_reduction_and_matches_eager():
    """The values item of max.dim is a normal maximum reduction."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import ReduceOp
    from emmy.compiler.trace.torch import trace_module

    class MaxValues(nn.Module):
        def forward(self, x):
            return x.max(dim=-1, keepdim=True).values

    x = torch.randn(2, 3, 8)
    graph = trace_module(MaxValues(), (x,))
    reduces = [node for node in graph.nodes.values() if isinstance(node.op, ReduceOp)]
    assert len(reduces) == 1

    backend = LoopBackend()
    compiled = backend.compile(graph)
    result, _ = backend.run(compiled, input_data={compiled.inputs[0]: x.numpy()})
    got = next(iter(result.outputs.values()))
    np.testing.assert_allclose(got, x.max(dim=-1, keepdim=True).values.numpy(), rtol=1e-6, atol=1e-6)


def test_trace_max_dim_indices_rejected():
    """Argmax indices need their own stable IR semantics; never alias them to values."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class MaxIndices(nn.Module):
        def forward(self, x):
            return x.max(dim=-1).indices

    with pytest.raises(NotImplementedError, match="argmax indices"):
        trace_module(MaxIndices(), (torch.randn(2, 8),))


def test_trace_split_rejects_a_nonconstant_dimension():
    """A dynamic split dimension fails explicitly instead of producing a bad tuple alias."""
    from types import SimpleNamespace

    import torch

    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.trace.torch import _handle_split

    graph = Graph()
    source_id = graph.add_node(InputOp(), [], Tensor("x", (2, 6)), node_id="x")
    source = SimpleNamespace(name="x")
    fx_node = SimpleNamespace(
        name="chunk",
        args=(source, 3, object()),
        meta={"val": [torch.empty(2, 2), torch.empty(2, 2), torch.empty(2, 2)]},
    )
    with pytest.raises(NotImplementedError, match="dimension"):
        _handle_split(graph, fx_node, {"x": source_id}, op_name="chunk")


def test_trace_chunk_rejects_dynamic_chunked_extent():
    """A symbolic output extent cannot be encoded as a static SliceOp window."""
    from types import SimpleNamespace

    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.trace.torch import _handle_split

    graph = Graph()
    source_id = graph.add_node(InputOp(), [], Tensor("x", (2, "seq_len")), node_id="x")
    source = SimpleNamespace(name="x")
    symbolic_extent = object()
    value = SimpleNamespace(shape=(2, symbolic_extent), dtype="float32")
    fx_node = SimpleNamespace(name="chunk", args=(source, 3, 1), meta={"val": [value]})
    with pytest.raises(NotImplementedError, match="dynamic split dimension"):
        _handle_split(graph, fx_node, {"x": source_id}, op_name="chunk")


def test_trace_rejects_unmapped_multi_output_op():
    """Multi-output aten ops without a tracer mapping (e.g. ``aten.topk``) raise
    instead of being silently dropped into an arity-broken graph."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class TopK(nn.Module):
        def forward(self, x):
            values, _ = torch.topk(x, 2, dim=-1)
            return values * 2.0

    with pytest.raises(NotImplementedError, match="topk"):
        trace_module(TopK(), (torch.randn(2, 8),))


def test_trace_prunes_output_dead_local_mutation_before_unsupported_op_mapping():
    """An unobserved local scatter branch is not part of the exported function value.

    The export keeps the dead branch, but Emmy walks only output-live nodes. A live
    topk remains covered by ``test_trace_rejects_unmapped_multi_output_op`` above.
    """
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class DeadTopKScatter(nn.Module):
        def forward(self, x):
            _values, indices = torch.topk(x, x.shape[-1], dim=-1)
            local = x.new_full((x.shape[0], x.shape[1] + 1), float("-inf"))
            local.scatter_(-1, indices, 0.0)
            local[..., : x.shape[-1]]  # noqa: B018 — deliberately dead descendant
            return x * 2.0

    module = DeadTopKScatter()
    x = torch.randn(2, 8)
    exported = torch.export.export(module, (x,))
    assert any("aten.topk" in str(node.target) for node in exported.graph_module.graph.nodes)

    graph = trace_module(module, (x,))
    assert all("topk" not in node.id for node in graph.nodes.values())
    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_allclose(next(iter(result.outputs.values())), (x * 2.0).numpy(), rtol=1e-6, atol=1e-6)


def test_trace_keeps_a_mutation_through_a_view_of_the_output():
    """A write whose return is unused still reaches the output when its receiver aliases the returned tensor."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class ReturnedAliasMutation(nn.Module):
        def forward(self, x):
            shifted = torch.roll(x, -1, 1)
            shifted[:, -1].fill_(0)
            return shifted

    x = torch.arange(9, dtype=torch.float32).reshape(1, 9)
    graph = trace_module(ReturnedAliasMutation(), (x,))
    result, _ = NumpyBackend().run(graph, input_data={graph.inputs[0]: x.numpy()})
    np.testing.assert_array_equal(result.outputs[graph.outputs[0]], ReturnedAliasMutation()(x).numpy())


def test_trace_chunk_rejects_invalid_tuple_index():
    """Invalid tuple getitem indices name the tuple arity in the error."""
    from types import SimpleNamespace

    from emmy.compiler.trace.torch import _handle_getitem

    source = SimpleNamespace(name="chunk")
    fx_node = SimpleNamespace(name="getitem", args=(source, 3))
    with pytest.raises(IndexError, match="out of range for 3 outputs"):
        _handle_getitem(fx_node, {"chunk": ("slice0", "slice1", "slice2")})


def test_trace_expand_is_broadcast_not_reshape():
    """``expand`` (size-1 -> N) is a broadcast, not a reshape: it changes the
    element count. Tracing it as a ``ReshapeOp`` makes the decomposition apply
    flat-offset semantics to the broadcast dim — for GQA's repeat_kv (expand
    then reshape) that yields a ``q_head % kv_heads`` index instead of
    ``q_head // n_rep``. It must trace to a broadcast ``IndexMapOp``."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.frontend.ir import ReshapeOp
    from emmy.compiler.ir.tensor.ir import IndexMapOp
    from emmy.compiler.trace.torch import trace_module

    class Expand(nn.Module):
        def forward(self, x):  # (1, 8, 1, 4) -> (1, 8, 2, 4)
            return x.expand(1, 8, 2, 4)

    g = trace_module(Expand(), (torch.randn(1, 8, 1, 4),))
    assert any(isinstance(n.op, IndexMapOp) for n in g.nodes.values()), "expand should produce a broadcast IndexMapOp"
    assert not any(isinstance(n.op, ReshapeOp) for n in g.nodes.values()), "expand must not be a ReshapeOp"


def test_trace_repeat_kv_correct():
    """GQA ``repeat_kv`` (expand + reshape) maps output head ``h`` to KV head
    ``h // n_rep``. Regression for expand-as-reshape giving ``h % kv_heads``
    (so query head 8 wrongly read KV head 0 instead of 4)."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.trace.torch import trace_module

    KV, NREP, S, Dh = 8, 2, 4, 16

    class RepeatKV(nn.Module):
        def forward(self, k):
            b, h, s, d = k.shape
            return k[:, :, None, :, :].expand(b, h, NREP, s, d).reshape(b, h * NREP, s, d)

    k = torch.randn(1, KV, S, Dh)
    ref = RepeatKV()(k).detach().numpy()
    g = trace_module(RepeatKV(), (k,))
    be = LoopBackend()
    out = list(be.run(be.compile(g), input_data={g.inputs[0]: k.numpy()})[0].outputs.values())[0]
    np.testing.assert_allclose(np.asarray(out).reshape(ref.shape), ref, rtol=1e-5, atol=1e-5)


def test_inference_dropout_leaves_no_op():
    """Inference dropout is the identity: functionalization drops it before the walker runs, so the graph holds
    neither a ``dropout`` nor a passthrough ``copy``. Phi3-family layers (Phi-4-mini) emit such a node."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)
            self.drop = nn.Dropout(0.5)

        def forward(self, x):
            return self.drop(self.lin(x))

    g = trace_module(M().eval(), (torch.randn(2, 8),))
    ew_names = [n.op.op.name for n in g.nodes.values() if type(n.op).__name__ == "ElementwiseOp"]
    assert "dropout" not in ew_names
    assert "copy" not in ew_names


def test_dtype_changing_cast_is_a_real_node_not_an_alias():
    """``to`` / ``type_as`` alias their input ONLY when the dtype is unchanged. A cast that
    actually narrows must survive tracing, or the wider dtype propagates forward: Gemma's
    RMSNorm computes the statistic in f32 (``x.float()``) and closes with ``.type_as(x)``, so
    dropping that cast left the norm OUTPUT f32 and every downstream projection a mixed
    f32xf16 contraction — which is not offered the staged transports. The f32 statistic itself
    must be preserved (squaring gemma activations in f16 overflows above |x|=256)."""
    import torch
    from torch import nn

    from emmy.compiler.trace.torch import trace_module

    class Norm(nn.Module):
        def forward(self, x):
            stat = torch.pow(x.float().pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)
            return (x.float() * stat).type_as(x)

    g = trace_module(Norm().eval(), (torch.randn(4, 16, dtype=torch.float16),))
    out = g.nodes[g.outputs[0]]
    assert out.output.dtype.name == "f16", "the closing type_as must narrow the traced output"
    # ...and the statistic really was computed wide — a node upstream still carries f32.
    assert any(n.output.dtype.name == "f32" for n in g.nodes.values()), "the f32 statistic chain must survive"


def test_same_dtype_cast_stays_an_alias():
    """A ``to`` that does not change dtype is still a pure alias — no redundant copy node."""
    import torch
    from torch import nn

    from emmy.compiler.trace.torch import trace_module

    class Same(nn.Module):
        def forward(self, x):
            return (x * 2).to(torch.float16)

    g = trace_module(Same().eval(), (torch.randn(4, 16, dtype=torch.float16),))
    assert all(n.output.dtype.name == "f16" for n in g.nodes.values())


def test_sdpa_scale_kwarg_captured():
    """An explicit ``scale=`` on F.scaled_dot_product_attention (Gemma-nano passes 1.0)
    must land on ``SdpaOp.scale``; without it the op keeps ``None`` (torch's 1/sqrt(d)
    default). Dropping the kwarg silently re-scaled the logits by 1/sqrt(d) — the
    gemma-4-E2B layer-0 accuracy failure."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    from emmy.compiler.ir.frontend.ir import SdpaOp
    from emmy.compiler.trace.torch import trace_module

    class Scaled(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, scale=1.0)

    class Default(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v)

    qkv = tuple(torch.randn(1, 2, 8, 4) for _ in range(3))
    g = trace_module(Scaled().eval(), qkv)
    (sdpa,) = [n.op for n in g.nodes.values() if isinstance(n.op, SdpaOp)]
    assert sdpa.scale == 1.0
    g = trace_module(Default().eval(), qkv)
    (sdpa,) = [n.op for n in g.nodes.values() if isinstance(n.op, SdpaOp)]
    assert sdpa.scale is None


def test_sdpa_is_causal_read_by_position_not_by_bool_scan():
    """``is_causal`` must be read from its own slot. ``enable_gqa`` is the signature's other bool,
    so scanning for the first bool anywhere read ``enable_gqa=True`` as causal and masked a full
    GQA attention. Export positionalizes a non-default ``is_causal`` (slot 5) and leaves the
    default off the node entirely, which is what makes the two spellings distinguishable."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    from emmy.compiler.ir.frontend.ir import SdpaOp
    from emmy.compiler.trace.torch import trace_module

    class Gqa(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    class GqaCausal(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    qkv = (torch.randn(1, 4, 8, 4), torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4))
    for module, expected in ((Gqa(), False), (GqaCausal(), True)):
        g = trace_module(module.eval(), qkv)
        (sdpa,) = [n.op for n in g.nodes.values() if isinstance(n.op, SdpaOp)]
        assert sdpa.is_causal is expected, f"{type(module).__name__}: is_causal={sdpa.is_causal}"


def test_sdpa_forward_honors_scale():
    """``SdpaOp.forward`` (the numpy reference) applies ``scale`` when set and the
    1/sqrt(d) default when not — checked against torch's own SDPA."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from emmy.compiler.ir.frontend.ir import SdpaOp

    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 8, 4, dtype=torch.float64) for _ in range(3))
    for scale in (None, 1.0, 0.5):
        got = SdpaOp(scale=scale).forward(q.numpy(), k.numpy(), v.numpy())
        want = F.scaled_dot_product_attention(q, k, v, scale=scale).numpy()
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_trace_elementwise_maximum_not_reduce():
    """``torch.maximum`` (binary elementwise) maps to ElementwiseOp('maximum'), never to a
    ReduceOp — the reduce spelling of max is ``amax`` and stays a ReduceOp (see
    test_trace_max_reduction)."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ElementwiseOp, ReduceOp
    from emmy.compiler.trace.torch import trace_module

    class MinMax(nn.Module):
        def forward(self, x, y):
            return torch.maximum(x, y) + torch.minimum(x, y)

    x, y = torch.randn(4, 8), torch.randn(4, 8)
    g = trace_module(MinMax(), (x, y))
    assert not [n for n in g.nodes.values() if isinstance(n.op, ReduceOp)]
    fns = {n.op.name for n in g.nodes.values() if isinstance(n.op, ElementwiseOp)}
    assert {"maximum", "minimum"} <= fns
    maxi = next(n for n in g.nodes.values() if isinstance(n.op, ElementwiseOp) and n.op.name == "maximum")
    assert len(maxi.inputs) == 2, "binary maximum must keep both operands"


def test_trace_clamp_decomposes_to_min_max_chain():
    """``clamp(min, max)`` decomposes to maximum-then-minimum with the bound constants;
    one-sided ``clamp(max=)`` / ``clamp_min`` / ``clamp_max`` skip the absent side."""
    import torch
    import torch.nn as nn

    from emmy.compiler.ir.tensor.ir import ElementwiseOp
    from emmy.compiler.trace.torch import trace_module

    def _fns(module, n_in=1):
        g = trace_module(module, tuple(torch.randn(3, 4) for _ in range(n_in)))
        return g, [n.op.name for n in g.nodes.values() if isinstance(n.op, ElementwiseOp)]

    class Both(nn.Module):
        def forward(self, x):
            return x.clamp(-7.0, 7.0)

    class MaxOnly(nn.Module):
        def forward(self, x):
            return x.clamp(max=7.0)

    class MinOnly(nn.Module):
        def forward(self, x):
            return x.clamp_min(-1.5)

    g, fns = _fns(Both())
    assert fns == ["maximum", "minimum"]
    _, fns = _fns(MaxOnly())
    assert fns == ["minimum"]
    _, fns = _fns(MinOnly())
    assert fns == ["maximum"]


def test_trace_clamp_matches_torch_eager():
    """A traced clamped-SwiGLU chain matches torch through the numpy reference backend."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class ClampedSwiglu(nn.Module):
        def forward(self, gate, up):
            gate = gate.clamp(max=7.0)
            up = up.clamp(-7.0, 7.0)
            glu = gate * torch.sigmoid(gate * 1.702)
            return (up + 1) * glu

    torch.manual_seed(0)
    gate, up = torch.randn(4, 16) * 5, torch.randn(4, 16) * 5
    m = ClampedSwiglu()
    g = trace_module(m, (gate, up))
    backend = NumpyBackend()
    outs = backend.run(backend.compile(g), input_data={"gate": gate.numpy(), "up": up.numpy()})[0].outputs
    with torch.no_grad():
        want = m(gate, up).numpy()
    np.testing.assert_allclose(next(iter(outs.values())), want, rtol=1e-5, atol=1e-6)


def test_trace_factory_constructors_and_like_forms_match_eager():
    """``torch.ones``/``zeros``/``full`` export as input-less leaves; ``ones_like`` carries a template.

    Before, a zero-input factory produced no graph node at all, so its consumer lost an operand
    and failed later with an unrelated error (the ``triu``/``masked_fill`` chunk-mask idiom).
    """
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.trace.torch import trace_module

    class Factories(nn.Module):
        def forward(self, x):
            ones = torch.ones(x.shape[-1], x.shape[-1], dtype=x.dtype)
            full = torch.full((x.shape[-1],), 2.5, dtype=x.dtype)
            like = torch.ones_like(x) - torch.zeros_like(x)
            return x * ones.sum(dim=0) + full + like

    x = torch.randn(2, 3, 4)
    graph = trace_module(Factories(), (x,))
    backend = NumpyBackend()
    result, _ = backend.run(backend.compile(graph), input_data={graph.inputs[0]: x.numpy()})
    got = next(iter(result.outputs.values()))
    np.testing.assert_allclose(got, Factories()(x).numpy(), rtol=1e-5, atol=1e-5)


def test_trace_keeps_a_dynamic_dim_symbolic_at_an_example_of_one():
    """torch specializes a size-1 example dim to the constant 1; a dim marked dynamic stays symbolic, so one decode
    row traces the same kernel as four."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class Project(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 16))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.w)

    graph = trace_module(Project(), (torch.randn(1, 16),), dynamic_shapes={"x": {0: torch.export.Dim("rows", min=1, max=64)}})
    rows = [graph.buffer(name).shape[0] for name in graph.inputs]
    assert any(not dim.is_static and dim.expression.free_vars() == {"rows"} for dim in rows)


def test_trace_cat_on_its_default_axis():
    """``torch.cat(xs)`` traces without its axis, which defaults to 0; one-row pieces of rank 3 make a wrong axis
    visible, since their flat data differs from a cat on the last axis."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.trace.torch import trace_module

    class Rows(nn.Module):
        def forward(self, x, y):
            return torch.cat([x, y])

    x, y = torch.randn(1, 2, 4), torch.randn(1, 2, 4)
    backend = LoopBackend()
    result, _ = backend.run(backend.compile(trace_module(Rows(), (x, y))), input_data={"x": x.numpy(), "y": y.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), torch.cat([x, y]).numpy())


def test_trace_index_copy_is_a_scatter_written_in_place():
    """``x.index_copy(0, idx, v)`` is a ScatterOp; its kernel's output is stored over ``x`` and
    never copies it."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import ScatterOp
    from emmy.compiler.trace.torch import trace_module

    class Rows(nn.Module):
        def forward(self, x, idx, v):
            return x.index_copy(0, idx, v)

    x, idx, v = torch.randn(8, 4), torch.tensor([6, 1, 3]), torch.randn(3, 4)
    graph = trace_module(Rows(), (x, idx, v))
    (scatter,) = [node for node in graph.nodes.values() if isinstance(node.op, ScatterOp)]
    assert scatter.op.axis == 0 and scatter.inputs == ["x", "idx", "v"]

    backend = LoopBackend()
    compiled = backend.compile(graph)
    (kernel,) = [node for node in compiled.nodes.values() if node.op.__class__.__name__ == "LoopOp"]
    assert kernel.output.alias == "x" and "x" in kernel.inputs
    assert not any(load.input == "x" for load in kernel.op.loads), "the destination is never read"
    result, _ = backend.run(compiled, input_data={"x": x.numpy(), "idx": idx.numpy(), "v": v.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), x.index_copy(0, idx, v).numpy())


def test_trace_scatter_of_a_tensor_source_is_a_scatter_and_other_forms_are_refused():
    """``x.scatter(1, idx, src)`` is a ScatterOp along its ``dim``; a scalar source or a reduction is not that op,
    so the tracer refuses them rather than dropping the reduction."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import ScatterOp
    from emmy.compiler.trace.torch import trace_module

    class Slots(nn.Module):
        def forward(self, x, idx, src):
            return x.scatter(1, idx, src)

    x, idx, src = torch.zeros(2, 4), torch.tensor([[3, 0], [1, 2]]), torch.randn(2, 2)
    graph = trace_module(Slots(), (x, idx, src))
    (scatter,) = [node for node in graph.nodes.values() if isinstance(node.op, ScatterOp)]
    assert scatter.op.axis == 1
    backend = LoopBackend()
    result, _ = backend.run(backend.compile(graph), input_data={"x": x.numpy(), "idx": idx.numpy(), "src": src.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), x.scatter(1, idx, src).numpy())
    # Along a leading axis of a rank-3 destination, as native generation stores a chunk into its cache: every
    # cell keeps its trailing coordinates.
    x, src = torch.zeros(5, 2, 3), torch.randn(2, 2, 3)
    idx = torch.tensor([3, 1]).view(2, 1, 1).expand(2, 2, 3)

    class Rows(nn.Module):
        def forward(self, x, idx, src):
            return x.scatter(0, idx, src)

    result, _ = backend.run(
        backend.compile(trace_module(Rows(), (x, idx, src))), input_data={"x": x.numpy(), "idx": idx.numpy(), "src": src.numpy()}
    )
    np.testing.assert_array_equal(next(iter(result.outputs.values())), x.scatter(0, idx, src).numpy())

    class Filled(nn.Module):
        def forward(self, x, idx):
            return x.scatter(1, idx, 1.0)

    class Summed(nn.Module):
        def forward(self, x, idx, src):
            return x.scatter(1, idx, src, reduce="add")

    with pytest.raises(NotImplementedError, match="tensor source"):
        trace_module(Filled(), (x, idx))
    with pytest.raises(NotImplementedError, match="tensor source"):
        trace_module(Summed(), (x, idx, src))


def test_trace_index_fill_is_a_scatter_of_one_value():
    """``x.index_fill(dim, idx, value)``: a ScatterOp on ``dim`` whose values input is the scalar the rows take.
    torch 2.15 lowers ``x[idx] = scalar`` to this op."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.tensor.ir import ScatterOp
    from emmy.compiler.trace.torch import trace_module

    class Fill(nn.Module):
        def forward(self, x, idx):
            return x.index_fill(1, idx, 2.0)

    x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    idx = torch.tensor([2, 0])
    graph = trace_module(Fill(), (x, idx))
    scatters = [node for node in graph.nodes.values() if isinstance(node.op, ScatterOp)]
    assert len(scatters) == 1 and scatters[0].op.axis == 1
    assert len(scatters[0].inputs) == 3

    backend = LoopBackend()
    result, _ = backend.run(backend.compile(graph), input_data={"x": x.numpy(), "idx": idx.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Fill()(x, idx).numpy())


def test_trace_index_put_on_a_fresh_tensor_lifts_its_scalar_constant():
    """``m[idx] = 1.0`` on a tensor the forward built: the literal is a lifted tensor constant, which
    traces as a scalar ConstantOp, and the scatter is stored over the zeros it fills."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.base import ConstantOp, InputOp
    from emmy.compiler.trace.torch import trace_module

    class Marks(nn.Module):
        def forward(self, idx):
            marks = torch.zeros(16)
            marks[idx] = 1.0
            return marks

    idx = torch.tensor([3, 1, 5])
    graph = trace_module(Marks(), (idx,))
    assert graph.inputs == ["idx"]
    assert {node.op.value for node in graph.nodes.values() if isinstance(node.op, ConstantOp)} == {0.0, 1.0}
    assert not any(isinstance(node.op, InputOp) for nid, node in graph.nodes.items() if nid != "idx")

    backend = LoopBackend()
    compiled = backend.compile(graph)
    aliases = {node.output.alias for node in compiled.nodes.values() if node.output.alias is not None}
    assert len(aliases) == 1, "the scatter is stored over the zeros kernel's buffer"
    result, _ = backend.run(compiled, input_data={"idx": idx.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Marks()(idx).numpy())


def test_trace_a_scatter_whose_index_is_computed_fuses_the_computation_and_keeps_its_guard():
    """``x.index_copy(0, idx + 1, v)``: the index's producer fuses into the scatter kernel like any producer of
    what it stores, the store still reads the fused value in its index, and its guard — a row past the end
    stores nothing — survives the splice."""
    import numpy as np
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.loop.backend import LoopBackend
    from emmy.compiler.ir.loop import Cond, LoopOp, Write
    from emmy.compiler.trace.torch import trace_module

    class Shifted(nn.Module):
        def forward(self, x, idx, v):
            return x.index_copy(0, idx + 1, v)

    x, idx, v = torch.randn(8, 4), torch.tensor([5, 0, 2]), torch.randn(3, 4)
    graph = trace_module(Shifted(), (x, idx, v))
    backend = LoopBackend()
    compiled = backend.compile(graph)
    (kernel,) = [node for node in compiled.nodes.values() if isinstance(node.op, LoopOp)]
    guards = [stmt for stmt in kernel.op.body.iter() if isinstance(stmt, Cond) and any(isinstance(s, Write) for s in stmt.body)]
    # The shifted index is read by the guard and by the store, so the kernel keeps it as a subroutine: its load of
    # ``idx`` is the kernel's, read with the kernel written out.
    assert len(guards) == 1 and "idx" in {load.input for load in kernel.op.written_out().loads}, kernel.op.pretty_body()
    result, _ = backend.run(compiled, input_data={"x": x.numpy(), "idx": idx.numpy(), "v": v.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Shifted()(x, idx, v).numpy())


@requires_cuda
def test_a_symbolic_arange_is_a_loop_writing_each_index():
    """``arange(n)`` over a symbolic length cannot fold to a constant: it traces as a range of that length and lowers
    to a loop storing each element's index, so the program runs at whatever length the launch binds — its last index
    read where no buffer of the kernel carries the length."""
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.export import Dim

    from emmy import config
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.tensor.ir import RangeOp
    from emmy.compiler.trace.torch import trace_module

    class Ids(nn.Module):
        def forward(self, x):
            return x + torch.arange(x.shape[0]) + torch.arange(x.shape[0])[-1:]

    graph = trace_module(Ids(), (torch.zeros(5, dtype=torch.int64),), dynamic_shapes={"x": {0: Dim("n")}})
    (rng, *_) = [node.op for node in graph.nodes.values() if isinstance(node.op, RangeOp)]
    assert rng.length is not None and not rng.length.is_static
    x = np.arange(7, dtype=np.int64) * 10
    with config.strict_evidence_override(False):
        compiled = CudaBackend().compile(graph)
    result, _ = CudaBackend().run(compiled, input_data={"x": x})
    (got,) = result.outputs.values()
    np.testing.assert_array_equal(np.asarray(got).reshape(-1), x + np.arange(7) + 6)
