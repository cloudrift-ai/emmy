"""torch_ref: the Graph→torch evaluator used as the eager reference for
``emmy run --ir``. Validated against each op's numpy ``forward()`` on
CPU (no GPU needed)."""

import numpy as np
import pytest

from emmy.compiler.backend import torch_ref
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.expression import BinaryExpression, Literal, TernaryExpression, placeholder
from emmy.compiler.ir.frontend.ir import LinearOp, MatmulOp, RmsNormOp, SoftmaxOp
from emmy.compiler.ir.tensor.ir import ElementwiseOp, GatherOp, IndexMapOp, IndexSource, RangeOp, ReduceOp, ScanOp, ScatterOp

# torch is only needed to build reference tensors / call the evaluator; the
# emmy imports above are torch-free, so gate after them.
torch = pytest.importorskip("torch")


def _assert_matches_numpy(g: Graph, arrays: dict[str, np.ndarray]):
    """torch_ref output == numpy forward() output for graph ``g``."""
    be = NumpyBackend()
    npy = be.run(be.compile(g), input_data=arrays)[0].outputs[g.outputs[0]]

    tin = {k: torch.from_numpy(v.astype(np.float32)) for k, v in arrays.items()}
    fn, inputs = torch_ref.build_callable(g, tin)
    with torch.no_grad():
        tout = fn(*inputs).cpu().numpy()

    np.testing.assert_allclose(tout, npy, rtol=1e-4, atol=1e-4)


def _rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("start", [-4, -7, 2])
def test_slice_reference_resolves_negative_start_before_its_extent(start):
    from emmy.compiler.ir.frontend.ir import ReshapeOp, SliceOp

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (1, 3, 10)), node_id="x")
    graph.add_node(SliceOp((1, 3, 4), dim=2, start=start), ["x"], Tensor("tail", (1, 3, 4)), node_id="tail")
    graph.add_node(ReshapeOp((1, 3, 2, 2)), ["tail"], Tensor("out", (1, 3, 2, 2)), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    _assert_matches_numpy(graph, {"x": np.arange(30, dtype=np.float32).reshape(1, 3, 10)})


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("bias", [False, True])
def test_conv1d_reference_preserves_groups_and_spatial_parameters(groups, bias):
    from emmy.compiler.ir.frontend.ir import Conv1dOp

    graph = Graph()
    shapes = {"x": (2, 4, 17), "w": (8, 4 // groups, 3)}
    if bias:
        shapes["b"] = (8,)
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    op = Conv1dOp(stride=2, padding=2, dilation=2, groups=groups)
    graph.add_node(op, list(shapes), Tensor("out", (2, 8, 9)), node_id="out")
    graph.inputs, graph.outputs = list(shapes), ["out"]
    assert torch_ref.is_runnable(graph)
    rng = _rng()
    _assert_matches_numpy(graph, {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()})


@pytest.mark.parametrize("bias", [False, True])
def test_conv2d_reference_matches_numpy(bias):
    from emmy.compiler.ir.frontend.ir import Conv2dOp

    graph = Graph()
    shapes = {"x": (2, 3, 9, 8), "w": (5, 3, 3, 2)}
    if bias:
        shapes["b"] = (5,)
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    op = Conv2dOp(stride=(2, 1), padding=(1, 0), dilation=(1, 2))
    graph.add_node(op, list(shapes), Tensor("out", op.infer_output_shape([shapes["x"], shapes["w"]])), node_id="out")
    graph.inputs, graph.outputs = list(shapes), ["out"]
    assert torch_ref.is_runnable(graph)
    rng = _rng()
    _assert_matches_numpy(graph, {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()})


@pytest.mark.parametrize("bias", [False, True])
def test_conv_transpose1d_reference_matches_numpy(bias):
    from emmy.compiler.ir.frontend.ir import ConvTranspose1dOp

    graph = Graph()
    shapes = {"x": (2, 4, 9), "w": (4, 6, 6)}
    if bias:
        shapes["b"] = (6,)
    for name, shape in shapes.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    op = ConvTranspose1dOp(stride=3, padding=2, output_padding=1)
    graph.add_node(op, list(shapes), Tensor("out", op.infer_output_shape([shapes["x"], shapes["w"]])), node_id="out")
    graph.inputs, graph.outputs = list(shapes), ["out"]
    assert torch_ref.is_runnable(graph)
    rng = _rng()
    _assert_matches_numpy(graph, {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()})


def test_rms_norm():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, 4, 8)), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (8,)), node_id="w")
    g.add_node(RmsNormOp(), ["x", "w"], Tensor("o", (1, 4, 8)), node_id="o")
    g.inputs, g.outputs = ["x", "w"], ["o"]
    r = _rng()
    _assert_matches_numpy(g, {"x": r.standard_normal((1, 4, 8)), "w": r.standard_normal((8,))})


def test_linear_and_elementwise():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (16, 8)), node_id="w")
    g.add_node(LinearOp(), ["x", "w"], Tensor("h", (4, 16)), node_id="h")
    g.add_node(ElementwiseOp(op="silu"), ["h"], Tensor("o", (4, 16)), node_id="o")
    g.inputs, g.outputs = ["x", "w"], ["o"]
    r = _rng()
    _assert_matches_numpy(g, {"x": r.standard_normal((4, 8)), "w": r.standard_normal((16, 8))})


def test_round_to_nearest_f32_division_reference():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4,), "f32"), node_id="x")
    g.add_node(InputOp(), [], Tensor("scale", (4,), "f32"), node_id="scale")
    g.add_node(ElementwiseOp(op="divide_rn_f32"), ["x", "scale"], Tensor("out", (4,), "f32"), node_id="out")
    g.inputs, g.outputs = ["x", "scale"], ["out"]
    _assert_matches_numpy(g, {"x": np.array([0.75, -1.25, 3, -4], dtype=np.float32), "scale": np.array([1, 2, 3, 4], dtype=np.float32)})


def test_multi_output_preserves_declared_order_and_single_output_tensor_contract():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 3)), node_id="x")
    g.add_node(ElementwiseOp(op="multiply"), ["x", "x"], Tensor("intermediate", (2, 3)), node_id="intermediate")
    g.add_node(ElementwiseOp(op="silu"), ["intermediate"], Tensor("hidden", (2, 3)), node_id="hidden")
    g.add_node(ElementwiseOp(op="add"), ["hidden", "x"], Tensor("final", (2, 3)), node_id="final")
    g.inputs = ["x"]
    # A working golden may expose a live intermediate after the semantic final
    # output so exact target replay can validate both buffers.
    g.outputs = ["final", "intermediate"]
    x = np.arange(6, dtype=np.float32).reshape(2, 3) - 2
    expected = NumpyBackend().run(g, input_data={"x": x})[0].outputs
    fn, inputs = torch_ref.build_callable(g, {"x": torch.from_numpy(x)})

    actual = fn(*inputs)

    assert isinstance(actual, tuple)
    assert len(actual) == 2
    for value, output_name in zip(actual, g.outputs, strict=True):
        np.testing.assert_allclose(value.numpy(), expected[output_name], rtol=1e-4, atol=1e-4)

    g.outputs = ["final"]
    single_fn, single_inputs = torch_ref.build_callable(g, {"x": torch.from_numpy(x)})
    single = single_fn(*single_inputs)

    assert torch.is_tensor(single)
    np.testing.assert_allclose(single.numpy(), expected["final"], rtol=1e-4, atol=1e-4)


def test_the_module_torch_compile_traces_holds_no_generator_expression():
    """torch.compile traces the twin this module builds, and Dynamo on torch 2.14 (the last wheel with sm_70 kernels)
    refused a generator expression in a CUDA twin, so a V100 record had no torch.compile time."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(torch_ref))
    lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.GeneratorExp)]
    assert not lines, f"generator expressions at torch_ref.py lines {lines}"


@pytest.mark.parametrize("steps", [4, 32])
def test_a_result_is_dropped_after_its_last_use(steps):
    """A chain holds the result it reads and the one it computes, however long it is. A result an output names, or one a
    later step still reads, stays."""
    import weakref

    from torch.overrides import TorchFunctionMode

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (3,)), node_id="x")
    for i in range(steps):
        g.add_node(ElementwiseOp(op="add"), [f"s{i - 1}" if i else "x", "x"], Tensor(f"s{i}", (3,)), node_id=f"s{i}")
    g.add_node(ElementwiseOp(op="multiply"), [f"s{steps - 1}", "s0"], Tensor("end", (3,)), node_id="end")
    g.inputs, g.outputs = ["x"], ["s1", "end"]
    results, held = [], []

    class Count(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if torch.is_tensor(out) and not any([r() is out for r in results]):
                results.append(weakref.ref(out))
            held.append(sum([r() is not None for r in results]))
            return out

    fn, inputs = torch_ref.build_callable(g, {"x": torch.ones(3)})
    with Count():
        kept, end = fn(*inputs)

    assert kept.tolist() == [3.0] * 3 and end.tolist() == [2.0 * (steps + 1)] * 3
    assert max(held) <= 4, "s0 and s1, which are read later, beside the step's own operand and result"


@pytest.mark.parametrize(("dtype_name", "torch_dtype"), [("f16", torch.float16), ("f32", torch.float32)])
def test_zero_width_pad_is_runnable_identity(dtype_name, torch_dtype):
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 3), dtype_name), node_id="x")
    g.add_node(ElementwiseOp(op="pad"), ["x"], Tensor("out", (2, 3), dtype_name), node_id="out")
    g.inputs, g.outputs = ["x"], ["out"]
    expected = torch.arange(6, dtype=torch_dtype).reshape(2, 3)

    assert torch_ref.is_runnable(g)
    fn, inputs = torch_ref.build_callable(g, {"x": expected})
    actual = fn(*inputs)

    assert actual.dtype == torch_dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_source_free_range_is_runnable_on_cpu():
    g = Graph()
    g.add_node(RangeOp(stop=4, dtype="i32"), [], Tensor("axis", (4,), "i32"), node_id="axis")
    g.inputs, g.outputs = [], ["axis"]

    assert torch_ref.is_runnable(g)
    fn, inputs = torch_ref.build_callable(g, {})

    assert inputs == []
    torch.testing.assert_close(fn(), torch.arange(4, dtype=torch.int32), rtol=0, atol=0)


def test_a_symbolic_range_takes_its_length_from_the_inputs():
    """The positions of a cache's keys count to a program size, which the shape of a supplied tensor gives. A causal
    mask compares them with one position."""
    from emmy.compiler.dim import Dim

    g = Graph()
    g.add_node(InputOp(), [], Tensor("keys", ("cache", 2)), node_id="keys")
    g.add_node(ConstantOp(name="position", value=2), [], Tensor("position", (1,), "i64"), node_id="position")
    g.add_node(RangeOp(length=Dim("cache")), [], Tensor("at", ("cache",), "i64"), node_id="at")
    g.add_node(ElementwiseOp(op="less_equal"), ["at", "position"], Tensor("seen", ("cache",), "bool"), node_id="seen")
    g.inputs, g.outputs = ["keys"], ["seen"]

    fn, inputs = torch_ref.build_callable(g, {"keys": torch.zeros(5, 2)})

    assert fn(*inputs).tolist() == [True, True, True, False, False]


def test_scan_sum_is_runnable_and_matches_torch():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (2, 4)), node_id="x")
    g.add_node(ScanOp(op="sum", axis=-1), ["x"], Tensor("out", (2, 4)), node_id="out")
    g.inputs, g.outputs = ["x"], ["out"]
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    assert torch_ref.is_runnable(g)
    fn, inputs = torch_ref.build_callable(g, {"x": x})
    actual = fn(*inputs)

    torch.testing.assert_close(actual, torch.cumsum(x, dim=-1), rtol=0, atol=0)


def test_where_preserves_bool_condition_dtype_and_broadcasts():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("condition", (2, 1), "bool"), node_id="condition")
    g.add_node(InputOp(), [], Tensor("left", (2, 3)), node_id="left")
    g.add_node(InputOp(), [], Tensor("right", (1, 3)), node_id="right")
    g.add_node(ElementwiseOp(op="where"), ["condition", "left", "right"], Tensor("out", (2, 3)), node_id="out")
    g.inputs, g.outputs = ["condition", "left", "right"], ["out"]
    arrays = {
        "condition": np.array([[True], [False]]),
        "left": np.arange(6, dtype=np.float32).reshape(2, 3),
        "right": np.array([[10, 20, 30]], dtype=np.float32),
    }
    expected = NumpyBackend().run(g, input_data=arrays)[0].outputs["out"]
    tensors = {name: torch.from_numpy(array) for name, array in arrays.items()}
    fn, inputs = torch_ref.build_callable(g, tensors)

    actual = fn(*inputs)

    assert torch_ref.is_runnable(g)
    assert actual.dtype == torch.float32
    assert actual.shape == (2, 3)
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize("dtype_name", ["f32", "i64"])
@pytest.mark.parametrize("op", ["equal", "not_equal", "greater", "greater_equal", "less", "less_equal"])
def test_comparisons_match_numpy_and_give_truth_values(op, dtype_name):
    """A program that masks its keys by a position compares two integers; a comparison with a NaN is false, except
    ``not_equal``. The operands broadcast."""
    left, right = np.array([[-1, 0, 2, 7]]), np.array([[0], [2]])
    dtype = np.dtype({"f32": np.float32, "i64": np.int64}[dtype_name])
    arrays = {"left": left.astype(dtype), "right": right.astype(dtype)}
    if dtype_name == "f32":
        arrays["left"][0, 3] = np.nan
    g = Graph()
    g.add_node(InputOp(), [], Tensor("left", (1, 4), dtype_name), node_id="left")
    g.add_node(InputOp(), [], Tensor("right", (2, 1), dtype_name), node_id="right")
    g.add_node(ElementwiseOp(op=op), ["left", "right"], Tensor("out", (2, 4), "bool"), node_id="out")
    g.inputs, g.outputs = ["left", "right"], ["out"]
    assert torch_ref.is_runnable(g)
    fn, inputs = torch_ref.build_callable(g, {name: torch.from_numpy(array) for name, array in arrays.items()})

    actual = fn(*inputs)

    assert actual.dtype == torch.bool
    np.testing.assert_array_equal(actual.numpy(), NumpyBackend().run(g, input_data=arrays)[0].outputs["out"])
    np.testing.assert_array_equal(actual.numpy(), getattr(np, op)(arrays["left"], arrays["right"]))


@pytest.mark.parametrize(("dtype_name", "value", "expected_dtype"), [("bool", 1.0, torch.bool), ("i64", 7.0, torch.int64)])
def test_indexmap_scalar_preserves_declared_dtype(dtype_name, value, expected_dtype):
    g = Graph()
    g.add_node(ConstantOp(name="scalar", value=value), [], Tensor("scalar", (1,), dtype_name), node_id="scalar")
    g.add_node(
        IndexMapOp(out_shape=(2, 2), sources=(IndexSource(input_idx=0, coord_map=(Literal(0, "int"),)),)),
        ["scalar"],
        Tensor("out", (2, 2), dtype_name),
        node_id="out",
    )
    g.outputs = ["out"]

    fn, inputs = torch_ref.build_callable(g, {})
    actual = fn(*inputs)

    assert torch_ref.is_runnable(g)
    assert actual.dtype == expected_dtype
    assert actual.tolist() == [[int(value), int(value)], [int(value), int(value)]]


def test_where_accepts_bool_scalar_broadcast_through_triangular_indexmap():
    g = Graph()
    g.add_node(ConstantOp(name="one", value=1.0), [], Tensor("one", (1,), "bool"), node_id="one")
    g.add_node(ConstantOp(name="zero", value=0.0), [], Tensor("zero", (1,), "bool"), node_id="zero")
    g.add_node(
        IndexMapOp(
            out_shape=(2, 2),
            sources=(
                IndexSource(
                    input_idx=0,
                    coord_map=(Literal(0, "int"),),
                    select=BinaryExpression(">=", placeholder(1), placeholder(0)),
                ),
                IndexSource(input_idx=1, coord_map=(Literal(0, "int"),)),
            ),
        ),
        ["one", "zero"],
        Tensor("condition", (2, 2), "bool"),
        node_id="condition",
    )
    g.add_node(InputOp(), [], Tensor("left", (2, 2)), node_id="left")
    g.add_node(InputOp(), [], Tensor("right", (2, 2)), node_id="right")
    g.add_node(ElementwiseOp(op="where"), ["condition", "left", "right"], Tensor("out", (2, 2)), node_id="out")
    g.inputs, g.outputs = ["left", "right"], ["out"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    left = torch.full((2, 2), 1.0, device=device)
    right = torch.full((2, 2), -1.0, device=device)

    fn, inputs = torch_ref.build_callable(g, {"left": left, "right": right})
    actual = fn(*inputs)

    assert torch_ref.is_runnable(g)
    torch.testing.assert_close(actual, torch.tensor([[1.0, 1.0], [-1.0, 1.0]], device=device), rtol=0, atol=0)


def test_declared_dtype_cast_is_enforced():
    """The trace folds HF's explicit casts (e.g. the fp32 RMSNorm body casting
    back to fp16) into each node's declared output dtype; ``build_callable``
    must cast accordingly — torch promotion alone would carry the f16×f32 mix
    forward at fp32 and ``F.linear`` would reject the f32×f16 operands."""
    from emmy.compiler.dtype import F16, F32

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8), F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("s", (4, 8), F32), node_id="s")
    g.add_node(ElementwiseOp(op="multiply"), ["x", "s"], Tensor("m", (4, 8), F16), node_id="m")  # declared f16 = the cast
    g.add_node(InputOp(), [], Tensor("w", (16, 8), F16), node_id="w")
    g.add_node(LinearOp(), ["m", "w"], Tensor("o", (4, 16), F16), node_id="o")
    g.inputs, g.outputs = ["x", "s", "w"], ["o"]

    tin = {
        "x": torch.randn(4, 8, dtype=torch.float16),
        "s": torch.randn(4, 8),
        "w": torch.randn(16, 8, dtype=torch.float16),
    }
    fn, inputs = torch_ref.build_callable(g, tin)
    with torch.no_grad():
        out = fn(*inputs)
    assert out.dtype == torch.float16


def _dynamic_w8a8_graph() -> Graph:
    """A post-spelling dynamic-activation FP8 projection target."""
    from emmy.compiler.dtype import F8E4M3, F16, F32

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8), F16), node_id="x")
    g.add_node(InputOp(), [], Tensor("x_scale", (4, 1), F32), node_id="x_scale")
    g.add_node(ElementwiseOp(op="divide"), ["x", "x_scale"], Tensor("x_normalized", (4, 8), F32), node_id="x_normalized")
    g.add_node(ElementwiseOp(op="to_f8e4m3"), ["x_normalized"], Tensor("x_bits", (4, 8), F8E4M3), node_id="x_bits")
    g.add_node(ElementwiseOp(op="from_f8e4m3"), ["x_bits"], Tensor("x_decoded", (4, 8), F16), node_id="x_decoded")
    g.add_node(ElementwiseOp(op="multiply"), ["x_decoded", "x_scale"], Tensor("x_quantized", (4, 8), F16), node_id="x_quantized")
    g.add_node(InputOp(), [], Tensor("w_bits", (6, 8), F8E4M3), node_id="w_bits")
    g.add_node(InputOp(), [], Tensor("w_scale", (6, 1), F32), node_id="w_scale")
    g.add_node(ElementwiseOp(op="from_f8e4m3"), ["w_bits"], Tensor("w_decoded", (6, 8), F16), node_id="w_decoded")
    g.add_node(ElementwiseOp(op="multiply"), ["w_decoded", "w_scale"], Tensor("w_quantized", (6, 8), F16), node_id="w_quantized")
    g.add_node(LinearOp(), ["x_quantized", "w_quantized"], Tensor("o", (4, 6), F16), node_id="o")
    g.inputs, g.outputs = ["x", "x_scale", "w_bits", "w_scale"], ["o"]
    return g


def _dynamic_w8a8_inputs():
    from emmy.compiler.dtype import encode_f8

    x = torch.linspace(-2.0, 2.0, 32, dtype=torch.float16).reshape(4, 8)
    x_scale = x.abs().amax(dim=-1, keepdim=True).float() / 448.0
    weight = np.linspace(-3.0, 3.0, 48, dtype=np.float32).reshape(6, 8)
    w_scale = np.max(np.abs(weight), axis=-1, keepdims=True).astype(np.float32) / 448.0
    w_bits = encode_f8(weight / w_scale, "f8e4m3")
    return {"x": x, "x_scale": x_scale, "w_bits": torch.from_numpy(w_bits), "w_scale": torch.from_numpy(w_scale)}


def test_dynamic_w8a8_eager_preserves_fp8_bit_semantics():
    g = _dynamic_w8a8_graph()
    tensors = _dynamic_w8a8_inputs()
    fn, inputs = torch_ref.build_callable(g, tensors)

    out = fn(*inputs)
    x_bits = (tensors["x"] / tensors["x_scale"]).to(torch.float8_e4m3fn).view(torch.uint8)
    x_quantized = (x_bits.view(torch.float8_e4m3fn).to(torch.float16) * tensors["x_scale"]).to(torch.float16)
    w_quantized = (tensors["w_bits"].view(torch.float8_e4m3fn).to(torch.float16) * tensors["w_scale"]).to(torch.float16)
    expected = torch.nn.functional.linear(x_quantized, w_quantized)

    assert torch_ref.is_runnable(g)
    assert tensors["w_bits"].dtype == torch.uint8
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_dynamic_w8a8_torch_compile_is_fullgraph():
    g = _dynamic_w8a8_graph()
    fn, inputs = torch_ref.build_callable(g, _dynamic_w8a8_inputs())
    eager = fn(*inputs)

    compiled = torch.compile(fn, fullgraph=True)
    actual = compiled(*inputs)

    torch.testing.assert_close(actual, eager, rtol=1e-3, atol=1e-3)


def test_a_copy_typed_at_an_fp8_format_encodes_its_value():
    """A trace spells ``x.to(torch.float8_e4m3fn)`` as a copy whose output is typed FP8, as native serving's key-value
    cache store is: the row it writes holds the FP8 codes of the values. A cast to the uint8 carrier would truncate
    each number to an integer, and a negative one to a code that decodes to NaN."""
    from emmy.compiler.dtype import F8E4M3, F32

    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, 4), F32), node_id="x")
    g.add_node(InputOp(), [], Tensor("cache", (3, 4), F8E4M3), node_id="cache")
    g.add_node(InputOp(), [], Tensor("row", (1,), "i64"), node_id="row")
    copy = IndexMapOp(out_shape=(1, 4), sources=(IndexSource(input_idx=0, coord_map=(placeholder(0), placeholder(1))),))
    g.add_node(copy, ["x"], Tensor("bits", (1, 4), F8E4M3), node_id="bits")
    g.add_node(ScatterOp(axis=0), ["cache", "row", "bits"], Tensor("cache_next", (3, 4), F8E4M3), node_id="cache_next")
    g.inputs, g.outputs = ["x", "cache", "row"], ["cache_next"]

    x = torch.tensor([[-1.5, 0.375, 2.0, -448.0]])
    cache = torch.full((3, 4), 1.0).to(torch.float8_e4m3fn).view(torch.uint8)
    fn, inputs = torch_ref.build_callable(g, {"x": x, "cache": cache, "row": torch.tensor([1])})
    out = fn(*inputs)

    assert out.dtype == torch.uint8
    torch.testing.assert_close(out.view(torch.float8_e4m3fn).float(), torch.tensor([[1.0] * 4, x[0].tolist(), [1.0] * 4]), rtol=0, atol=0)
    exact, _ = torch_ref.build_callable(g, {"x": x, "cache": cache, "row": torch.tensor([1])}, compute_dtype=torch.float64)
    torch.testing.assert_close(exact(*inputs), out, rtol=0, atol=0)


def test_a_copy_of_fp8_cells_typed_at_a_wider_float_decodes_them():
    """A trace spells ``keys.to(torch.float32)`` of an FP8 cache as a copy whose output is typed f32: it reads the values
    the codes stand for. A copy that stays FP8 moves the codes."""
    from emmy.compiler.dtype import F8E4M3, F32, decode_f8

    g = Graph()
    g.add_node(InputOp(), [], Tensor("keys", (16, 16), F8E4M3), node_id="keys")
    turn = IndexMapOp(out_shape=(16, 16), sources=(IndexSource(input_idx=0, coord_map=(placeholder(1), placeholder(0))),))
    g.add_node(turn, ["keys"], Tensor("values", (16, 16), F32), node_id="values")
    g.add_node(turn, ["keys"], Tensor("codes", (16, 16), F8E4M3), node_id="codes")
    g.inputs, g.outputs = ["keys"], ["values", "codes"]
    bits = np.arange(256, dtype=np.uint8).reshape(16, 16)

    fn, inputs = torch_ref.build_callable(g, {"keys": torch.from_numpy(bits)})
    values, codes = fn(*inputs)

    np.testing.assert_array_equal(values.numpy(), decode_f8(bits, "f8e4m3").T)
    np.testing.assert_array_equal(codes.numpy(), bits.T)


def test_matmul_softmax():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (4, 8)), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (8, 4)), node_id="b")
    g.add_node(MatmulOp(), ["a", "b"], Tensor("s", (4, 4)), node_id="s")
    g.add_node(SoftmaxOp(axis=-1), ["s"], Tensor("o", (4, 4)), node_id="o")
    g.inputs, g.outputs = ["a", "b"], ["o"]
    r = _rng()
    _assert_matches_numpy(g, {"a": r.standard_normal((4, 8)), "b": r.standard_normal((8, 4))})


def test_reduce_sum_keepdim():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(ReduceOp(op="sum", axis=-1), ["x"], Tensor("o", (4, 1)), node_id="o")
    g.inputs, g.outputs = ["x"], ["o"]
    _assert_matches_numpy(g, {"x": _rng().standard_normal((4, 8))})


def _imap_graph(in_shapes, out_shape, sources) -> Graph:
    g = Graph()
    names = [f"in{i}" for i in range(len(in_shapes))]
    for n, shp in zip(names, in_shapes, strict=True):
        g.add_node(InputOp(), [], Tensor(n, shp), node_id=n)
    g.add_node(IndexMapOp(out_shape=out_shape, sources=sources), names, Tensor("o", out_shape), node_id="o")
    g.inputs, g.outputs = names, ["o"]
    return g


def test_indexmap_transpose():
    # output (4,3)[a0,a1] = in0[a1,a0]
    g = _imap_graph([(3, 4)], (4, 3), (IndexSource(input_idx=0, coord_map=(placeholder(1), placeholder(0))),))
    _assert_matches_numpy(g, {"in0": _rng().standard_normal((3, 4))})


def test_indexmap_broadcast():
    # (8,) → (4,8): every row reads in0[a1]
    g = _imap_graph([(8,)], (4, 8), (IndexSource(input_idx=0, coord_map=(placeholder(1),)),))
    _assert_matches_numpy(g, {"in0": _rng().standard_normal((8,))})


@pytest.mark.parametrize("layout", ["transpose", "broadcast", "diagonal", "first_row", "clipped"])
def test_indexmap_views_preserve_noncontiguous_storage(layout):
    x = torch.arange(100, dtype=torch.float32).reshape(10, 10)[1:5, 2:10:2]
    row, column = placeholder(0), placeholder(1)
    specs = {
        "transpose": ((4, 4), (column, row), x.T),
        "broadcast": ((3, 4, 4), (placeholder(1), placeholder(2)), x.expand(3, 4, 4)),
        "diagonal": ((4,), (row, row), x.diagonal()),
        "first_row": ((4,), (Literal(0, "int"), row), x[0]),
        "clipped": ((6, 4), (row, column), torch.cat((x, x[-1:].expand(2, 4)))),
    }
    shape, coords, expected = specs[layout]
    graph = _imap_graph([x.shape], shape, (IndexSource(input_idx=0, coord_map=coords),))
    fn, inputs = torch_ref.build_callable(graph, {"in0": x})

    torch.testing.assert_close(fn(*inputs), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_indexmap_broadcast_then_rotary_slice_compiles():
    graph = _imap_graph([(8, 128)], (1, 8, 1, 128), (IndexSource(input_idx=0, coord_map=(placeholder(1), placeholder(3))),))
    x = torch.randn(8, 128, device="cuda")
    fn, inputs = torch_ref.build_callable(graph, {"in0": x})

    def rotated(value):
        mapped = fn(value)
        return torch.cat((-mapped[..., 64:], mapped[..., :64]), dim=-1)

    actual = torch.compile(rotated, fullgraph=True)(*inputs)
    torch.testing.assert_close(actual, rotated(*inputs), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("rows", [36, 37, 64])
def test_indexmap_broadcast_of_a_sliced_intermediate_compiles(rows):
    """The GDN chunk spelling: a computed tensor, sliced along its last axis, unsqueezed and broadcast. Built from view
    ops, the map reads the same values under torch.compile as in eager, whatever layout Inductor gives the slice."""
    from emmy.compiler.ir.frontend.ir import SliceOp, UnsqueezeOp

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (1, 48, 1, 64)), node_id="x")
    graph.add_node(ElementwiseOp(op="exp"), ["x"], Tensor("e", (1, 48, 1, 64)), node_id="e")
    graph.add_node(SliceOp((1, 48, 1, rows), dim=3, start=0), ["e"], Tensor("s", (1, 48, 1, rows)), node_id="s")
    graph.add_node(UnsqueezeOp(dim=4), ["s"], Tensor("u", (1, 48, 1, rows, 1)), node_id="u")
    coords = (placeholder(0), placeholder(1), placeholder(2), placeholder(3), Literal(0, "int"))
    wide = IndexMapOp(out_shape=(1, 48, 1, rows, rows), sources=(IndexSource(input_idx=0, coord_map=coords),))
    graph.add_node(wide, ["u"], Tensor("o", (1, 48, 1, rows, rows)), node_id="o")
    graph.inputs, graph.outputs = ["x"], ["o"]
    x = torch.randn(1, 48, 1, 64, device="cuda")
    fn, inputs = torch_ref.build_callable(graph, {"x": x})

    expected = torch.exp(x)[..., :rows, None].expand(1, 48, 1, rows, rows)
    torch.testing.assert_close(torch.compile(fn, fullgraph=True)(*inputs), expected, rtol=1e-6, atol=1e-6)


def test_indexmap_repeat_holds_no_coordinate_the_size_of_its_result():
    """A cache's key heads repeated for its query heads, 8 to 32: the source axis is a quotient of the output's, no view.
    Each coordinate takes eight bytes a cell, so held over the whole result they took 22 GiB at 131,072 cached tokens."""
    from torch.utils._python_dispatch import TorchDispatchMode

    heads, quarter = placeholder(0), BinaryExpression("/", placeholder(0), Literal(4, "int"))
    graph = _imap_graph([(8, 64, 16)], (32, 64, 16), (IndexSource(input_idx=0, coord_map=(quarter, placeholder(1), placeholder(2))),))
    keys = torch.randn(8, 64, 16)
    fn, inputs = torch_ref.build_callable(graph, {"in0": keys})
    made = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            made.append(out)
            return out

    with Watch():
        repeated = fn(*inputs)
    torch.testing.assert_close(repeated, keys.repeat_interleave(4, dim=0), rtol=0, atol=0)
    assert max(tensor.numel() for tensor in made if tensor.dtype in (torch.int64, torch.bool)) <= 64

    # Two sources by a predicate over one axis, and a constant for the rest: each cell takes the first that holds.
    first = IndexSource(input_idx=0, coord_map=(quarter, placeholder(1), placeholder(2)), select=heads.lt(Literal(8, "int")))
    rest = IndexSource(input_idx=0, coord_map=(Literal(7, "int"), placeholder(1), placeholder(2)))
    fn, inputs = torch_ref.build_callable(_imap_graph([(8, 64, 16)], (32, 64, 16), (first, rest)), {"in0": keys})
    expected = torch.cat((keys[:2].repeat_interleave(4, dim=0), keys[7:].expand(24, 64, 16)))
    torch.testing.assert_close(fn(*inputs), expected, rtol=0, atol=0)


def test_indexmap_cat_with_select():
    # output (4,4): a1<2 → in0[a0,a1]; a1>=2 → in1[a0,a1-2]
    s0 = IndexSource(input_idx=0, coord_map=(placeholder(0), placeholder(1)), select=placeholder(1).lt(Literal(2, "int")))
    s1 = IndexSource(
        input_idx=1,
        coord_map=(placeholder(0), placeholder(1) - Literal(2, "int")),
        select=BinaryExpression(">=", placeholder(1), Literal(2, "int")),
    )
    g = _imap_graph([(4, 2), (4, 2)], (4, 4), (s0, s1))
    _assert_matches_numpy(g, {"in0": _rng().standard_normal((4, 2)), "in1": _rng().standard_normal((4, 2))})


def test_indexmap_recurrence_patch_uses_tensor_ternary_coordinates():
    # Insert a two-cell recurrence update into columns 1:3 of a larger carried state.
    column = placeholder(1)
    bounds = BinaryExpression("&&", BinaryExpression(">=", column, Literal(1, "int")), column.lt(Literal(3, "int")))
    in_patch = BinaryExpression("&&", Literal(True, "bool"), bounds)
    patch_column = TernaryExpression(in_patch, column - Literal(1, "int"), Literal(0, "int"))
    sources = (
        IndexSource(input_idx=0, coord_map=(placeholder(0), patch_column), select=in_patch),
        IndexSource(input_idx=1, coord_map=(placeholder(0), column)),
    )
    g = _imap_graph([(2, 2), (2, 4)], (2, 4), sources)
    patch = np.array([[10, 11], [20, 21]], dtype=np.float32)
    carried = np.arange(8, dtype=np.float32).reshape(2, 4)

    _assert_matches_numpy(g, {"in0": patch, "in1": carried})


@pytest.mark.parametrize(("condition", "expected"), [(1, 7), (0, 9)])
def test_index_expression_ternary_preserves_scalar_condition(condition, expected):
    expression = TernaryExpression(Literal(condition, "int"), Literal(7, "int"), Literal(9, "int"))

    assert torch_ref._idx_expression(expression, {}) == expected


def test_symbolic_shapes_resolve_from_input_tensors():
    """A symbolic-``Dim`` graph (dynamic-trace reproducer shape) evaluates with
    concrete tensors: ``build_callable`` binds ``seq_len`` from the supplied
    tensor's shape, and shape-resolving ops (``ReshapeOp`` target) eval through
    that env instead of raising on ``as_static``."""
    from emmy.compiler.dim import Dim
    from emmy.compiler.ir.frontend.ir import ReshapeOp

    s = Dim("seq_len")
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (Dim(1), s, Dim(8))), node_id="x")
    g.add_node(ElementwiseOp(op="exp"), ["x"], Tensor("e", (Dim(1), s, Dim(8))), node_id="e")
    g.add_node(ReshapeOp(shape=(1, -1)), ["e"], Tensor("o", (Dim(1), s * Dim(8))), node_id="o")
    g.inputs, g.outputs = ["x"], ["o"]

    x = torch.randn(1, 6, 8)
    fn, inputs = torch_ref.build_callable(g, {"x": x})
    with torch.no_grad():
        out = fn(*inputs)
    assert out.shape == (1, 48)
    np.testing.assert_allclose(out.numpy(), torch.exp(x).reshape(1, 48).numpy(), rtol=1e-5, atol=1e-6)


def test_is_runnable_accepts_indexmap():
    g = _imap_graph([(8,)], (4, 8), (IndexSource(input_idx=0, coord_map=(placeholder(1),)),))
    assert torch_ref.is_runnable(g)


@pytest.mark.parametrize(
    "data_shape,index_shape,axis",
    [((4, 8), (4, 3), 1), ((256, 2), (2, 3, 4), 0), ((2, 8, 3), (2, 4), 1), ((2, 8), (), -1)],
)
def test_gather_matches_numpy(data_shape, index_shape, axis):
    g = Graph()
    data = np.arange(np.prod(data_shape), dtype=np.float32).reshape(data_shape)
    indices = np.random.default_rng(1).integers(-data_shape[axis], data_shape[axis], size=index_shape)
    expected = GatherOp(axis=axis).forward(data, indices)
    g.add_node(InputOp(), [], Tensor("x", data_shape), node_id="x")
    g.add_node(InputOp(), [], Tensor("idx", index_shape, "i64"), node_id="idx")
    g.add_node(GatherOp(axis=axis), ["x", "idx"], Tensor("o", expected.shape), node_id="o")
    g.inputs, g.outputs = ["x", "idx"], ["o"]
    assert torch_ref.is_runnable(g)
    fn, inputs = torch_ref.build_callable(g, {"x": torch.from_numpy(data), "idx": torch.from_numpy(indices)})
    torch.testing.assert_close(fn(*inputs), torch.from_numpy(expected), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dest_shape,indices,values_shape,axis",
    [
        ((4, 6), [[0, 5, -1], [6, 2, 3], [1, 6, 0], [-6, 4, 2]], (4, 3), 1),  # same rank; 6 is the extent: no write
        ((5, 3, 2), [4, -5, 5, 2], (4, 3, 2), 0),  # rows; 5 skips its row
        ((2, 5, 3), [3, 5, -1], (2, 3, 1), 1),  # rows along an inner axis, values broadcast over the last
        ((3, 4), 1, (4,), 0),  # one row named by a scalar index
    ],
)
def test_scatter_matches_numpy(dest_shape, indices, values_shape, axis):
    """``ScatterOp``'s twin writes a copy of the destination exactly as the op's ``forward``: negative indices count
    from the end and an index equal to the axis extent writes nothing."""
    rng = np.random.default_rng(2)
    dest = rng.standard_normal(dest_shape).astype(np.float32)
    indices = np.asarray(indices, dtype=np.int64)
    values = rng.standard_normal(values_shape).astype(np.float32)
    expected = ScatterOp(axis=axis).forward(dest, indices, values)
    g = Graph()
    g.add_node(InputOp(), [], Tensor("dest", dest_shape), node_id="dest")
    g.add_node(InputOp(), [], Tensor("idx", indices.shape, "i64"), node_id="idx")
    g.add_node(InputOp(), [], Tensor("vals", values_shape), node_id="vals")
    g.add_node(ScatterOp(axis=axis), ["dest", "idx", "vals"], Tensor("o", dest_shape), node_id="o")
    g.inputs, g.outputs = ["dest", "idx", "vals"], ["o"]
    assert torch_ref.is_runnable(g)
    tensors = {"dest": torch.from_numpy(dest), "idx": torch.from_numpy(indices), "vals": torch.from_numpy(values)}
    fn, inputs = torch_ref.build_callable(g, tensors)
    torch.testing.assert_close(fn(*inputs), torch.from_numpy(expected), rtol=0, atol=0)
    torch.testing.assert_close(tensors["dest"], torch.from_numpy(dest), rtol=0, atol=0)  # the destination is not written


def test_fp4_rounding_boundaries_and_all_codes():
    from emmy.compiler.dtype import F4_VALUES, encode_f4

    midpoints = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    positive = np.concatenate((np.nextafter(midpoints, -np.inf), midpoints, np.nextafter(midpoints, np.inf)))
    values = np.concatenate((positive, -positive, np.array([0.0, -0.0, np.inf, -np.inf], dtype=np.float32)))
    encode = torch_ref._elementwise_callable("to_f4e2m1")
    decode = torch_ref._elementwise_callable("from_f4e2m1")
    np.testing.assert_array_equal(encode([torch.from_numpy(values)]).numpy(), encode_f4(values))
    codes = torch.arange(16, dtype=torch.uint8)
    decoded = decode([codes])
    torch.testing.assert_close(decoded, torch.tensor(F4_VALUES), rtol=0, atol=0)
    assert torch.signbit(decoded[8])
    torch.testing.assert_close(encode([decoded]), codes, rtol=0, atol=0)


def test_fp4_reference_rejects_nan():
    with pytest.raises(RuntimeError, match="NaN"):
        torch_ref._elementwise_callable("to_f4e2m1")([torch.tensor([float("nan")])])


def test_fp4_reference_without_validation_encodes_nan_like_the_kernel():
    # No assert: every midpoint comparison of a NaN is false, so it encodes to the zero code, signed by its sign bit,
    # which is what the compiled encode (``emmy_to_f4e2m1``) returns.
    nan = torch.tensor([float("nan")])
    codes = torch_ref._elementwise_callable("to_f4e2m1", validate=False)([torch.cat([nan, -nan])])
    torch.testing.assert_close(codes, torch.tensor([0, 8], dtype=torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("validate", [True, False])
def test_build_callable_states_the_fp4_checks_only_when_validating(monkeypatch, validate):
    asserts = []
    monkeypatch.setattr(torch, "_assert_async", lambda *a, **k: asserts.append(a))
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4,), "f32"), node_id="x")
    g.add_node(ElementwiseOp(op="to_f4e2m1"), ["x"], Tensor("codes", (4,), "i32"), node_id="codes")
    g.inputs, g.outputs = ["x"], ["codes"]
    fn, inputs = torch_ref.build_callable(g, {"x": torch.tensor([0.5, -1.0, 2.9, 7.0])}, validate=validate)
    fn(*inputs)
    assert bool(asserts) is validate


def test_packed_fp4_table_lookup():
    from emmy.compiler.dtype import F4_VALUES, decode_f4x2

    bits = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    table = torch.tensor([[F4_VALUES[b & 15], F4_VALUES[b >> 4]] for b in range(256)])
    g = Graph()
    g.add_node(InputOp(), [], Tensor("table", (256, 2)), node_id="table")
    g.add_node(InputOp(), [], Tensor("bits", (16, 16), "f4e2m1x2"), node_id="bits")
    g.add_node(GatherOp(axis=0), ["table", "bits"], Tensor("out", (16, 16, 2)), node_id="out")
    g.inputs, g.outputs = ["table", "bits"], ["out"]
    fn, inputs = torch_ref.build_callable(g, {"table": table, "bits": bits})
    assert torch_ref.is_runnable(g)
    assert torch_ref.torch_dtype("f4e2m1x2") == torch.uint8
    np.testing.assert_array_equal(fn(*inputs).reshape(16, 32).numpy(), decode_f4x2(bits.numpy()))


def test_is_runnable_accepts_frontend():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (1, 4, 8)), node_id="x")
    g.add_node(InputOp(), [], Tensor("w", (8,)), node_id="w")
    g.add_node(RmsNormOp(), ["x", "w"], Tensor("o", (1, 4, 8)), node_id="o")
    g.inputs, g.outputs = ["x", "w"], ["o"]
    assert torch_ref.is_runnable(g)


def test_is_runnable_rejects_unmapped_elementwise():
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(ElementwiseOp(op="exp_fast"), ["x"], Tensor("o", (4, 8)), node_id="o")
    g.inputs, g.outputs = ["x"], ["o"]
    assert not torch_ref.is_runnable(g)


def test_square_is_runnable_and_squares():
    """A traced RMS statistic spells ``x ** 2`` as ``square``; without a mapping every program
    holding one (DeepSeek V4's hyper-connection twins) had no PyTorch reference at all."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4, 8)), node_id="x")
    g.add_node(ElementwiseOp(op="square"), ["x"], Tensor("o", (4, 8)), node_id="o")
    g.inputs, g.outputs = ["x"], ["o"]
    x = torch.from_numpy(_rng().standard_normal((4, 8)).astype(np.float32))
    fn, inputs = torch_ref.build_callable(g, {"x": x})
    with torch.no_grad():
        out = fn(*inputs)
    assert torch_ref.is_runnable(g)
    torch.testing.assert_close(out, x * x)


def test_transposed_half_matmul_preserves_float32_output():
    from emmy.compiler.trace.torch import trace_module

    class Projection(torch.nn.Module):
        def forward(self, x, weight):
            return torch.mm(x, weight.transpose(0, 1), out_dtype=torch.float32)

    x = torch.ones((1, 2), dtype=torch.float16)
    weight = torch.tensor([[1, 2**-12], [1, 2**-11]], dtype=torch.float16)
    graph = trace_module(Projection(), (x, weight))
    reference, inputs = torch_ref.build_callable(graph, {"x": x, "weight": weight})
    actual = reference(*inputs)
    torch.testing.assert_close(actual, x.float() @ weight.float().T, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert actual[0, 1] > actual[0, 0]
    assert actual.half()[0, 1] == actual.half()[0, 0]


def test_compute_dtype_evaluates_every_floating_tensor_in_that_dtype():
    """The FP64 evaluation a strict proof weighs both sides against: declared FP16 steps no longer round."""
    g = Graph()
    g.add_node(InputOp(), [], Tensor("x", (4,), "f16"), node_id="x")
    g.add_node(ElementwiseOp(op="add"), ["x", "x"], Tensor("y", (4,), "f16"), node_id="y")
    g.add_node(ElementwiseOp(op="subtract"), ["y", "x"], Tensor("z", (4,), "f16"), node_id="z")
    g.outputs = ["z"]
    x = torch.tensor([1.0001, 2.0, 3.0, 4.0], dtype=torch.float64)
    fn, inputs = torch_ref.build_callable(g, {"x": x}, compute_dtype=torch.float64)
    with torch.no_grad():
        out = fn(*inputs)
    assert out.dtype == torch.float64
    assert out.tolist() == x.tolist()
