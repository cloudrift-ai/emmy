"""Narrow float dtypes on the CUDA backend: fp16, bf16 and fp8 graphs compile, run on the GPU, and return the
numerics eager gives within the dtype's tolerance."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler import dtype as dt
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.frontend.ir import MatmulOp, RmsNormOp
from emmy.compiler.ir.stmt import Accum, Load, Write
from emmy.compiler.ir.tensor.ir import ElementwiseOp, ReduceOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from tests.compiler.helpers import recording_kernels, requires_cuda, statements


@requires_cuda
def test_f16_to_bf16_intermediate_rounds_before_multiply():
    """A fused kernel must keep the BF16 cast between an FP16 scale and its use."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("scale", (16,), dt.F16), node_id="scale")
    graph.add_node(InputOp(), [], Tensor("code", (16,), dt.BF16), node_id="code")
    graph.add_node(ElementwiseOp("copy"), ["scale"], Tensor("rounded", (16,), dt.BF16), node_id="rounded")
    graph.add_node(ElementwiseOp("multiply"), ["rounded", "code"], Tensor("out", (16,), dt.BF16), node_id="out")
    graph.inputs, graph.outputs = ["scale", "code"], ["out"]

    scale = np.array([1.00390625, -1.00390625] * 8, dtype=np.float16)
    code = dt.encode_bf16(np.array([3.0, -3.0] * 8, dtype=np.float32))
    feed = {"scale": scale, "code": code}
    expected, _ = NumpyBackend().run(graph, input_data=feed)
    shortcut = dt.encode_bf16(scale.astype(np.float32) * dt.decode_bf16(code))
    assert np.any(expected.outputs["out"] != shortcut), "fixture must distinguish the intermediate BF16 round"

    backend = CudaBackend()
    compiled = backend.compile(graph)
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if hasattr(n.op, "kernel_source"))
    assert "cvt.rn.bf16.f32" in sources
    actual, _ = backend.run(compiled, input_data=feed)
    np.testing.assert_array_equal(actual.outputs["out"], expected.outputs["out"])


@requires_cuda
@pytest.mark.parametrize(("length", "width"), [(8194, 2), (4096, 4)])
def test_bf16_runs_load_and_store_as_one_access(length, width):
    """A bf16 pointwise kernel reads and writes each lane's run as one vector access, as an f16 one does, and computes
    what the numpy backend does. The run's width is pinned: which width a card's pick takes is not this test's
    question, and an A100 takes runs of two where an RTX 5090 takes four."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (length,), dt.BF16), node_id="x")
    graph.add_node(ElementwiseOp("multiply"), ["x", "x"], Tensor("y", (length,), dt.BF16), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    feed = {"x": dt.encode_bf16(np.random.default_rng(0).standard_normal(length).astype(np.float32))}
    expected, _ = NumpyBackend().run(graph, input_data=feed)

    backend = CudaBackend()
    with pinned_knobs({"TILE": f"f{width}"}), recording_kernels() as kernels_of:
        compiled = backend.compile(graph)
    kernels = kernels_of(compiled)
    assert any(load.input == "x" and load.width > 1 for load in statements(kernels, Load)), "one vector read per run"
    assert any(write.output == "y" and write.width > 1 for write in statements(kernels, Write)), "one vector write per run"
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if hasattr(n.op, "kernel_source"))
    assert f"ld.global.nc.v{width}.b16" in sources and f"st.global.v{width}.b16" in sources, sources
    actual, _ = backend.run(compiled, input_data=feed)
    np.testing.assert_array_equal(actual.outputs["y"], expected.outputs["y"])


@requires_cuda
@pytest.mark.parametrize(("dtype", "delta"), [(dt.F16, 2**-10), (dt.F32, 2**-13)])
def test_separate_multiply_and_add_preserve_rounding(dtype, delta):
    """A multiply and an add round separately, as eager does, where the kernel's fusion decision is off. f16 is
    never fused; f32 is fused by default, so the check turns the decision off."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph = Graph()
    for name in ("a", "b", "c"):
        graph.add_node(InputOp(), [], Tensor(name, (32,), dtype), node_id=name)
    graph.add_node(ElementwiseOp("multiply"), ["a", "b"], Tensor("product", (32,), dtype), node_id="product")
    graph.add_node(ElementwiseOp("add"), ["product", "c"], Tensor("out", (32,), dtype), node_id="out")
    graph.inputs, graph.outputs = ["a", "b", "c"], ["out"]
    inputs = {name: np.full(32, value, dtype=dtype.np) for name, value in (("a", 1 + delta), ("b", 1 - delta), ("c", -1))}
    backend = CudaBackend()
    with pinned_knobs({} if dtype == dt.F16 else {"CONTRACT_FMA": False}):
        compiled = backend.compile(graph)
        result, _ = backend.run(compiled, input_data=inputs)
    np.testing.assert_array_equal(result.outputs["out"], inputs["a"] * inputs["b"] + inputs["c"])


@requires_cuda
def test_scalar_fp16_matmul_widens_products_before_accumulation():
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("a", (1, 3), dt.F16), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (3, 1), dt.F16), node_id="b")
    graph.add_node(MatmulOp(), ["a", "b"], Tensor("out", (1, 1), dt.F16), node_id="out")
    graph.inputs, graph.outputs = ["a", "b"], ["out"]
    a = np.array([[300, 300, 1.001]], dtype=np.float16)
    b = np.array([[300], [-300], [1.001]], dtype=np.float16)
    backend = CudaBackend()
    with pinned_knobs({"TILE": "", "REDUCE": "", "PLACE": "fuse"}):
        compiled = backend.compile(graph)
    result, _ = backend.run(compiled, input_data={"a": a, "b": b})
    np.testing.assert_array_equal(result.outputs["out"], a @ b)


@requires_cuda
@pytest.mark.parametrize("output_dtype", [dt.F16, dt.F32])
def test_e4m3_decode_exhaustive_cuda(output_dtype):
    """Every code, including subnormals, signed zero and both NaNs, matches the storage oracle."""
    from emmy.compiler.backend.cuda.backend import CudaBackend

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("bits", (256,), dt.F8E4M3), node_id="bits")
    graph.add_node(ElementwiseOp("from_f8e4m3"), ["bits"], Tensor("decoded", (256,), output_dtype), node_id="decoded")
    graph.inputs, graph.outputs = ["bits"], ["decoded"]
    bits = np.arange(256, dtype=np.uint8)
    backend = CudaBackend()
    result, _ = backend.run(backend.compile(graph), input_data={"bits": bits})
    got = result.outputs["decoded"]
    expected = dt.decode_f8(bits, "f8e4m3").astype(got.dtype)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_array_equal(got[finite], expected[finite])
    np.testing.assert_array_equal(np.signbit(got[finite]), np.signbit(expected[finite]))


def _fp16_chain_graph() -> Graph:
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1024,), dt.F16), node_id="x")
    g.add_node(op=ElementwiseOp("exp"), inputs=["x"], output=Tensor("e", (1024,), dt.F16), node_id="e")
    g.add_node(op=ElementwiseOp("negative"), inputs=["e"], output=Tensor("y", (1024,), dt.F16), node_id="y")
    g.inputs = ["x"]
    g.outputs = ["y"]
    return g


@requires_cuda
@pytest.mark.parametrize("fast_math", [False, True])
def test_fp16_elementwise_chain_cuda(monkeypatch, fast_math):
    from emmy.compiler.backend.cuda.backend import CudaBackend

    monkeypatch.setenv("EMMY_FAST_MATH", str(int(fast_math)))
    graph = _fp16_chain_graph()
    compiled = CudaBackend().compile(Pipeline.build(LOOP_PASSES).run(graph))
    # One kernel after fusion. An f16 exponential computes in f32 and rounds once, the approximate one under fast
    # math; the negation after it stays in halves.
    from emmy.compiler.ir.cuda import CudaOp

    cuda_nodes = [n for n in compiled.nodes.values() if isinstance(n.op, CudaOp)]
    assert cuda_nodes, "expected at least one CudaOp after lowering"
    sources = "\n".join(n.op.kernel_source for n in cuda_nodes)
    assert "neg.f16" in sources and "cvt.rn.f16.f32" in sources and "cvt.f32.f16" in sources, sources
    assert ("ex2.approx" in sources and "0f4B400001" not in sources) == fast_math, sources

    rng = np.random.default_rng(0)
    x_data = (rng.standard_normal(1024) * 0.5).astype(np.float16)

    result, _ = CudaBackend().run(compiled, input_data={"x": x_data})
    out = next(iter(result.outputs.values()))

    assert out.dtype == np.float16, f"expected float16 output, got {out.dtype}"
    expected = (-np.exp(x_data.astype(np.float32))).astype(np.float16)
    np.testing.assert_allclose(out.reshape(-1), expected, rtol=5e-3, atol=5e-3)


def _fp16_erf_graph() -> Graph:
    """fp16 graph that exercises the f32 fallback path: ``erf`` has no native
    fp16 form, so the kernel must promote inputs to float, run ``erff``, and
    demote back to ``__half`` for the store."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1024,), dt.F16), node_id="x")
    g.add_node(op=ElementwiseOp("erf"), inputs=["x"], output=Tensor("y", (1024,), dt.F16), node_id="y")
    g.inputs = ["x"]
    g.outputs = ["y"]
    return g


@requires_cuda
def test_fp16_fallback_to_float_for_non_native_op():
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.cuda import CudaOp

    compiled = CudaBackend().compile(Pipeline.build(LOOP_PASSES).run(_fp16_erf_graph()))
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if isinstance(n.op, CudaOp))
    # The buffers stay halves; the fallback widens the input and narrows the store, with the f32 error function
    # in between.
    assert any(line.strip().startswith("ld.global.nc") and ".b16" in line for line in sources.splitlines()), sources
    assert "fma.rn" in sources and ".f32" in sources, f"expected the f32 error function, got:\n{sources}"
    assert "cvt.f32.f16" in sources, f"expected promote-to-float at use, got:\n{sources}"
    assert "cvt.rn.f16.f32" in sources, f"expected demote-to-half at store, got:\n{sources}"

    rng = np.random.default_rng(1)
    x_data = (rng.standard_normal(1024) * 0.5).astype(np.float16)
    result, _ = CudaBackend().run(compiled, input_data={"x": x_data})
    out = next(iter(result.outputs.values()))
    assert out.dtype == np.float16
    import math  # noqa: PLC0415

    expected = np.array([math.erf(float(v)) for v in x_data.astype(np.float32)], dtype=np.float16)
    np.testing.assert_allclose(out.reshape(-1), expected, rtol=5e-3, atol=5e-3)


def _fp16_sum_graph() -> Graph:
    """fp16 input + sum reduction. The Init-placement pass picks F32 for
    the accumulator (any fp16 input promotes), so the rendered kernel
    declares ``float acc`` and combines via ``acc += __half2float(value)``."""
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1024,), dt.F16), node_id="x")
    # Output dtype is fp16 to match HF reduction conventions (sum
    # stays in input dtype downstream; the accumulator is the only
    # f32 step).
    g.add_node(op=ReduceOp(op="sum", axis=0), inputs=["x"], output=Tensor("s", (1,), dt.F16), node_id="s")
    g.inputs = ["x"]
    g.outputs = ["s"]
    return g


@requires_cuda
def test_fp16_reduction_uses_fp32_accumulator_on_cuda():
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.cuda import CudaOp

    with recording_kernels() as kernels_of:
        compiled = CudaBackend().compile(Pipeline.build(LOOP_PASSES).run(_fp16_sum_graph()))
    # The accumulator is f32 (the promotion); the value converts at the combine, the store back to f16.
    folds = statements(kernels_of(compiled), Accum)
    assert folds and all(fold.dtype == dt.F32 for fold in folds), folds
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if isinstance(n.op, CudaOp))
    assert "cvt.f32.f16" in sources, f"expected the half widened at the combine, got:\n{sources}"
    assert "cvt.rn.f16.f32" in sources, f"expected the sum narrowed at the store, got:\n{sources}"

    rng = np.random.default_rng(2)
    x_data = (rng.standard_normal(1024) * 0.1).astype(np.float16)
    result, _ = CudaBackend().run(compiled, input_data={"x": x_data})
    out = next(iter(result.outputs.values()))
    assert out.dtype == np.float16
    expected = np.array([x_data.astype(np.float32).sum()], dtype=np.float16)
    np.testing.assert_allclose(out.reshape(-1), expected, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Real-world reduction shapes — matmul / softmax / RMSNorm
# ---------------------------------------------------------------------------


@requires_cuda
def test_fp16_matmul_cuda():
    """fp16 matmul: k-reduction with __half loads and f32 accumulator.
    The decomposition expands to a Loop(k) > Loop(...) > Accum chain;
    the Init-placement pass picks F32 because both inputs are fp16."""
    from emmy.compiler.backend.cuda.backend import CudaBackend

    m, k, n = 8, 16, 8
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("a", (m, k), dt.F16), node_id="a")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("b", (k, n), dt.F16), node_id="b")
    g.add_node(op=MatmulOp(), inputs=["a", "b"], output=Tensor("c", (m, n), dt.F16), node_id="c")
    g.inputs = ["a", "b"]
    g.outputs = ["c"]

    rng = np.random.default_rng(3)
    a_data = (rng.standard_normal((m, k)) * 0.1).astype(np.float16)
    b_data = (rng.standard_normal((k, n)) * 0.1).astype(np.float16)

    be = CudaBackend()
    result, _ = be.run(be.compile(g), input_data={"a": a_data, "b": b_data})
    out = next(iter(result.outputs.values())).reshape(m, n)
    assert out.dtype == np.float16

    expected = (a_data.astype(np.float32) @ b_data.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(out, expected, rtol=5e-3, atol=5e-3)


@requires_cuda
def test_fp16_rmsnorm_cuda():
    """fp16 RMSNorm: ``x * rsqrt(mean(x*x) + eps) * weight``. The
    sum-of-squares reduction needs the f32 accumulator (x^2 in fp16
    can overflow / underflow for typical activation magnitudes)."""
    from emmy.compiler.backend.cuda.backend import CudaBackend

    rows, cols = 4, 64
    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (rows, cols), dt.F16), node_id="x")
    g.add_node(op=InputOp(), inputs=[], output=Tensor("w", (cols,), dt.F16), node_id="w")
    g.add_node(op=RmsNormOp(eps=1e-6), inputs=["x", "w"], output=Tensor("y", (rows, cols), dt.F16), node_id="y")
    g.inputs = ["x", "w"]
    g.outputs = ["y"]

    rng = np.random.default_rng(5)
    x_data = rng.standard_normal((rows, cols)).astype(np.float16)
    w_data = rng.standard_normal((cols,)).astype(np.float16)

    be = CudaBackend()
    result, _ = be.run(be.compile(g), input_data={"x": x_data, "w": w_data})
    out = next(iter(result.outputs.values())).reshape(rows, cols)
    assert out.dtype == np.float16

    xf = x_data.astype(np.float32)
    rms = np.sqrt((xf * xf).mean(axis=-1, keepdims=True) + 1e-6)
    expected = ((xf / rms) * w_data.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(out, expected, rtol=1e-2, atol=1e-2)


@requires_cuda
def test_fp16_max_reduction_stays_in_fp16():
    """``max`` is a selection (no magnitude accumulation), so it stays in
    the input dtype. The kernel keeps a half accumulator and takes the
    half maximum — not promote to float."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.cuda import CudaOp

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1024,), dt.F16), node_id="x")
    g.add_node(op=ReduceOp(op="maximum", axis=0), inputs=["x"], output=Tensor("m", (1,), dt.F16), node_id="m")
    g.inputs = ["x"]
    g.outputs = ["m"]

    be = CudaBackend()
    with recording_kernels() as kernels_of:
        compiled = be.compile(g)
    # The accumulator is f16: a selection needs no precision boost.
    folds = statements(kernels_of(compiled), Accum)
    assert folds and all(fold.dtype == dt.F16 for fold in folds), folds
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if isinstance(n.op, CudaOp))
    # The combine is the half maximum, not the f32 one.
    assert "max.f16" in sources and "max.f32" not in sources, f"expected the half maximum, got:\n{sources}"


@requires_cuda
def test_f32_floor_renders_and_rounds_down():
    """``floor`` (Ministral 3's position-dependent query scale) is the conversion that rounds toward minus infinity."""
    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.cuda import CudaOp

    g = Graph()
    g.add_node(op=InputOp(), inputs=[], output=Tensor("x", (1024,), dt.F32), node_id="x")
    g.add_node(op=ElementwiseOp("floor"), inputs=["x"], output=Tensor("y", (1024,), dt.F32), node_id="y")
    g.inputs, g.outputs = ["x"], ["y"]
    compiled = CudaBackend().compile(Pipeline.build(LOOP_PASSES).run(g))
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if isinstance(n.op, CudaOp))
    assert "cvt.rmi." in sources, sources

    x_data = (np.random.default_rng(2).standard_normal(1024) * 8).astype(np.float32)
    result, _ = CudaBackend().run(compiled, input_data={"x": x_data})
    np.testing.assert_array_equal(next(iter(result.outputs.values())).reshape(-1), np.floor(x_data))


def test_a_comparison_declared_a_float_converts_its_truth_value():
    """A comparison yields a truth value whatever its operands compute at: declared f32 (a mask the frontend keeps as a
    number), it is a definition of its own at ``bool``, converted once, and the type check holds the two apart."""
    from emmy.compiler.ir.stmt import Body, check_types, parse_body, pretty_body
    from emmy.compiler.ir.types import explicit_conversions
    from emmy.compiler.target import native_f16_ops

    body = explicit_conversions(Body(parse_body("f16 a = load A[i]\nf32 m = a < 0.0")), {"A": dt.F16}, native_f16_ops())
    assert list(pretty_body(body)) == ["f16 a = load A[i]", "f32 a__f32 = (f32)a", "bool m__bool = a__f32 < 0.0", "f32 m = (f32)m__bool"]
    check_types(body, {"A": "f16"})
    with pytest.raises(TypeError, match="a comparison defines a f32 value"):
        check_types(Body(parse_body("f32 a = load A[i]\nf32 m = a < 0.0")), {"A": "f32"})


def test_a_where_of_two_halves_selects_at_f16_and_reads_its_test_as_it_stands():
    """A choice gives back one of its values, so it computes at their dtype whatever its test is: a ``where`` of two f16
    values is f16 natively, a test is read as a truth value, never converted, and one that is no name is a truth value
    of its own. Declared f32, the values are converted to it and the test still is not."""
    from emmy.compiler.ir.stmt import Body, check_types, parse_body, pretty_body
    from emmy.compiler.ir.types import explicit_conversions
    from emmy.compiler.target import native_f16_ops

    def typed(text: str) -> list[str]:
        body = explicit_conversions(
            Body(parse_body(f"f16 a = load A[i]\nf16 b = load B[i]\n{text}")), {"A": dt.F16, "B": dt.F16}, native_f16_ops()
        )
        check_types(body, {"A": "f16", "B": "f16"})
        return list(pretty_body(body))[2:]

    assert typed("let k = i < 2\nv = where(k, a, b)") == ["let k = i < 2", "f16 v = where(k, a, b)"]
    assert typed("v = where(a > 0.0, a, 0.0)") == ["f32 a__f32 = (f32)a", "bool v__e0 = a__f32 > 0.0", "f16 v = where(v__e0, a, 0.0)"]
    assert typed("bool c = a < b\nf32 v = where(c, a, b)")[-1] == "f32 v = where(c, a__f32, b__f32)"


@requires_cuda
def test_a_where_of_two_halves_and_what_reads_it_round_as_torch_does():
    """``where(a > 0, a, b) * a + b`` on f16 is three f16 operations in torch, each rounded, and so it is on the card:
    the ``where`` selects between the halves as they stand, and a product past 65504 is inf, even where the sum after
    it would come back in range."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.ir.cuda import CudaOp
    from emmy.compiler.trace.torch import trace_module

    class Chain(torch.nn.Module):
        def forward(self, a, b):
            return torch.where(a > 0, a, b) * a + b

    rng = np.random.default_rng(0)
    a = torch.from_numpy((rng.standard_normal(1024) * 4).astype(np.float16))
    b = torch.from_numpy((rng.standard_normal(1024) * 4).astype(np.float16))
    a[:2], b[:2] = torch.tensor([300.0, 1.001]), torch.tensor([-30000.0, 1.0])
    backend = CudaBackend()
    compiled = backend.compile(trace_module(Chain(), (a, b)))
    sources = "\n".join(n.op.kernel_source for n in compiled.nodes.values() if isinstance(n.op, CudaOp))
    assert "selp.b16" in sources and "selp.f32" not in sources, sources
    result, _ = backend.run(compiled, input_data={"a": a.numpy(), "b": b.numpy()})
    out = next(iter(result.outputs.values())).reshape(-1)
    expected = Chain()(a, b).numpy()
    assert np.isinf(expected[0]) and np.isinf(out[0])
    np.testing.assert_array_equal(out, expected)


_PAST_F32 = 2**24 + 1  # the least whole number an f32 does not hold


@requires_cuda
@pytest.mark.parametrize(
    "case",
    [
        "maximum",
        "clamp",
        "abs",
        "bitwise_not",
        "truth_plus",
        "truth_or",
        "truth_and",
        "truth_not",
        "truth_sum",
        "truth_times_float",
        "index_sum",
        "scalar_equal",
        "count",
        "true_divide",
        "floor_divide",
        "trunc_divide",
        "trunc_divide_by_two",
        "remainder",
        "fmod",
        "fmod_by_four",
        "relu",
        "floor",
    ],
)
def test_an_operation_over_long_integers_gives_what_torch_gives(case):
    """i64 operations traced from torch, at values an f32 does not hold and with negative operands: each computes as
    integers and gives torch's value exactly. A truth value with an integer is that integer, and the sum of two truth
    values their or, as torch has it. A true division is a float one, as torch's is: each operand converted to f32
    first (`3 * 2**24 + 3` over 3 is 16777218, not the exact quotient rounded), and no approximate division."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.trace.torch import trace_module

    forms = {
        "maximum": lambda x, y: torch.maximum(x, y),
        "clamp": lambda x, y: x.clamp(min=-3, max=2**40),
        "abs": lambda x, y: x.abs(),
        "bitwise_not": lambda x, y: ~x,
        "truth_plus": lambda x, y: (x > y) + x,
        "truth_or": lambda x, y: (x > 0) | (y > 0),
        "truth_and": lambda x, y: (x > 0) & (y > 0),
        "truth_not": lambda x, y: ~(x > 0),
        "truth_sum": lambda x, y: (x > 0) + (y > 0),
        "truth_times_float": lambda x, y: (x > y) * y.float(),
        "index_sum": lambda x, y: x * 9 + torch.arange(x.shape[0]),
        "scalar_equal": lambda x, y: x == 2**24,
        "count": lambda x, y: (x > y).sum(),
        "true_divide": lambda x, y: torch.div(x, y),
        "floor_divide": lambda x, y: torch.div(x, y, rounding_mode="floor"),
        "trunc_divide": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
        "trunc_divide_by_two": lambda x, y: torch.div(x, 2, rounding_mode="trunc"),
        "remainder": lambda x, y: x % y,
        "fmod": lambda x, y: x.fmod(y),
        "fmod_by_four": lambda x, y: x.fmod(4),
        "relu": lambda x, y: x.relu(),
        "floor": lambda x, y: x.floor() + x.ceil() + x.trunc() + y,
    }

    class Case(torch.nn.Module):
        def forward(self, x, y):
            return forms[case](x, y)

    x = torch.tensor([_PAST_F32, -_PAST_F32, 7, -7, 2**40 + 3, 0, 5, -1, 3 * 2**24 + 3], dtype=torch.int64)
    y = torch.tensor([2, 3, -2, 2, 5, 1, _PAST_F32, -4, 3], dtype=torch.int64)
    backend = CudaBackend()
    with pinned_knobs({"FAST_DIV": False}):
        compiled = backend.compile(trace_module(Case(), (x, y)))
        result, _ = backend.run(compiled, input_data={"x": x.numpy(), "y": y.numpy()})
    expected = Case()(x, y).numpy()
    np.testing.assert_array_equal(next(iter(result.outputs.values())).reshape(expected.shape), expected)


@requires_cuda
def test_a_16_bit_product_that_wraps_divides_as_a_negative_number():
    """``i * 300`` of a loop index held in an i16 passes the type, so half of its values are negative: the compiler once
    took the range of the product for the value's and divided it as an unsigned number."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.trace.dynamic import build_torch_dynamic_shapes
    from emmy.compiler.trace.torch import trace_module

    class Case(torch.nn.Module):
        def forward(self, x):
            return (torch.arange(x.shape[0], dtype=torch.int16) * 300) // 3 + x

    x = torch.arange(256, dtype=torch.int16)
    backend = CudaBackend()
    compiled = backend.compile(trace_module(Case(), (x,), dynamic_shapes=build_torch_dynamic_shapes([("rows", "x", 0)])))
    result, _ = backend.run(compiled, input_data={"x": x.numpy()})
    np.testing.assert_array_equal(next(iter(result.outputs.values())), Case()(x).numpy())


_BYTE_FORMS = {
    "sum": lambda x, y: x + y,
    "product": lambda x, y: x * y,
    "choice": lambda x, y: x.where(x > y, y),
    "difference": lambda x, y: x - y,
    "negation": lambda x, y: -x,
    "complement": lambda x, y: ~x,
    "shift": lambda x, y: (x + y) >> 1,
    "quotient": lambda x, y: (x + y) // 3,
    "maximum_of_sum": lambda x, y: (x + y).maximum(y),
    "test_of_sum": lambda x, y: (x + y) < y,
    "float_of_sum": lambda x, y: (x + y).float() * 0.5,
    "largest": lambda x, y: (x + y).amax(),
    "total": lambda x, y: (x * y).sum(),
}


@requires_cuda
@pytest.mark.parametrize("case", _BYTE_FORMS)
def test_an_operation_over_bytes_wraps_as_torch_wraps_it(case):
    """A u8 value is computed in 32 bits and kept to its low 8: what is stored and what the kernel reads of it are both
    torch's, at every pair of bytes a carry, a borrow and a product pass 255 at."""
    import torch

    from emmy.compiler.backend.cuda.backend import CudaBackend
    from emmy.compiler.trace.torch import trace_module

    class Case(torch.nn.Module):
        def forward(self, x, y):
            return _BYTE_FORMS[case](x, y)

    x = torch.arange(256, dtype=torch.uint8)
    y = torch.tensor([0, 1, 7, 100, 128, 200, 254, 255], dtype=torch.uint8).repeat(32)
    backend = CudaBackend()
    compiled = backend.compile(trace_module(Case(), (x, y)))
    result, _ = backend.run(compiled, input_data={"x": x.numpy(), "y": y.numpy()})
    expected = Case()(x, y).numpy()
    np.testing.assert_array_equal(next(iter(result.outputs.values())).reshape(expected.shape), expected)


def test_a_where_of_two_long_integers_selects_at_i64_under_a_truth_value():
    """A ``where`` of two i64 values under a bool test is an i64 selection. Its test once took part in its type, so it
    computed in f32, and an index past 2**24 came back another index."""
    from emmy.compiler.ir.stmt import Body, check_types, parse_body, pretty_body
    from emmy.compiler.ir.types import explicit_conversions
    from emmy.compiler.target import native_f16_ops

    text = "i64 x = load X[i]\ni64 y = load Y[i]\nbool c = i < 2\nv = where(c, x, y)\ni64 O[i] = v"
    body = explicit_conversions(Body(parse_body(text)), {"X": dt.I64, "Y": dt.I64, "O": dt.I64}, native_f16_ops())
    check_types(body, {"X": "i64", "Y": "i64", "O": "i64"})
    assert list(pretty_body(body))[3:] == ["i64 v = where(c, x, y)", "i64 O[i] = v"]
