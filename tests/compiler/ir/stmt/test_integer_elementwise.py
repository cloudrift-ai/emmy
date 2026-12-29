"""Generic integer elementwise typing and its host C++ rendering."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.dtype import F8E4M3, F16, F32, I64, U32
from emmy.compiler.graph import Node, Tensor
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.render import RenderCtx
from emmy.compiler.ir.stmt import Statement, parse_body, written_out
from emmy.compiler.ir.types import explicit_conversions, value_dtypes
from tests.compiler.helpers import compile_with_kernels, render_typed


def _stmt(text: str) -> Statement:
    (stmt,) = parse_body(text)
    return stmt


def _stamped(result: str) -> list[str]:
    """The lines of ``out[0] = result`` over two ``u32`` buffers once the kernel's types are stamped."""
    body = parse_body(
        f"""
        a = load lhs[0]
        b = load rhs[0]
        {result}
        out[0] = result
        """
    )
    out = Tensor("out", (1,), U32)
    kernel = KernelOp(
        body=body,
        inputs={"lhs": Tensor("lhs", (1,), U32), "rhs": Tensor("rhs", (1,), U32)},
        outputs={"out": out},
    )
    root = Node(id="out", op=kernel, inputs=["lhs", "rhs"], outputs=(out,))
    stamped = import_module("emmy.compiler.pipeline.passes.lowering.materialize.030_stamp_types").rewrite(root)
    assert stamped is not None
    return str(stamped.body).splitlines()


# The infix each integer operation is spelled by in a body's text and in C.
_SYMBOL = {
    "add": "+",
    "subtract": "-",
    "multiply": "*",
    "floor_divide": "//",
    "remainder": "%",
    "left_shift": "<<",
    "right_shift": ">>",
    "bitwise_and": "&",
    "bitwise_or": "|",
    "bitwise_xor": "^",
}


@pytest.mark.parametrize(
    ("op", "symbol"),
    [
        ("floor_divide", "/"),
        ("trunc_divide", "/"),
        ("remainder", "%"),
        ("left_shift", "<<"),
        ("right_shift", ">>"),
        ("bitwise_and", "&"),
        ("bitwise_or", "|"),
        ("bitwise_xor", "^"),
    ],
)
def test_integer_assign_renders_natively(op, symbol):
    ctx = RenderCtx(ssa_dtypes={"a": "u32", "b": "u32"})
    line = render_typed([_stmt(f"result = {op}(a, b)")], ctx)[0]
    assert line == f"    unsigned int result = a {symbol} b;"
    assert ctx.ssa_dtypes["result"] == "u32"


def test_a_float_literal_over_integer_operands_renders_a_float_operation():
    """The normal form spells a float constant inline where a typed binding stood (``let f32 half = 0.5`` read by
    ``multiply(half, code)``), so a float literal over integer operands keeps the operation a float one; an integer
    literal still contributes no dtype."""
    ctx = RenderCtx(ssa_dtypes={"a": "i32"})
    assert render_typed([_stmt("v = multiply(0.5, a)")], ctx) == [
        "    float a__f32 = static_cast<float>(a);",
        "    float v = 0.5f * a__f32;",
    ]
    assert ctx.ssa_dtypes["v"] == "f32"
    ctx = RenderCtx(ssa_dtypes={"a": "i32"})
    assert render_typed([_stmt("v = maximum(0.0, a)")], ctx)[-1].startswith("    float v = ")
    ctx = RenderCtx(ssa_dtypes={"a": "i32"})
    assert render_typed([_stmt("v = multiply(2, a)")], ctx)[0].startswith("    int v = ")


def test_a_whole_number_float_literal_stays_a_float_in_the_normal_form():
    """A whole-number literal is an integer only where it was given as one, so ``code - eight`` with ``f32 eight = 8.0``
    stays a float operation over the u8, and never ``in0 - 8``, which the stamp would type at the code's width and
    compute as 251 where torch computes -5.0."""

    def stored(operations: str, code: int) -> tuple[str, float]:
        """The type of the value the normal form stores and that value, for the u8 ``code``."""
        kernel = LoopOp(body=parse_body(f"u8 code = load C[0]\n{operations}\nO[0] = v"))
        (store,) = kernel.writes
        return value_dtypes(kernel.body)[store.values[0]].name, float(kernel.forward(np.array([code], dtype=np.uint8))[0])

    assert stored("f32 eight = 8.0\nv = subtract(code, eight)", 3) == ("f32", -5.0)
    assert stored("v = multiply(2.0, code)", 200) == ("f32", 400.0)
    assert stored("v = add(code, code)", 200) == ("u8", 144.0)
    # The product with 1.0 is what makes the square a float one.
    assert stored("u = multiply(code, 1.0)\nv = multiply(u, u)", 200) == ("f32", 40000.0)
    ctx = RenderCtx(ssa_dtypes={"in0": "u8"})
    assert render_typed([_stmt("v0 = in0 - 8.0")], ctx) == [
        "    float in0__f32 = static_cast<float>(in0);",
        "    float v0 = in0__f32 - 8.0f;",
    ]
    assert ctx.ssa_dtypes["v0"] == "f32"


def test_f32_bitwise_names_remain_logical_masks():
    ctx = RenderCtx(ssa_dtypes={"a": "f32", "b": "f32"})
    assert render_typed([_stmt("both = bitwise_and(a, b)")], ctx) == ["    float both = a && b;"]
    assert render_typed([_stmt("either = bitwise_or(a, b)")], ctx) == ["    float either = a || b;"]


@pytest.mark.parametrize(
    "op",
    ["add", "subtract", "multiply", "floor_divide", "remainder", "left_shift", "right_shift", "bitwise_and", "bitwise_or", "bitwise_xor"],
)
def test_stamp_types_preserves_integer_assign_and_write(op):
    lines = _stamped(f"result = {op}(a, b)")
    assert f"u32 result = a {_SYMBOL[op]} b" in lines
    assert "u32 out[0] = result" in lines


def test_stamp_types_keeps_a_declared_integer_width_on_integer_algebra():
    """A narrower integer dtype declared on integer algebra is the result's width — the normal form spells a narrowing
    as the dtype of the definition it narrows, where a separate ``copy`` once did — and the stamp keeps it."""
    assert "u16 result = a + b" in _stamped("u16 result = add(a, b)")


def test_stamp_types_keeps_a_declared_float_dtype_on_integer_algebra():
    """A declared dtype is the result type: the shift computes at its operands' u32 and converts once, as torch
    converts the integer result — never ``(float)a << (float)b``, which has no float spelling, nor a re-stamp to u32
    that would run an all-integer consumer at u32 where torch's float path does not overflow."""
    assert "f32 result = a << b" in _stamped("f32 result = left_shift(a, b)")
    ctx = RenderCtx()
    ctx.ssa_dtypes.update(a="u32", b="u32")
    lines = render_typed([_stmt("f32 result = left_shift(a, b)")], ctx)
    assert lines == ["    unsigned int result__u32 = a << b;", "    float result = static_cast<float>(result__u32);"]


def test_an_fp8_decode_is_a_float_value():
    """An operation the compiler knows no property of promotes its operands as one with no integer form, so the decode
    of an fp8 value is its f32 value. Typed an integer, it truncated every NVFP4 block scale to a whole number."""
    body = parse_body(
        """
        f8e4m3 s = load scale[0]
        x = load lhs[0]
        v = from_f8e4m3(s)
        y = x / v
        out[0] = y
        """
    )
    typed = str(explicit_conversions(body, {"scale": F8E4M3, "lhs": F32, "out": F32}, frozenset())).splitlines()
    assert "f32 v = (f32)s" in typed, typed


@pytest.mark.parametrize(("op", "start"), [("maximum", "-2147483647 - 1"), ("minimum", "2147483647"), ("add", "0")])
def test_an_integer_fold_starts_from_its_types_bound(op, start):
    """An integer type holds no infinity: a maximum over ``i32`` starts from the type's lowest value and a minimum from
    its highest, as a scan's seed does. A float stand-in (``-1e+30f``) converted to an integer is undefined in C."""
    ctx = RenderCtx()
    ctx.ssa_dtypes.update(x="i32")
    lines = render_typed(parse_body(f"for k in 0..4:\n  i32 t <- {op}(t, x) over k"), ctx)
    assert lines[0] == f"    int t = {start};", lines


_PAST_F32 = 2**24 + 1  # the least whole number an f32 does not hold


def _held(dtype, value):
    """``value`` held at ``dtype``: an integer or a truth value as it is, a float rounded to it."""
    if dtype.name == "bool":
        return bool(value)
    if dtype.name in ("i32", "i64"):
        return int(value)
    return float(np.float32(value))


def _computed(line: str):
    """What ``O[0] = v`` stores after ``line``, typed as the compiler types it and run with every value held at the
    type its statement says: ``x`` is 2**24 + 1, ``y`` is 5, ``k`` is the i32 3 and ``c`` holds. A quotient is stored to
    an f32 buffer, anything else to an i64 one."""
    from emmy.compiler.dtype import I32, I64
    from emmy.compiler.ir.stmt import Assign, Let, Load, Loop, Write

    body = parse_body(
        f"for i in 0..2:\n  i64 x = load X[0]\n  i64 y = load Y[0]\n  i32 k = load K[0]\n  bool c = y < x\n  {line}\n  O[i] = v"
    )
    out_dtype = F32 if "/" in line else I64
    typed = explicit_conversions(body, {"X": I64, "Y": I64, "K": I32, "O": out_dtype}, frozenset())
    inputs, stored = {"X": _PAST_F32, "Y": 5, "K": 3}, {}

    def run(stmts, env):
        for s in stmts:
            if isinstance(s, Loop):
                for at in range(int(s.axis.extent.as_static())):
                    run(s.body, {**env, s.axis.name: np.int64(at)})
            elif isinstance(s, Load):
                env[s.name] = np.int64(inputs[s.input])
            elif isinstance(s, (Assign, Let)):
                env[s.name] = _held(s.dtype, s.value.eval(env)) if s.dtype is not None else s.value.eval(env)
            elif isinstance(s, Write):
                stored[int(s.index[0].eval(env))] = env[s.values[0]]

    run(typed, {})
    return stored[1], typed


@pytest.mark.parametrize(
    ("line", "exact"),
    [
        ("v = maximum(x, y)", _PAST_F32),
        ("v = minimum(x, 2 * x)", _PAST_F32),
        ("v = abs(-x)", _PAST_F32),
        ("v = -1 - x", ~_PAST_F32),
        ("v = c + x", _PAST_F32 + 1),
        ("v = c * 3 + x", _PAST_F32 + 3),
        ("v = where(c, 16777217, 2)", _PAST_F32),
        ("v = where(c, c, 9) + x", _PAST_F32 + 1),
        ("v = x * 9 + i", _PAST_F32 * 9 + 1),
        ("v = (i64)k + x", _PAST_F32 + 3),
        ("v = maximum(where(c, x, y), 0)", _PAST_F32),
        ("v = k * k + x", _PAST_F32 + 9),
        ("v = x / y", float(np.float32(_PAST_F32) / np.float32(5))),
    ],
)
def test_an_operation_over_integers_holds_a_value_past_what_an_f32_holds(line, exact):
    """An operation whose operands are all whole numbers computes as integers at their type, so a value an f32 would
    round comes back exact. A true division is a float one, as torch's is: its operands are converted to f32 first."""
    value, typed = _computed(line)
    assert value == exact, (line, value, [str(s) for s in typed.iter()])


def _traced_run(fn, *tensors):
    """What the one kernel the loop passes lower ``fn`` to stores, and its buffer's dtype: typed as the compiler types it
    and run with every value held at the type its statement says, as `_computed` runs a line."""
    import torch

    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import Accum, Assign, Let, Load, Loop, Write
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.trace.torch import trace_module

    class Fn(torch.nn.Module):
        def forward(self, x, y, f):
            return fn(x, y, f)

    names = ["x", "y", "f"]
    graph = Pipeline.build(LOOP_PASSES).run(trace_module(Fn(), tensors))
    (node,) = [n for n in graph.nodes.values() if isinstance(n.op, LoopOp)]
    dtypes = {name: graph.buffer(name).dtype for name in [*node.inputs, node.id]}
    # The run below reads every operation, so it takes the kernel written out: no call is left to follow.
    typed = explicit_conversions(written_out(node.op.body), dtypes, frozenset())
    inputs, stored = {name: t.reshape(-1).numpy() for name, t in zip(names, tensors, strict=True)}, {}

    def run(stmts, env):
        for s in stmts:
            if isinstance(s, Loop):
                inner = {**env, **{a.name: _held(a.dtype, 0) for a in s.body if isinstance(a, Accum)}}
                for at in range(int(s.axis.extent.as_static())):
                    inner[s.axis.name] = np.int64(at)
                    run(s.body, inner)
                env.update({a.name: inner[a.name] for a in s.body if isinstance(a, Accum)})
            elif isinstance(s, Load):
                env[s.name] = inputs[s.input][int(s.index[0].eval(env)) if s.index else 0]
            elif isinstance(s, (Assign, Let)):
                env[s.name] = _held(s.dtype, s.value.eval(env)) if s.dtype is not None else s.value.eval(env)
            elif isinstance(s, Accum):
                env[s.name] = _held(s.dtype, env[s.name] + env[s.value.name])
            elif isinstance(s, Write):
                stored[int(s.index[0].eval(env)) if s.index else 0] = env[s.values[0]]

    run(typed, {})
    return [stored[i] for i in sorted(stored)], graph.buffer(node.id).dtype.name


_X = [7, -7, _PAST_F32, 3 * 2**24 + 3]
_Y = [2, -2, 3, 3]


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x, y, f: (x > 0) + x, id="bool + i64"),
        pytest.param(lambda x, y, f: (x > 0) * f, id="bool * f32"),
        pytest.param(lambda x, y, f: (x > 0) & (y > 0), id="b1 & b2"),
        pytest.param(lambda x, y, f: (x > 0) | (y > 0), id="b1 | b2"),
        pytest.param(lambda x, y, f: ~(x > 0), id="~b"),
        pytest.param(lambda x, y, f: (x > 0) + (y > 0), id="bool + bool"),
        pytest.param(lambda x, y, f: (x.view(2, 2) > 0).sum(1), id="count"),
        pytest.param(lambda x, y, f: x / y, id="i64 / i64"),
    ],
)
def test_an_operation_over_whole_numbers_gives_what_torch_gives(fn):
    """Torch decides each shape: a truth value with an i64 is an i64 and with an f32 an f32; the and, or and not of
    truth values are truth values, and so is their sum, which torch takes as their or (the trace declares it bool, so
    it computes at i32 and its conversion to a truth value is a test against zero); a count of truth values folds at
    i64. A true division converts each i64 to f32 first, so `3 * 2**24 + 3` over 3 is 16777218, not the exact quotient
    rounded (16777216)."""
    import torch

    x, y, f = torch.tensor(_X), torch.tensor(_Y), torch.tensor([0.5, 1.5, -2.0, 3.0])
    want = fn(x, y, f)
    got, dtype = _traced_run(fn, x, y, f)
    assert dtype == {torch.int64: "i64", torch.float32: "f32", torch.bool: "bool"}[want.dtype]
    assert want.reshape(-1).tolist() == [np.asarray(g).item() for g in got]


_WIDE_X = [7, -7, 7, -7, 0, _PAST_F32, -(3 * 2**31 + 5), 2**40 + 3]
_WIDE_Y = [2, 2, -2, -2, -3, 3, 7, -5]


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x, y, f: torch_div(x, y, "floor"), id="floor of x / y"),
        pytest.param(lambda x, y, f: torch_div(x, y, "trunc"), id="trunc of x / y"),
        pytest.param(lambda x, y, f: torch_div(x, 2, "trunc"), id="trunc of x / 2"),
        pytest.param(lambda x, y, f: torch_div(x.abs(), 3, "trunc"), id="trunc of abs(x) / 3"),
        pytest.param(lambda x, y, f: x % y, id="x % y"),
        pytest.param(lambda x, y, f: x.fmod(y), id="fmod of x and y"),
        pytest.param(lambda x, y, f: x.fmod(3), id="fmod of x and 3"),
        pytest.param(lambda x, y, f: x.abs().fmod(4), id="fmod of abs(x) and 4"),
        pytest.param(lambda x, y, f: x.relu() + y, id="relu"),
    ],
)
def test_an_operation_that_reads_the_sign_of_an_integer_gives_what_torch_gives(fn):
    """A quotient of integers rounds down or toward zero as it was traced, and its remainder takes the divisor's sign or
    the dividend's: at operands of either sign, at zero, and at values past 2**31 and past what an f32 holds."""
    import torch

    x, y = torch.tensor(_WIDE_X), torch.tensor(_WIDE_Y)
    want = fn(x, y, None)
    got, dtype = _traced_run(fn, x, y, torch.zeros(len(_WIDE_X)))
    assert dtype == "i64"
    assert want.tolist() == [int(g) for g in got]


def torch_div(x, y, mode):
    import torch

    return torch.div(x, y, rounding_mode=mode)


@pytest.mark.parametrize("op", ["floor", "ceil", "trunc"])
def test_a_whole_number_rounded_is_itself(op):
    """The floor of an integer is the integer, exactly and at its own type past 2**24, as torch has it, and a kernel of it
    compiles; the floor of a float stays one."""
    import torch

    from emmy.compiler.context import Context
    from emmy.compiler.trace.torch import trace_module

    x, y, f = torch.tensor(_X), torch.tensor(_Y), torch.tensor([0.5, 1.5, -2.5, 3.0])
    got, dtype = _traced_run(lambda x, y, f: getattr(torch, op)(x) + y, x, y, f)
    assert dtype == "i64" and [int(g) for g in got] == (x + y).tolist()
    got, dtype = _traced_run(lambda x, y, f: getattr(torch, op)(f), x, y, f)
    assert dtype == "f32" and got == getattr(torch, op)(f).tolist()
    wide = torch.tensor(_WIDE_X)
    got, dtype = _traced_run(lambda x, y, f: getattr(torch, op)(x) + y, wide, torch.zeros_like(wide), torch.zeros(len(_WIDE_X)))
    assert dtype == "i64" and [int(g) for g in got] == _WIDE_X

    class Rounded(torch.nn.Module):
        def forward(self, x):
            return getattr(torch, op)(x) + 1

    _, kernels = compile_with_kernels(trace_module(Rounded(), (wide,)), ctx=Context.from_target((12, 0)), db=None)
    assert kernels


def test_a_call_has_the_type_of_the_value_its_subroutine_returns():
    """A sum over what a subroutine returns folds at that value's type: over integers it is an i64 sum, exact past 2**24,
    where a call of no known type had it an f32 one."""
    text = """
sub f(k in 0..4) -> p:
    i64 a = load A[k]
    p = a * 3
sub h(k in 0..4) -> s:
    f16 b = load B[k]
    s = exp(b)
for k in 0..4:
    x = call f[A](k)
    y = call h[B](k)
    total <- add(total, x) over k
    most <- maximum(most, y) over k
O[] = total
P[] = most
"""
    dtypes = {"A": I64, "B": F16, "O": I64, "P": F16}
    body = parse_body(text)
    types = value_dtypes(body)
    assert (types["total"], types["most"]) == (I64, F16)
    typed = str(explicit_conversions(body, dtypes, frozenset())).splitlines()
    assert "  i64 total <- add(total, x) over k" in typed, typed
    assert "  f16 most <- maximum(most, y) over k" in typed, typed
