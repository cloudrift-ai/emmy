"""Generic integer elementwise typing and its host C++ rendering."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.dtype import F8E4M3, F32, U32
from emmy.compiler.graph import Node, Tensor
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.loop.render import RenderCtx
from emmy.compiler.ir.stmt import Statement, parse_body
from emmy.compiler.ir.types import explicit_conversions
from tests.compiler.helpers import render_typed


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


def test_a_whole_number_float_literal_keeps_its_float_spelling_in_the_normal_form():
    """The normal form inlines a float constant and spells its sum in affine form; a whole-number coefficient or offset
    is an integer only when every literal behind it was one, so ``code - eight`` with ``f32 eight = 8.0`` stays
    ``in0 - 8.0`` — a float operation over the u8 — and never ``in0 - 8``, which the stamp would type at the code's
    width and compute as 251 where torch computes -5.0."""
    from emmy.compiler.ir.stmt import normalize_body

    shifted = normalize_body(parse_body("u8 code = load C[0]\nf32 eight = 8.0\nv = subtract(code, eight)\nO[0] = v"))
    assert "v0 = in0 - 8.0" in str(shifted)
    scaled = normalize_body(parse_body("u8 code = load C[0]\nv = multiply(2.0, code)\nO[0] = v"))
    assert "v0 = 2.0 * in0" in str(scaled)
    doubled = normalize_body(parse_body("u8 code = load C[0]\nv = add(code, code)\nO[0] = v"))
    assert "v0 = 2 * in0" in str(doubled)
    # A sum that would spell no literal keeps one: ``code * 1.0`` squared is a float, never ``u8 v = in0 * in0``.
    collapsed = normalize_body(parse_body("u8 code = load C[0]\nv = multiply(code, 1.0)\nw = multiply(v, v)\nO[0] = w"))
    assert "v0 = 1.0 * in0\n" in str(collapsed) and "v1 = v0 * v0" in str(collapsed)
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
        ("v = bitwise_not(x)", ~_PAST_F32),
        ("v = c + x", _PAST_F32 + 1),
        ("v = c * 3 + x", _PAST_F32 + 3),
        ("v = where(c, 16777217, 2)", _PAST_F32),
        ("v = where(c, c, 9) + x", _PAST_F32 + 1),
        ("v = x * 9 + i", _PAST_F32 * 9 + 1),
        ("v = (i64)k + x", _PAST_F32 + 3),
        ("v = maximum(where(c, x, y), 0)", _PAST_F32),
        ("v = square(k) + x", _PAST_F32 + 9),
        ("v = x / y", float(np.float32(_PAST_F32) / np.float32(5))),
    ],
)
def test_an_operation_over_integers_holds_a_value_past_what_an_f32_holds(line, exact):
    """An operation whose operands are all whole numbers computes as integers at their type, so a value an f32 would
    round comes back exact. A true division is a float one, as torch's is: its operands are converted to f32 first."""
    value, typed = _computed(line)
    assert value == exact, (line, value, [str(s) for s in typed.iter()])
