"""A kernel written out computes what it computes as given, each typed as the compiler types a kernel.

Random elementwise kernels of mixed types: each is typed in full (``explicit_conversions``) as given and written out,
and the two run on the same made-up buffers, every statement rounded to the type it says. So a type the normal form
takes for a value is the type the compiler stamps on it: an f16 square computes at f32, integer algebra said to be
another integer at that width, and a branch an operation folds to keeps the conversion the operation said. A sum
folded into its affine form may round otherwise at f16 (about 1 in 2,000 such kernels); none of these seeds holds one.
"""

from __future__ import annotations

import math
import random
import zlib

import numpy as np
import pytest

from emmy.compiler.dtype import get
from emmy.compiler.ir.stmt import Assign, Let, Load, Loop, Select, Write, parse_body, written_out
from emmy.compiler.ir.types import explicit_conversions

#: The operations the kernels compute at f16 where every operand is one.
_NATIVE = frozenset({"add", "multiply", "exp", "subtract", "maximum", "minimum", "divide"})


def _kernel(seed: int, integers: bool, sums: bool) -> str:
    """A random elementwise kernel over a 4 x 4 grid: loads of each type, then a few values, each a choice, a `where`, a
    product, an `exp`, a conversion, a maximum or minimum, a quotient, a negation or a sum, some of them said to be a
    type; the last is stored."""
    r = random.Random(seed)
    types = ["f16", "f16", "f32", "i32", "u8"] if integers else ["f16", "f16", "f32"]
    lines, values, count = ["for i in 0..4:", "  for j in 0..4:"], [], 0

    def new() -> str:
        nonlocal count
        count += 1
        return f"v{count}"

    def add(line: str) -> None:
        lines.append(f"    {line}")

    for buffer in range(r.choice([1, 2, 2, 3])):
        dtype, name = r.choice(types), new()
        add(f"{dtype} {name} = load B{buffer}{dtype}[i, j]")
        values.append(name)
    for _ in range(r.choice([2, 3, 4, 5])):
        kind, name = r.random(), new()
        any_value = lambda: r.choice(values[-3:] if r.random() < 0.6 else values)  # noqa: E731
        said = r.choice(["", "", "", "f16 ", "f32 "] + (["i32 "] if integers else []))
        literal = r.choice(["0.0", "1.0", "0.5", "2.0", "3.0", "0.1", "1.7", "-inf", "inf"] if r.random() < 0.8 else ["1", "2", "3"])
        finite = literal.replace("-inf", "0.3").replace("inf", "0.7")
        if kind < 0.28:
            bound = new()
            add(f"let {r.choice(['f32 ', 'f32 ', 'f16 '])}{bound} = {literal if '.' in literal or 'inf' in literal else literal + '.0'}")
            one, two = (bound, any_value()) if r.random() < 0.7 else (any_value(), any_value())
            if r.random() < 0.5:
                one, two = two, one
            test = r.choice(["i < j", "i == 1", "j <= 2", "i + j < 4", "i < 9", "i / 2 == j"])
            lines.extend([f"    {name} = select:", f"      {one} when {test}", f"      {two} when true"])
        elif kind < 0.4:
            test = new()
            add(f"let {test} = {r.choice(['i < j', 'i == 1', 'j <= 2'])}")
            add(f"{said}{name} = where({test}, {r.choice([literal, any_value()])}, {any_value()})")
        elif kind < 0.55:
            add(f"{said}{name} = {any_value()} * {r.choice([any_value(), any_value(), finite])}")
        elif kind < 0.65:
            add(f"{said}{name} = exp({any_value()})")
        elif kind < 0.75:
            add(f"{r.choice(['f16', 'f32', 'f16', 'f32'] + (['i32'] if integers else []))} {name} = {any_value()}")
        elif kind < 0.82:
            add(f"{said}{name} = {r.choice(['maximum', 'minimum'])}({any_value()}, {r.choice([any_value(), literal])})")
        elif kind < 0.9:
            add(f"{said}{name} = {any_value()} / {r.choice([any_value(), '2.0', '3.0', '3'])}")
        elif kind < 0.94:
            add(f"{said}{name} = -{any_value()}")
        elif sums:
            add(f"{said}{name} = {any_value()} {r.choice('+-')} {r.choice([any_value(), any_value(), finite])}")
        else:
            add(f"{said}{name} = relu({any_value()})")
        values.append(name)
    add(f"O[i, j] = {values[-1]}")
    return "\n".join(lines) + "\n"


class _Undefined(Exception):
    """A float converted to an integer that does not hold it: the card's answer is any."""


def _rounded(dtype, value):
    """``value`` held at ``dtype``: a float rounded to its bits, an integer truncated, a byte wrapped."""
    name = dtype.name if dtype is not None else "f32"
    with np.errstate(all="ignore"):
        if name == "bool":
            return bool(value)
        if name in ("i32", "u8"):
            if not abs(float(value)) < 2**31:
                raise _Undefined
            whole = math.trunc(float(value))
            return np.int64(whole & 255 if name == "u8" else whole)
        return np.float64(np.float16(value) if name == "f16" else np.float32(value))


def _cell(buffer: str, place: tuple[int, ...], dtype) -> object:
    """A made-up value of ``buffer`` at ``place``, the same in every run."""
    hashed = zlib.crc32(repr((buffer, place)).encode())
    if dtype.name == "u8":
        return np.int64(hashed % 256)
    if dtype.name == "i32":
        return np.int64(hashed % 41 - 20)
    return _rounded(dtype, (hashed % 4001 - 2000) / 300)


def _run(body, env: dict, out: dict) -> None:
    """Run the typed ``body``, its loops over their whole axes, into ``out``."""
    for stmt in body:
        if isinstance(stmt, Loop):
            for at in range(int(stmt.axis.extent.as_static())):
                _run(stmt.body, {**env, stmt.axis.name: np.int64(at)}, out)
            continue
        with np.errstate(all="ignore"):
            if isinstance(stmt, Load):
                env[stmt.name] = _cell(stmt.input, tuple(int(e.eval(env)) for e in stmt.index), stmt.dtype)
            elif isinstance(stmt, (Assign, Let)):
                env[stmt.name] = _rounded(stmt.dtype, stmt.value.eval(env)) if stmt.dtype is not None else stmt.value.eval(env)
            elif isinstance(stmt, Select):
                env[stmt.name] = next(env[branch.value] for branch in stmt.branches if branch.select.eval(env))
            elif isinstance(stmt, Write):
                out[stmt.output, tuple(int(e.eval(env)) for e in stmt.index)] = float(env[stmt.values[0]])


def _stored(text: str) -> tuple[dict, bool]:
    """What ``text`` stores, typed in full and run, and whether a value of more than one operation computes at f16:
    the sum it is may be added in another order than the given kernel's, which rounds otherwise at f16."""
    typed = explicit_conversions(parse_body(text), {"O": get("f32")}, _NATIVE)
    out: dict = {}
    _run(typed, {}, out)
    operations = lambda value: sum(term.operation is not None for term in value.subterms())  # noqa: E731
    folded = any(isinstance(s, Assign) and s.dtype.name == "f16" and operations(s.value) > 1 for s in typed.iter())
    return out, folded


@pytest.mark.parametrize(("integers", "sums"), [(True, True), (False, True), (True, False), (False, False)])
def test_written_out_computes_at_the_types_the_compiler_stamps(integers: bool, sums: bool) -> None:
    for seed in range(250):
        text = _kernel(seed, integers, sums)
        try:
            given, _ = _stored(text)
        except _Undefined:
            continue
        form, folded = _stored(str(written_out(parse_body(text))))
        assert given.keys() == form.keys(), text
        within = 2e-3 if folded else 3e-6
        for cell, value in given.items():
            if math.isfinite(value):
                assert abs(value - form[cell]) <= within * max(abs(value), abs(form[cell]), 1e-3), (text, cell, value, form[cell])
