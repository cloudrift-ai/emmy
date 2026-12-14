"""JIT-compile and execute LoopOp kernels via cppyy / Cling.

A ``LoopOp`` plus the runtime input shapes uniquely determine a C++
source string. We render that source by walking the body via each
``Statement``'s render, hand the result to ``cppyy.cppdef`` (Cling JIT-compiles
+ links it into the running process), then call the resulting function
with raw pointers to numpy arrays.

Module-level state:

- ``_PRELUDE_INSTALLED``: ``cppyy.cppdef(PRELUDE)`` is idempotent in
  effect but emits warnings on redefinition; we install the prelude
  once.
- ``_FN_CACHE``: keyed by the rendered C++ source string (which folds in
  the loop body + input/output shapes) so repeated calls with an identical
  kernel don't re-JIT. NOT keyed on ``id(loop)`` — object addresses are
  recycled by CPython, so a GC'd LoopOp's id can alias a later same-shape
  one and serve the wrong cached kernel.
- ``_FN_COUNTER``: monotonic id used to give every kernel a unique C
  symbol name; cppyy / Cling can't redefine a function once it's been
  compiled in the same process.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from emmy.compiler.ir.address import flat_accesses
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.loop.analysis import BodyAnalysis
from emmy.compiler.ir.loop.assembly import first_touch, stored_in_place
from emmy.compiler.ir.loop.render import RenderCtx, render_body
from emmy.compiler.ir.stmt import Body, Call, Loop, Statement, Write, written_out
from emmy.compiler.ir.types import explicit_conversions

if TYPE_CHECKING:
    from emmy.compiler.ir.loop.ir import LoopOp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# C++ source generation
# ---------------------------------------------------------------------------


_INTRINSICS_CPP: dict[str, str] = {
    "divide_rn_f32": "emmy_divide_rn_f32",
    "exp": "expf",
    "exp_fast": "expf",  # the host reference stays libm-accurate
    "rsqrt": "rsqrtf_",  # libm has no rsqrtf; PRELUDE provides one
    "sin": "sinf",
    "cos": "cosf",
    "tanh": "tanhf",
    "fabs": "fabsf",
    "fmax": "fmaxf",
    "fmin": "fminf",
    "pow": "powf",
    "sqrt": "sqrtf",
    "floor": "floorf",
    # A bound of an index or of a range: both operands are coordinates.
    "min": "std::min<int>",
    "max": "std::max<int>",
}


PRELUDE = """\
#include <cmath>
#include <algorithm>
#include <vector>
static inline float rsqrtf_(float x) { return 1.0f / sqrtf(x); }
static inline float emmy_divide_rn_f32(float x, float y) { return x / y; }
template <typename To, typename From>
static inline To emmy_bitcast(From value) {
    static_assert(sizeof(To) == sizeof(From), "emmy_bitcast requires equal widths");
    union { From from; To to; } bits;
    bits.from = value;
    return bits.to;
}
"""


def render_loopop_cpp(
    loop: LoopOp,
    fn_name: str,
    input_shapes: dict[str, tuple[int, ...]],
    output_shapes: dict[str, tuple[int, ...]],
) -> str:
    """Emit a complete ``extern "C" void <fn_name>(...)`` definition.

    Inputs become ``const float*`` params in ``loop.inputs`` order; outputs
    become trailing ``float*`` params in ``loop.outputs`` order.
    """
    output_names = tuple(loop.outputs)
    shapes: dict[str, tuple[int, ...]] = {**input_shapes, **output_shapes}
    ctx = RenderCtx(shapes=shapes, indent=1, intrinsics=_INTRINSICS_CPP)

    sig_parts = [f"const float* {n}" for n in loop.inputs]
    sig_parts.extend(f"float* {name}" for name in output_names)
    params_text = ", ".join(sig_parts)

    body, states = _with_states(loop.body)
    lines = []
    for name, extents in states.items():
        # One slot ahead of the first step holds the seed: the read one step back from the first step finds it.
        shapes[name], cell = extents, math.prod(extents[1:])
        lines.append(f"    std::vector<float> {name}__slots({cell + math.prod(extents)});")
        lines.append(f"    float* {name} = {name}__slots.data() + {cell};")
    # The reference computes every float in f32, so no operation is native at f16; every buffer is a float array.
    lines.extend(render_body(flat_accesses(explicit_conversions(body, {}, frozenset()), shapes), ctx))
    body_text = "\n".join(lines)
    return f'extern "C" void {fn_name}({params_text}) {{\n{body_text}\n}}\n'


def _with_states(body: Body) -> tuple[Body, dict[str, tuple[int, ...]]]:
    """``body``'s storing kernel (``stored_in_place``), with each state's seed stored at step ``-1`` ahead of the
    first statement that stores or reads the state, and each state's extents."""
    # A recurrence is named by its content once the body is written out, and its state by the recurrence.
    body = written_out(body)
    plain, seeds = stored_in_place(body)
    stmts: list[Statement] = list(plain)
    for name, seed in seeds.items():
        first = first_touch(stmts, name)
        at = tuple(Var(axis.name) for axis in seed.axes)
        fill: tuple[Statement, ...] = (Call(f"{name}__seed", seed, at), Write(name, (Literal(-1, "int"), *at), (f"{name}__seed",)))
        for axis in reversed(seed.axes):
            fill = (Loop(axis, fill),)
        # The normal form names the fill's statements its own way; the state's name keeps them apart from the body's.
        stmts[first:first] = (stmt.rename(lambda each, name=name: f"{each}__{name}") for stmt in written_out(Body(fill)))
    # A state's buffer has a slot for every step the kernel's loop runs, which may be more than the recurrence has,
    # and its cells as the seed has them: the seed is over the cells in the store's own order.
    shapes: dict[str, tuple[int, ...]] = {}
    for write, scope in BodyAnalysis.from_body(plain).writes:
        if write.output in seeds:
            # A state of one step is stored at ``0`` there, under no loop of its own.
            steps = next((int(axis.extent.as_static()) for axis in scope.enclosing if write.index[0] == Var(axis.name)), 1)
            shapes[write.output] = (steps, *(int(axis.extent.as_static()) for axis in seeds[write.output].axes))
    return Body(tuple(stmts)), shapes


# ---------------------------------------------------------------------------
# JIT compile + execute
# ---------------------------------------------------------------------------


_PRELUDE_INSTALLED = False
_FN_CACHE: dict[tuple, object] = {}
_FN_COUNTER = 0


def _ensure_prelude() -> None:
    global _PRELUDE_INSTALLED
    if _PRELUDE_INSTALLED:
        return
    import cppyy

    cppyy.cppdef(PRELUDE)
    _PRELUDE_INSTALLED = True


def execute_loop_op_cpp(
    loop: LoopOp,
    input_arrays: dict[str, np.ndarray],
    out_shapes: dict[str, tuple[int, ...]],
    initial: dict[str, np.ndarray] | None = None,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """JIT-compile ``loop`` to C++ if needed, then run it on ``input_arrays``.

    Returns one fresh array per output (a bare array for one output, a tuple
    for MIMO). ``input_arrays``
    is keyed by the ``Load.input`` strings; the ordered list comes from
    ``loop.inputs`` (matcher-populated when run from the pipeline;
    body-derived placeholders otherwise). An output in ``initial`` starts as a
    copy of that array instead of zeros — an output written in place.
    """
    import cppyy

    _ensure_prelude()

    bufs = tuple(loop.inputs)
    output_names = tuple(loop.outputs)
    input_shapes = {name: tuple(int(d) for d in input_arrays[name].shape) for name in bufs}
    # Key on the rendered source, NOT ``id(loop)``: a LoopOp plus its runtime
    # shapes uniquely determine the C++ string (see module docstring), and the
    # object address is unsafe — CPython reuses the id of a GC'd LoopOp, so a
    # later same-shape LoopOp (e.g. tanh after a freed negate) could collide on
    # ``id`` and be served the stale kernel. Render with a fixed placeholder
    # name so the key is stable across calls; the JIT'd symbol gets its unique
    # ``_FN_COUNTER`` name only on a miss.
    cache_key = render_loopop_cpp(loop, "loopop_kern", input_shapes, out_shapes)

    fn = _FN_CACHE.get(cache_key)
    if fn is None:
        global _FN_COUNTER
        _FN_COUNTER += 1
        fn_name = f"loopop_kern_{_FN_COUNTER}"
        src = render_loopop_cpp(loop, fn_name, input_shapes, out_shapes)
        logger.debug("JIT-compiling LoopOp kernel %s:\n%s", fn_name, src)
        cppyy.cppdef(src)
        fn = getattr(cppyy.gbl, fn_name)
        _FN_CACHE[cache_key] = fn

    initial = initial or {}
    outputs = tuple(
        np.array(initial[name], dtype=np.float32, copy=True) if name in initial else np.zeros(out_shapes[name], dtype=np.float32)
        for name in output_names
    )

    # cppyy accepts numpy arrays of matching dtype as ``const float*`` /
    # ``float*`` parameters via the buffer protocol. Ensure C-contiguous
    # float32 so the buffer matches the parameter type.
    coerced = [np.ascontiguousarray(input_arrays[n], dtype=np.float32) for n in bufs]
    fn(*coerced, *outputs)
    return outputs[0] if len(outputs) == 1 else outputs


__all__ = ["execute_loop_op_cpp", "render_loopop_cpp", "PRELUDE"]
