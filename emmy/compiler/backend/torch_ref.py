"""Execute a frontend Graph with real PyTorch — the eager / torch.compile
reference for ``emmy run --ir``.

Each frontend / tensor-IR op is mapped to the equivalent torch op (the numpy
``forward()`` has a torch twin), so a provenance-recovered frontend program can be
accuracy-checked and timed against torch — including torch.compile fusion — not
just numpy. ``IndexMapOp`` (the post-decomposition layout primitive — broadcast,
transpose/reshape/slice/cat, RoPE rotate) is supported as a vectorized
gather over coordinate grids, so HF norms/RoPE (which trace to primitive
sequences, not fused aten ops) are torch-comparable. ``GatherOp`` supports both
element selection and table lookup, including packed NVFP4 decode tables;
``ScatterOp`` is its mirror, written into a copy of the destination.

The module holds no generator expression: ``torch.compile`` traces this code, and on torch 2.14, the last wheel with
sm_70 kernels, Dynamo refused one in a CUDA twin ("Attempt to trace generator"), so a V100 record had no
``torch.compile`` time. A list comprehension traces.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from emmy.compiler.graph import Graph

# Frontend / tensor ops with a torch twin. Everything else makes a graph
# non-runnable as a torch ref.
SUPPORTED = frozenset(
    {
        "TransposeOp",
        "ReshapeOp",
        "SliceOp",
        "CatOp",
        "UnsqueezeOp",
        "LinearOp",
        "Conv1dOp",
        "Conv2dOp",
        "ConvTranspose1dOp",
        "MatmulOp",
        "SdpaOp",
        "MeanOp",
        "RmsNormOp",
        "LayerNormOp",
        "SoftmaxOp",
        "ElementwiseOp",
        "ReduceOp",
        "ScanOp",
        "RangeOp",
        "IndexMapOp",
        "GatherOp",
        "ScatterOp",
    }
)


def torch_dtype(dtype) -> torch.dtype | None:
    """Graph ``DataType`` token → torch dtype, ``None`` for unknown tokens.

    The graph tokens (``f16`` / ``bf16`` / …) are not torch attribute names,
    and ``DataType.np`` can't be used either (bf16's numpy carrier is uint16) —
    map explicitly."""
    import torch  # noqa: PLC0415

    return {
        "f32": torch.float32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        # Graph FP8 tensors carry the exact checkpoint / encode bit pattern as
        # uint8.  Only the explicit ``from_f8*`` op decodes those bits to a
        # numeric torch float8 value.
        "f8e4m3": torch.uint8,
        "f8e5m2": torch.uint8,
        "f4e2m1x2": torch.uint8,
        "bool": torch.bool,
        "u8": torch.uint8,
        "i16": torch.int16,
        "i32": torch.int32,
        "i64": torch.int64,
        "u16": torch.uint16,
        "u32": torch.uint32,
        "u64": torch.uint64,
    }.get(str(dtype))


#: The torch float8 dtype whose bits each graph FP8 format carries.
_FLOAT8 = {"f8e4m3": "float8_e4m3fn", "f8e5m2": "float8_e5m2"}


def _float8_bits(value, float8):
    """``value`` as the bits of ``float8`` when it is a float; bits already (an input, a ``to_f8*``, a moved cache) as
    they are."""
    import torch  # noqa: PLC0415

    return value.to(float8).view(torch.uint8) if torch.is_tensor(value) and value.is_floating_point() else value


def _float8_values(moved, float8s):
    """``moved``, a callable that moves cells, over the values of the inputs whose bits ``float8s`` names a float8 for."""
    import torch  # noqa: PLC0415

    return lambda ins: moved(
        [x if f8 is None else x.contiguous().view(getattr(torch, f8)).to(torch.float32) for x, f8 in zip(ins, float8s, strict=True)]
    )


def is_runnable(graph: Graph) -> bool:
    """True if every compute op in ``graph`` has a torch mapping."""
    from emmy.compiler.provenance import is_boundary  # noqa: PLC0415

    for node in graph.nodes.values():
        if is_boundary(node.op):
            continue
        if type(node.op).__name__ not in SUPPORTED:
            return False
        if type(node.op).__name__ == "ElementwiseOp":
            try:
                _elementwise_callable(node.op.op.name)
            except NotImplementedError:
                return False
        if type(node.op).__name__ == "ScanOp" and node.op.op.name != "add":
            return False
    return True


def _build_elementwise_table(validate: bool = True) -> dict[str, Callable]:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    def to_f8(bits_dtype):
        # The Graph dtype is a uint8 bits carrier.  A numeric cast to uint8
        # would truncate the quantized values; cast to torch float8 first, then
        # reinterpret that one-byte storage as uint8.
        return lambda a: a[0].to(bits_dtype).view(torch.uint8)

    def from_f8(bits_dtype):
        # Reverse the exact storage reinterpretation before widening.  This is
        # deliberately not ``bits.to(float)``: that would convert codes such as
        # 0x38 to 56 instead of decoding the FP8 value 1.0.
        return lambda a: a[0].contiguous().view(bits_dtype).to(torch.float32)

    def to_f4(a):
        x = a[0]
        if validate:
            torch._assert_async(~torch.isnan(x).any(), "e2m1 cannot represent NaN")
        magnitude = x.abs()
        code = torch.zeros_like(x, dtype=torch.uint8)
        # Midpoints alternate between a lower even code and an upper even code.
        # Counting crossed boundaries implements round-to-nearest-even and saturation.
        for i, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
            crossed = magnitude >= midpoint if i % 2 else magnitude > midpoint
            code = code + crossed.to(torch.uint8)
        return code | (torch.signbit(x).to(torch.uint8) << 3)

    def from_f4(a):
        from emmy.compiler.dtype import F4_VALUES  # noqa: PLC0415

        codes = a[0].long()
        if validate:
            torch._assert_async(((codes >= 0) & (codes < 16)).all(), "e2m1 codes must be in [0, 16)")
        return torch.tensor(F4_VALUES, dtype=torch.float32, device=codes.device)[codes]

    return {
        "add": lambda a: a[0] + a[1],
        "subtract": lambda a: a[0] - a[1],
        "multiply": lambda a: a[0] * a[1],
        "divide": lambda a: a[0] / a[1],
        "divide_rn_f32": lambda a: a[0].float() / a[1].float(),
        "floor_divide": lambda a: torch.floor_divide(a[0], a[1]),
        "trunc_divide": lambda a: torch.div(a[0], a[1], rounding_mode="trunc"),
        "remainder": lambda a: torch.remainder(a[0], a[1]),
        "fmod": lambda a: torch.fmod(a[0], a[1]),
        "left_shift": lambda a: torch.bitwise_left_shift(a[0], a[1]),
        "right_shift": lambda a: torch.bitwise_right_shift(a[0], a[1]),
        "bitwise_and": lambda a: torch.bitwise_and(a[0], a[1]),
        "bitwise_or": lambda a: torch.bitwise_or(a[0], a[1]),
        "bitwise_xor": lambda a: torch.bitwise_xor(a[0], a[1]),
        "pow": lambda a: a[0] ** a[1],
        "maximum": lambda a: torch.maximum(a[0], a[1]),
        "minimum": lambda a: torch.minimum(a[0], a[1]),
        "equal": lambda a: a[0] == a[1],
        "not_equal": lambda a: a[0] != a[1],
        "greater": lambda a: a[0] > a[1],
        "greater_equal": lambda a: a[0] >= a[1],
        "less": lambda a: a[0] < a[1],
        "less_equal": lambda a: a[0] <= a[1],
        "where": lambda a: torch.where(a[0], a[1], a[2]),
        "negative": lambda a: -a[0],
        "abs": lambda a: torch.abs(a[0]),
        "reciprocal": lambda a: torch.reciprocal(a[0]),
        "square": lambda a: torch.square(a[0]),
        "sqrt": lambda a: torch.sqrt(a[0]),
        "rsqrt": lambda a: torch.rsqrt(a[0]),
        "exp": lambda a: torch.exp(a[0]),
        "log": lambda a: torch.log(a[0]),
        "floor": lambda a: torch.floor(a[0]),
        "ceil": lambda a: torch.ceil(a[0]),
        "trunc": lambda a: torch.trunc(a[0]),
        "sin": lambda a: torch.sin(a[0]),
        "cos": lambda a: torch.cos(a[0]),
        "tanh": lambda a: torch.tanh(a[0]),
        "sigmoid": lambda a: torch.sigmoid(a[0]),
        "silu": lambda a: F.silu(a[0]),
        "softplus": lambda a: F.softplus(a[0]),
        "relu": lambda a: F.relu(a[0]),
        "erf": lambda a: torch.erf(a[0]),
        "gelu": lambda a: F.gelu(a[0]),
        "gelu_tanh": lambda a: F.gelu(a[0], approximate="tanh"),
        "to_f8e4m3": to_f8(torch.float8_e4m3fn),
        "to_f8e5m2": to_f8(torch.float8_e5m2),
        "from_f8e4m3": from_f8(torch.float8_e4m3fn),
        "from_f8e5m2": from_f8(torch.float8_e5m2),
        "to_f4e2m1": to_f4,
        "from_f4e2m1": from_f4,
        "copy": lambda a: a[0],
    }


# Module-level table — built once on first import (when torch is loaded). The
# per-name lookup happens at ``build_callable`` time, not inside the traced ``fn``,
# so ``torch.compile`` doesn't re-trace per distinct elementwise op (the previous
# in-trace ``if fn not in table`` was the dominant recompile trigger).
# One table per ``validate`` setting, built on first use.
_ELEMENTWISE_TABLES: dict[bool, dict[str, Callable]] = {}


def _elementwise_callable(fn: str, validate: bool = True) -> Callable:
    """The torch callable of elementwise ``fn``. ``validate`` keeps the input checks a reference states (an
    e2m1 encode of a NaN, a decode of a code outside [0, 16)) as ``torch._assert_async``; without it the
    callable computes the op alone, as a compiled kernel does."""
    table = _ELEMENTWISE_TABLES.get(validate)
    if table is None:
        table = _ELEMENTWISE_TABLES[validate] = _build_elementwise_table(validate)
    op = table.get(fn)
    if op is None:
        raise NotImplementedError(f"torch_ref: elementwise {fn!r} unmapped")
    return op


def _elementwise(fn: str, ins: list):
    """Back-compat shim — used by ``_eval`` for one-shot evaluation paths that
    don't go through ``build_callable``'s pre-resolution."""
    return _elementwise_callable(fn)(ins)


def _shape_ints(shape, sym_env: dict[str, int]) -> tuple[int, ...]:
    """Resolve a (possibly symbolic) ``Dim`` shape to concrete ints. Symbolic
    dims eval over ``sym_env`` — the name → runtime-extent map read off the
    supplied input tensors in :func:`build_callable`."""
    return tuple([d.as_static() if d.is_static else int(d.expression.eval(sym_env)) for d in shape])


def _eval(node, ins: list, sym_env: dict[str, int] | None = None, device=None):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    sym_env = sym_env or {}
    op = node.op
    name = type(op).__name__
    if name == "ElementwiseOp":
        return _elementwise(op.op.name, ins)
    if name == "RangeOp":
        stop = op.stop if op.length is None else _shape_ints((op.length,), sym_env)[0]
        return torch.arange(op.start, stop, op.step, dtype=torch_dtype(op.dtype), device=device)
    if name == "GatherOp":
        data, indices = ins[0], ins[1].long()
        axis = op.axis % data.ndim
        indices = torch.where(indices < 0, indices + data.shape[axis], indices)
        if data.ndim == indices.ndim and all([indices.shape[k] == data.shape[k] for k in range(data.ndim) if k != axis]):
            return torch.gather(data, axis, indices)
        shape = (*data.shape[:axis], *indices.shape, *data.shape[axis + 1 :])
        return torch.index_select(data, axis, indices.reshape(-1)).reshape(shape)
    if name == "ScatterOp":
        # Written into a copy of the destination with one spare cell along ``axis``: an index equal to the
        # extent lands there and is dropped with it, so it writes nothing.
        dest, indices, values = ins[0], ins[1].long(), ins[2].to(ins[0].dtype)
        axis = op.axis % dest.ndim
        extent = dest.shape[axis]
        indices = torch.where(indices < 0, indices + extent, indices)
        spare = list(dest.shape)
        spare[axis] = 1
        padded = torch.cat((dest, dest.new_zeros(spare)), dim=axis)
        if indices.ndim == dest.ndim:
            padded = padded.scatter(axis, indices, values.expand(indices.shape))
        else:
            rows = indices.reshape(-1)
            filled = values.expand(*dest.shape[:axis], *indices.shape, *dest.shape[axis + 1 :])
            padded = padded.index_copy(axis, rows, filled.reshape(*dest.shape[:axis], rows.numel(), *dest.shape[axis + 1 :]))
        return padded.narrow(axis, 0, extent)
    if name == "ReduceOp":
        x, ax, fn = ins[0], op.axis, op.op.name
        if (inside := op.inside(tuple(x.shape))) is not None:
            x = torch.where(torch.as_tensor(inside, device=x.device), x, torch.full_like(x, op.identity))
        if fn == "add":
            return x.sum(dim=ax, keepdim=True)
        if fn == "multiply":
            return x.prod(dim=ax, keepdim=True)
        if fn == "maximum":
            return x.amax(dim=ax, keepdim=True)
        if fn == "minimum":
            return x.amin(dim=ax, keepdim=True)
        raise NotImplementedError(f"torch_ref: reduce {fn!r} unmapped")
    if name == "ScanOp":
        fn = op.op.name
        if fn == "add":
            return torch.cumsum(ins[0], dim=op.axis)
        raise NotImplementedError(f"torch_ref: scan {fn!r} unmapped")
    if name == "LinearOp":
        return F.linear(ins[0], ins[1], ins[2] if op.has_bias else None)
    if name == "Conv1dOp":
        return F.conv1d(
            ins[0],
            ins[1],
            ins[2] if len(ins) > 2 else None,
            stride=op.stride,
            padding=op.padding,
            dilation=op.dilation,
            groups=op.groups,
        )
    if name == "Conv2dOp":
        return F.conv2d(ins[0], ins[1], ins[2] if len(ins) > 2 else None, stride=op.stride, padding=op.padding, dilation=op.dilation)
    if name == "ConvTranspose1dOp":
        return F.conv_transpose1d(
            ins[0], ins[1], ins[2] if len(ins) > 2 else None, stride=op.stride, padding=op.padding, output_padding=op.output_padding
        )
    if name == "MatmulOp":
        dtype = torch.promote_types(torch.promote_types(ins[0].dtype, ins[1].dtype), torch_dtype(node.output.dtype))
        out = ins[0].to(dtype) @ ins[1].to(dtype)
        return out + ins[2] if op.has_bias else out
    if name == "SdpaOp":
        q, k, v = ins[0], ins[1], ins[2]
        gqa = q.dim() >= 3 and q.shape[-3] != k.shape[-3]
        kwargs = {"is_causal": op.is_causal}
        scale = getattr(op, "scale", None)  # pre-scale-field IR dumps lack the attr
        if op.sliding_window is not None:
            # F.sdpa has no window arg — build the banded (∧ causal) additive mask;
            # attn_mask and is_causal are mutually exclusive in torch.
            s_q, s_k = q.shape[-2], k.shape[-2]
            keep = torch.ones((s_q, s_k), dtype=torch.bool, device=q.device)
            if op.is_causal:
                keep = keep.tril_(0)
            keep &= torch.ones((s_q, s_k), dtype=torch.bool, device=q.device).triu_(-(op.sliding_window - 1))
            bias = torch.zeros((s_q, s_k), dtype=q.dtype, device=q.device).masked_fill_(~keep, float("-inf"))
            kwargs = {"attn_mask": bias}
        if scale is not None:
            kwargs["scale"] = scale
        try:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=gqa, **kwargs)
        except TypeError:  # older torch without enable_gqa
            if gqa:
                rep = q.shape[-3] // k.shape[-3]
                k, v = k.repeat_interleave(rep, dim=-3), v.repeat_interleave(rep, dim=-3)
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
    if name == "MeanOp":
        return ins[0].mean(dim=op.axis, keepdim=True)
    if name == "RmsNormOp":
        x, w = ins[0], ins[1]
        try:
            return F.rms_norm(x, (x.shape[-1],), w, op.eps)
        except (AttributeError, RuntimeError):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + op.eps) * w
    if name == "LayerNormOp":
        x = ins[0]
        w = ins[1] if len(ins) > 1 else None
        b = ins[2] if len(ins) > 2 else None
        return F.layer_norm(x, (x.shape[-1],), w, b, op.eps)
    if name == "SoftmaxOp":
        return torch.softmax(ins[0], dim=op.axis)
    if name == "TransposeOp":
        if len(op.axes) == 2:
            return ins[0].transpose(op.axes[0], op.axes[1])
        return ins[0].permute(*op.axes)
    if name == "ReshapeOp":
        return ins[0].reshape(_shape_ints(node.output.shape, sym_env))
    if name == "UnsqueezeOp":
        return ins[0].unsqueeze(op.dim)
    if name == "SliceOp":
        t = ins[0]
        if op.dim is not None:
            dim, start = op.dim, op.start or 0
            if start < 0:
                start += t.shape[dim]
            extent = op.shape[dim]
            end = start + int(extent) if isinstance(extent, int) else t.shape[dim]
        else:  # legacy constant-input convention (pre-field IR dumps)
            dim = int(ins[1]) if len(ins) > 1 else 0
            start = int(ins[2]) if len(ins) > 2 else 0
            end = int(ins[3]) if len(ins) > 3 else t.shape[dim]
        idx = [slice(None)] * t.dim()
        idx[dim] = slice(start, end)
        return t[tuple(idx)]
    if name == "CatOp":
        tensors = [i for i in ins if isinstance(i, torch.Tensor)]
        dim = next(iter([int(i) for i in ins if not isinstance(i, torch.Tensor)]), -1)
        return torch.cat(tensors, dim=dim)
    if name == "IndexMapOp":
        return _index_map(op, ins, sym_env, device)
    raise NotImplementedError(f"torch_ref: op {name!r} unmapped")


def _idx_expression(e, env: dict):
    """Evaluate a coord/select ``Expression`` over the output-coordinate grids.

    Mirrors ``Expression.eval`` but with torch-/CUDA-safe boolean ops (``Expression.eval``
    routes ``&&``/``||`` through ``np.logical_and``, which can't take a CUDA
    tensor). Falls back to ``Expression.eval`` for leaf node types that don't appear
    in coord maps."""
    import torch  # noqa: PLC0415

    cls = type(e).__name__
    if cls == "Var":
        return env[e.name]
    if cls == "Literal":
        return e.value
    if cls == "TernaryExpression":
        cond = _idx_expression(e.cond, env)
        if_true = _idx_expression(e.if_true, env)
        if_false = _idx_expression(e.if_false, env)
        if not torch.is_tensor(cond):
            return if_true if cond else if_false
        return torch.where(cond, if_true, if_false)
    if cls == "BinaryExpression":
        lo, ro = _idx_expression(e.left, env), _idx_expression(e.right, env)
        op = e.op
        ops = {
            "+": lambda a, b: a + b,
            "-": lambda a, b: a - b,
            "*": lambda a, b: a * b,
            "/": lambda a, b: a // b,
            "//": lambda a, b: a // b,
            "%": lambda a, b: a % b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "==": lambda a, b: a == b,
            "!=": lambda a, b: a != b,
            "&&": lambda a, b: a & b,
            "&": lambda a, b: a & b,
            "||": lambda a, b: a | b,
            "|": lambda a, b: a | b,
            "^": lambda a, b: a ^ b,
        }
        if op in ops:
            return ops[op](lo, ro)
    return e.eval(env)


def _index_map(op, ins: list, sym_env: dict[str, int] | None = None, device=None):
    """Run an ``IndexMapOp`` as a vectorized gather over output coordinates.

    For every output cell, the first source whose ``select`` predicate holds
    supplies the value, read from that source at ``coord_map`` (each entry an
    affine ``Expression`` over the output coords). Single-source / ``select=None`` is
    the common case (broadcast, transpose, reshape, slice).

    A coordinate is held over the output axes it reads alone and broadcasts over the others. Held over the whole
    output, the key heads of a cache repeated for its query heads took eight bytes a cell and coordinate for a result
    of two."""
    import torch  # noqa: PLC0415

    from emmy.compiler.ir.expression import PLACEHOLDER_PREFIX  # noqa: PLC0415

    out_shape = _shape_ints(op.out_shape, sym_env or {})
    if len(op.sources) == 1 and op.sources[0].select is None:
        source = op.sources[0]
        tensor = ins[source.input_idx]
        if torch.is_tensor(tensor):
            # View ops, never ``as_strided``: torch.compile lays a computed tensor out as it chooses, and strides
            # read off the eager tensor then address the wrong elements of its buffer.
            axes = {f"{PLACEHOLDER_PREFIX}{i}": i for i in range(len(out_shape))}
            index, mapped = [], []
            for i, coord in enumerate(source.coord_map):
                if tensor.shape[i] == 1 or (type(coord).__name__ == "Literal" and coord.value == 0):
                    index.append(0)
                    continue
                axis = axes.get(getattr(coord, "name", None))
                if axis is None or tensor.shape[i] != out_shape[axis] or axis in mapped:
                    break
                index.append(slice(None))
                mapped.append(axis)
            else:
                view = tensor[tuple(index)].permute(tuple(sorted(range(len(mapped)), key=mapped.__getitem__)))
                return view[tuple([slice(None) if axis in mapped else None for axis in range(len(out_shape))])].expand(out_shape)
    # device / dtype from the first tensor-valued source (a source can be a
    # scalar constant — stored as a python float).
    base = next(iter([ins[s.input_idx] for s in op.sources if torch.is_tensor(ins[s.input_idx])]), None)
    # No tensor-valued source (every source is a scalar constant) → fall back to the device the
    # RUN is on, threaded down from ``build_callable``. Guessing from CUDA availability can put an
    # all-constant map on the GPU while the graph's own inputs sit on the CPU.
    dev = base.device if base is not None else (device or torch.device("cpu"))
    dtype = base.dtype if base is not None else torch.float32
    # Coord / select expressions may reference symbolic extents (e.g. ``coord < seq_len``)
    # besides the output-coordinate placeholders — resolve both from one env.
    env: dict = dict(sym_env or {})
    single = [1] * len(out_shape)
    for i, d in enumerate(out_shape):
        env[f"{PLACEHOLDER_PREFIX}{i}"] = torch.arange(d, device=dev, dtype=torch.long).reshape([*single[:i], d, *single[i + 1 :]])

    result = torch.zeros(single, dtype=dtype, device=dev)
    filled = torch.zeros(single, dtype=torch.bool, device=dev)
    for src in op.sources:
        s = ins[src.input_idx]
        if not torch.is_tensor(s):  # scalar constant source → broadcast it
            gathered = torch.full(single, float(s), dtype=dtype, device=dev)
        else:
            idx = []
            for i, c in enumerate(src.coord_map):
                if i < s.dim() and s.shape[i] == 1:  # size-1 source dim → index 0 (mirror loop lowering)
                    idx.append(torch.zeros(single, dtype=torch.long, device=dev))
                else:
                    v = _idx_expression(c, env)
                    v = v if torch.is_tensor(v) else torch.full(single, int(v), dtype=torch.long, device=dev)
                    # Clamp: the gather runs on every cell, but a source's coord_map
                    # may go out of range where its select is false (those values are
                    # discarded by ``take`` below). Clamp so the gather never OOBs.
                    idx.append(v.long().clamp(0, s.shape[i] - 1))
            gathered = s[tuple(idx)]
        if len(op.sources) == 1 and src.select is None:
            return gathered.expand(out_shape)
        sv = True if src.select is None else _idx_expression(src.select, env)
        sel = sv.bool() if torch.is_tensor(sv) else torch.full(single, bool(sv), device=dev)
        take = sel & ~filled
        result = torch.where(take, gathered, result)
        filled = filled | take
    return result.expand(out_shape)


def build_callable(
    graph: Graph, input_tensors: dict[str, torch.Tensor], *, compute_dtype=None, validate: bool = True
) -> tuple[Callable, list]:
    """Build a torch callable for ``graph`` plus its positional input list.

    ``compute_dtype`` (e.g. ``torch.float64``) evaluates every floating tensor of the graph in that dtype
    instead of its declared one: the high-precision evaluation a correctness check measures both the
    compiled program and the low-precision reference against.

    ``validate=False`` leaves out the input checks the reference states (``to_f4e2m1`` asserting no NaN,
    ``from_f4e2m1`` asserting codes in [0, 16)). A check is a global reduction plus a device assert that the
    compiled program does not run, so a timed eager or ``torch.compile`` reference built with it does more work
    than the kernel it is compared with: ``torch.compile`` cannot fuse the encode into its matmul epilogue and
    runs it as a one-block reduction instead. The correctness reference keeps the checks (the default).

    The returned ``fn(*tensors)`` runs the frontend ops in topological order and
    returns a tensor for a single-output graph or a tuple following
    ``graph.outputs`` order for a multi-output graph; the input list is the
    ``tensors`` to call it with (drawn from ``input_tensors`` in boundary topo order). Scalar
    constants are read inline from the graph (so ``fn`` is a pure function of
    its tensor inputs and ``torch.compile`` can trace it).

    Per-node op callables are resolved **at build time** (not inside ``fn``) so
    ``torch.compile`` sees a stable call sequence — dispatching on the op kind
    inside the traced function used to trigger a dynamo recompile per distinct
    op (``add`` vs ``multiply`` vs …), hitting the recompile limit on big
    graphs."""
    import torch  # noqa: PLC0415

    from emmy.compiler.ir.expression import Var  # noqa: PLC0415
    from emmy.compiler.provenance import is_boundary  # noqa: PLC0415

    order = graph.topological_order()
    tensor_ids = [nid for nid in order if is_boundary(graph.nodes[nid].op) and getattr(graph.nodes[nid].op, "value", None) is None]
    # Bind every symbolic axis name to its concrete extent, read off the
    # supplied tensors (same convention as the CUDA launch). Baked into the
    # per-node callables — ``fn`` stays shape-specialised to these tensors,
    # which is what the bench wants (one concrete size per timed call).
    sym_env: dict[str, int] = {}
    for nid in tensor_ids:
        t = input_tensors[nid]
        for i, d in enumerate(graph.nodes[nid].output.shape):
            if isinstance(getattr(d, "expression", None), Var):
                sym_env.setdefault(d.expression.name, int(t.shape[i]))
    scalars = {
        nid: float(graph.nodes[nid].op.value)
        for nid in order
        if is_boundary(graph.nodes[nid].op) and getattr(graph.nodes[nid].op, "value", None) is not None
    }
    # Pre-resolve a flat list of (nid, op_callable, input_ids, out_dtype).
    # ElementwiseOps get the table lookup once here (the main recompile source);
    # other op kinds wrap ``_eval`` with the node bound so the traced ``fn``
    # invokes a uniform ``op(ins) -> tensor`` callable per step without per-call
    # string dispatch. ``out_dtype`` is the node's declared output dtype: the
    # trace folds HF's explicit casts (e.g. the fp32 RMSNorm body casting back
    # to fp16) into the declared dtype, and the CUDA backend honors it via typed
    # buffers — the torch ref must cast too, or torch's promotion silently runs
    # everything downstream of a mixed-dtype op at fp32.
    # One device for the whole reference run. Every step that invents a tensor (a range or an
    # all-constant index map) uses the device of the graph's inputs, or CPU when there are none.
    run_device = next(iter([tensor.device for tensor in input_tensors.values() if torch.is_tensor(tensor)]), torch.device("cpu"))
    compute_steps: list[tuple[str, Callable, list[str], torch.dtype | None]] = []
    for nid in order:
        node = graph.nodes[nid]
        if is_boundary(node.op):
            continue
        if type(node.op).__name__ == "ElementwiseOp":
            op_callable = _elementwise_callable(node.op.op.name, validate)
        else:
            op_callable = (lambda n, d: lambda ins: _eval(n, ins, sym_env, d))(node, run_device)
        out_dtype = torch_dtype(node.output.dtype)
        if compute_dtype is not None and out_dtype is not None and out_dtype.is_floating_point:
            out_dtype = compute_dtype
        if (float8 := _FLOAT8.get(str(node.output.dtype))) is not None:
            # A float value a node declares at an FP8 format (a copy the trace typed ``float8_e4m3fn``) is encoded,
            # as ``to_f8*`` encodes it: the cast to the uint8 carrier below would truncate the number instead.
            op_callable = (lambda inner, f8: lambda ins: _float8_bits(inner(ins), f8))(op_callable, getattr(torch, float8))
        elif type(node.op).__name__ == "IndexMapOp" and out_dtype is not None and out_dtype.is_floating_point:
            # The other way: a copy typed at a wider float reads the values of FP8 cells. The cast below would read each
            # code as a whole number.
            float8s = [_FLOAT8.get(str(graph.buffer(i).dtype)) for i in node.inputs]
            if any(float8s):
                op_callable = _float8_values(op_callable, float8s)
        compute_steps.append((nid, op_callable, list(node.inputs), out_dtype))
    out_ids = tuple(graph.outputs)
    # What each step reads for the last time, dropped after it as eager code lets go of a local: a program's results
    # together can be many times the memory any one step needs.
    last_use = {i: nid for nid, _, in_ids, _ in compute_steps for i in [nid, *in_ids] if i not in out_ids}
    spent: dict[str, list[str]] = {}
    for i, nid in last_use.items():
        spent.setdefault(nid, []).append(i)
    tensors = [input_tensors[i] for i in tensor_ids]
    if compute_dtype is not None:
        tensors = [t.to(compute_dtype) if torch.is_tensor(t) and t.is_floating_point() else t for t in tensors]

    def fn(*tensors):
        env = dict(scalars)
        env.update(zip(tensor_ids, tensors, strict=True))
        for nid, op_callable, in_ids, out_dtype in compute_steps:
            v = op_callable([env[i] for i in in_ids])
            env[nid] = v if out_dtype is None else v.to(out_dtype)
            del v
            for i in spent.get(nid, ()):
                del env[i]
        if len(out_ids) == 1:
            return env[out_ids[0]]
        return tuple([env[out_id] for out_id in out_ids])

    return fn, tensors
