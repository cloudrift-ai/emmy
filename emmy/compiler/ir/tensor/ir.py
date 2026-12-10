"""Minimal tensor IR — the dialect that survives decomposition.

After decomposition rewrites the frontend ops (``LinearOp``, ``MatmulOp``,
``SdpaOp``, ``MeanOp``, ``UnsqueezeOp``, ``TransposeOp``, ``ReshapeOp``,
``SliceOp``, ``CatOp``) into their primitives, only this set of ops should
remain in the graph:

- ``ElementwiseOp`` — scalar function per element (add, mul, exp, silu, ...).
- ``CastOp`` / ``BitcastOp`` — numeric conversion / same-width bit reinterpretation.
- ``RangeOp`` — a static one-dimensional integer sequence.
- ``ReduceOp`` — collapse one axis via an associative binary op.
- ``ScanOp`` — cumulative variant of ``ReduceOp``.
- ``GatherOp`` / ``ScatterOp`` — data-dependent reads/writes along an axis.
- ``IndexMapOp`` — unified layout-only op (subsumes slice / cat / transpose
  / reshape / unsqueeze) described by affine coord arithmetic over
  placeholder vars from ``ir.expression``.

Plus the boundary sentinels ``InputOp`` and ``ConstantOp`` from ``ir.base``.
The ``loop/lowering`` pass wraps each tensor op in a simple ``ir.loop.LoopOp``
and the ``fusion/`` pass splices adjacent LoopOp pairs via the
tree-splicer in ``ir/loop/splicer.py``.

Op metadata (arity / commutative / reducer identity) lives on
``ir.expression.ElementwiseImpl`` — the single source of truth shared across
elementwise, reduce, scan, and accumulator use sites; read straight from
``op.op.arity`` / ``op.op.identity`` etc.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from emmy.compiler.dim import Dim, to_dim
from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.ir.base import Op, _keepdim_axis
from emmy.compiler.ir.elementwise import _REDUCE_SPELLING, ElementwiseImpl
from emmy.compiler.ir.expression import PLACEHOLDER_PREFIX, Expression
from emmy.compiler.wire import Wire

# ---------------------------------------------------------------------------
# Value construction / conversion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RangeOp(Op):
    """Construct the static one-dimensional sequence ``[start, stop)`` by ``step``, or ``0 .. length - 1`` for a
    symbolic ``length``.

    This is the tensor-IR counterpart of ``range`` / ``arange``. The dtype is explicit
    because the op has no input from which the interpreter could derive it. The sequence is never a buffer of
    values: the op lowers to a loop writing each element from its coordinate (``loop/lowering``), and folds only as
    a leaf of a constant cone that computes with it.
    """

    wire_tag = "tensor.range"

    start: int = 0
    stop: int = 0
    step: int = 1
    dtype: str = "i64"
    length: Dim | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.step == 0:
            raise ValueError("RangeOp step must be non-zero")
        if self.length is not None and (self.start, self.step) != (0, 1):
            raise ValueError("a symbolic RangeOp counts from 0 by 1")
        get_dtype(self.dtype)

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return (self.length,) if self.length is not None else (len(range(self.start, self.stop, self.step)),)

    def forward(self, *inputs):
        return np.arange(self.start, self.stop, self.step, dtype=get_dtype(self.dtype).np)


@dataclass(frozen=True)
class CastOp(Op):
    """Numerically convert every input element to ``dtype``."""

    wire_tag = "tensor.cast"

    dtype: str = "f32"

    def __post_init__(self) -> None:
        super().__post_init__()
        get_dtype(self.dtype)

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return tuple(input_shapes[0])

    def forward(self, *inputs):
        return np.asarray(inputs[0]).astype(get_dtype(self.dtype).np)


@dataclass(frozen=True)
class BitcastOp(Op):
    """Reinterpret every input element as a same-width ``dtype`` without changing bits."""

    wire_tag = "tensor.bitcast"

    dtype: str = "u16"

    def __post_init__(self) -> None:
        super().__post_init__()
        get_dtype(self.dtype)

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return tuple(input_shapes[0])

    def forward(self, *inputs):
        source = np.ascontiguousarray(inputs[0])
        target = get_dtype(self.dtype).np
        if source.dtype.itemsize != target.itemsize:
            raise ValueError(f"BitcastOp requires equal element widths, got {source.dtype} and {target}")
        return source.view(target)


# ---------------------------------------------------------------------------
# Elementwise / reduce / scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ElementwiseImplOp(Op):
    """Shared base for ops carrying an ``ElementwiseImpl`` combine in ``op``.

    Centralizes the str→``ElementwiseImpl`` coercion and the ``name`` / ``fn``
    accessors that ``ElementwiseOp`` / ``ReduceOp`` / ``ScanOp`` all expose.
    Subclasses redeclare ``op`` only to change its default spelling.
    """

    op: ElementwiseImpl = field(default_factory=lambda: ElementwiseImpl("copy"))

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.op, str):
            object.__setattr__(self, "op", ElementwiseImpl(self.op))

    @property
    def name(self) -> str:
        """String name of the inner ElementwiseImpl — convenient for readers + tests."""
        return self.op.name

    @property
    def fn(self) -> str:
        """Alias for ``name`` — kept for pattern-matcher ``constraints={"fn": ...}``."""
        return self.op.name


@dataclass(frozen=True)
class ElementwiseOp(_ElementwiseImplOp):
    """Apply a scalar function independently to each element.

    The ``op`` field is an ``ElementwiseImpl`` carrying the function's name +
    arity + commutativity + (for reducer use) identity.
    """

    wire_tag = "tensor.elementwise"

    @property
    def arity(self) -> int:
        return self.op.arity

    @property
    def commutative(self) -> bool:
        return self.op.commutative

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        """Elementwise is rank-preserving with no implicit broadcasting:
        every input must have shape equal to the output. Broadcasts must be
        expressed as explicit ``IndexMapOp`` wrappers upstream (the
        decomposition rules use the ``broadcast_to`` helper for this).
        """
        if not input_shapes:
            return ()
        head = tuple(input_shapes[0])
        for s in input_shapes[1:]:
            if tuple(s) != head:
                shapes_fmt = [tuple(s) for s in input_shapes]
                raise ValueError(
                    f"ElementwiseOp({self.op.name!r}) input shapes must all match output; "
                    f"got {shapes_fmt}. Wrap in IndexMapOp (pipeline/passes/frontend/decomposition/_broadcast.broadcast_to)."
                )
        return head

    def forward(self, *inputs):
        # No shape check here — inside a LoopOp body, forward is called
        # per-iteration on scalar values, so a tensor-level match assert
        # doesn't apply. infer_output_shape enforces it at the graph level.
        return self.op(*inputs)


@dataclass(frozen=True)
class ReduceLikeOp(_ElementwiseImplOp):
    """Shared base for the axis-folding ops (``ReduceOp`` / ``ScanOp``): a ``sum``-default
    ``ElementwiseImpl`` combine over one ``axis``, resolved to its numpy spelling."""

    op: ElementwiseImpl = field(default_factory=lambda: ElementwiseImpl("sum"))
    axis: int | str = 0

    def _spelling(self):
        """The ``ReduceSpelling`` for this combine, or raise if it has none."""
        spelling = _REDUCE_SPELLING.get(self.op.reduce_canon)
        if spelling is None:
            raise NotImplementedError(f"{type(self).__name__}.forward: unknown fn {self.op.name!r}")
        return spelling


@dataclass(frozen=True)
class ReduceOp(ReduceLikeOp):
    """Collapse one or more dimensions via an associative binary op.

    ``op`` is the combine (``sum`` / ``max`` / ``prod`` / …); ``axis`` is
    the reduced dimension (concrete int or symbolic name).

    ``range`` is the part of ``axis`` the reduction walks, a start and an exclusive end over the other coordinates
    of the input, each spelled as the placeholder of its dimension: a causal attention folds key ``j`` of row ``i``
    over ``0 .. i + 1``. ``None`` walks the whole axis. A position outside the range folds nothing.
    """

    wire_tag = "tensor.reduce"

    range: tuple[Expression, Expression] | None = None

    @property
    def identity(self) -> float:
        return self.op.identity if self.op.identity is not None else 0.0

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return _keepdim_axis(input_shapes[0], self.axis)

    def inside(self, shape: tuple[int, ...]):
        """Where the reduction folds, as a boolean array over an input of ``shape``; ``None`` without a range."""
        if self.range is None:
            return None
        grids = np.indices(shape)
        at = {f"{PLACEHOLDER_PREFIX}{dim}": grid for dim, grid in enumerate(grids)}
        start, end = (np.asarray(bound.eval(at)) for bound in self.range)
        position = grids[self.axis]
        return (start <= position) & (position < end)

    def forward(self, *inputs):
        (x,) = inputs
        inside = self.inside(np.shape(x))
        if inside is not None:
            x = np.where(inside, x, self.identity)
        return self._spelling().np_reduce(x, axis=self.axis, keepdims=True)


@dataclass(frozen=True)
class ScanOp(ReduceLikeOp):
    """Cumulative application of an associative binary op along an axis."""

    wire_tag = "tensor.scan"

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return tuple(input_shapes[0])  # scan preserves shape

    def forward(self, *inputs):
        spelling = self._spelling()
        if spelling.np_scan is None:
            raise NotImplementedError(f"ScanOp.forward: unknown fn {self.op.name!r}")
        return spelling.np_scan(inputs[0], axis=self.axis)


# ---------------------------------------------------------------------------
# Gather / scatter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GatherOp(Op):
    """Read elements from arbitrary positions along an axis."""

    wire_tag = "tensor.gather"

    axis: int | str = 0

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        # Output shape = input shape with the gather axis sized by the index input.
        # Conservative fallback: keep input shape (callers should pre-size if needed).
        return tuple(input_shapes[0])

    def forward(self, *inputs):

        data, indices = inputs[0], inputs[1].astype(np.intp)
        axis = self.axis if self.axis >= 0 else data.ndim + self.axis
        # Three semantics share this op (see ``lower_gather``):
        # - ``torch.gather`` — idx and data same rank with matching non-axis
        #   dims; one idx value per output cell. Use ``take_along_axis``.
        # - ``embedding`` / ``index_select`` — output rank is ``idx.ndim +
        #   data.ndim - 1`` with idx contributing the slice axes. Use
        #   ``np.take`` on the gather axis.
        same_rank = data.ndim == indices.ndim
        if same_rank and all(indices.shape[k] == data.shape[k] for k in range(data.ndim) if k != axis):
            return np.take_along_axis(data, indices, axis=axis)
        return np.take(data, indices, axis=axis)


@dataclass(frozen=True)
class ScatterOp(Op):
    """The destination with ``values`` written at ``indices`` along ``axis`` — the mirror of ``GatherOp``,
    in the same two forms: a same-rank index (``torch.scatter``), or a 1-D index naming rows
    (``index_copy`` / ``index_put`` / ``x[idx] = v``), ``values`` broadcast to the rows it fills.
    Inputs are ``(dest, indices, values)``. A negative index counts from the end; an index EQUAL to
    the axis extent names no row and writes nothing, so a program can skip a store by pointing it
    past the end. The output is written in place over ``dest`` (``Tensor.alias``): the kernel
    stores only the indexed cells and never copies the rest."""

    wire_tag = "tensor.scatter"

    axis: int | str = 0

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return tuple(input_shapes[0])  # scatter preserves the destination shape

    def forward(self, *inputs):
        dest, indices, values = inputs[0].copy(), inputs[1].astype(np.intp), np.asarray(inputs[2])
        axis = int(self.axis) % dest.ndim
        extent = dest.shape[axis]
        indices = np.where(indices < 0, indices + extent, indices)
        if indices.ndim == dest.ndim:
            keep = indices < extent
            np.put_along_axis(
                dest, np.where(keep, indices, 0), np.where(keep, values, np.take_along_axis(dest, np.where(keep, indices, 0), axis)), axis
            )
            return dest
        rows = indices.reshape(-1)
        filled = (*dest.shape[:axis], *indices.shape, *dest.shape[axis + 1 :])
        values = np.broadcast_to(values, filled).reshape(*dest.shape[:axis], rows.size, *dest.shape[axis + 1 :])
        keep = rows < extent
        dest[(*(slice(None),) * axis, rows[keep])] = np.moveaxis(np.moveaxis(values, axis, 0)[keep], 0, axis)
        return dest


# ---------------------------------------------------------------------------
# Unified layout op (subsumes Slice/Cat/Transpose/Reshape/Unsqueeze)
# ---------------------------------------------------------------------------


@dataclass
class IndexSource(Wire):
    """One input source for an IndexMapOp.

    ``coord_map[i]`` is an ``Expression`` producing the input's i-th index from
    placeholder vars ``Var("out_coord_0")``, ``Var("out_coord_1")``, ...
    See ``emmy.compiler.ir.expression`` for the placeholder convention and
    substitution helpers.

    ``select`` is None for single-source ops; for multi-source IndexMaps
    (cat) it's a boolean ``Expression`` selecting which output positions read
    this source.
    """

    input_idx: int  # position in IndexMapOp's input list
    coord_map: tuple[Expression, ...]
    select: Expression | None = None  # Expression | None


@dataclass(frozen=True)
class IndexMapOp(Op):
    """Compute output by reindexing inputs via affine coord arithmetic.

    Subsumes Slice, Cat, Transpose, Reshape, Unsqueeze — every layout-only
    op is a function from output coordinates to input coordinates.
    Multi-source forms (cat) use ``select`` on each source to pick which
    output positions read which input.
    """

    wire_tag = "tensor.index_map"

    out_shape: tuple[Dim, ...] = ()
    sources: tuple[IndexSource, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(not isinstance(d, Dim) for d in self.out_shape):
            object.__setattr__(self, "out_shape", tuple(to_dim(d) for d in self.out_shape))

    def infer_output_shape(self, input_shapes: list[tuple]) -> tuple:
        return tuple(self.out_shape)

    def forward(self, *inputs):
        shape = tuple(d.as_static() for d in self.out_shape)
        if not self.sources:
            return np.empty(shape, dtype=np.float32)

        # Sparse coordinate grids make every Expression evaluate over whole axes without
        # materializing one dense grid per dimension. NumPy advanced indexing then
        # broadcasts the derived input coordinates to the output shape. This is the
        # same clipping/select semantics as the old np.ndindex reference, expressed
        # once per source instead of once per output element.
        grids = np.ogrid[tuple(slice(0, extent) for extent in shape)]
        env = {f"out_coord_{i}": grid for i, grid in enumerate(grids)}
        output = np.empty(shape, dtype=inputs[0].dtype)
        remaining = np.ones(shape, dtype=bool)
        for source in self.sources:
            input_tensor = inputs[source.input_idx]
            coords = tuple(
                np.clip(np.asarray(expression.eval(env), dtype=np.intp), 0, input_tensor.shape[i] - 1)
                for i, expression in enumerate(source.coord_map)
            )
            values = input_tensor[coords]
            select = remaining if source.select is None else remaining & np.broadcast_to(source.select.eval(env), shape)
            np.copyto(output, values, where=select)
            remaining &= ~select
        return output

    def is_identity(self, input_shape: tuple) -> bool:
        """True when this IndexMap is a pure pointer alias of its single input."""
        from emmy.compiler.ir.expression import PLACEHOLDER_PREFIX, Var

        if len(self.sources) != 1:
            return False
        src = self.sources[0]
        if src.select is not None:
            return False
        if tuple(self.out_shape) != tuple(input_shape):
            return False
        for i, c in enumerate(src.coord_map):
            if not isinstance(c, Var) or c.name != f"{PLACEHOLDER_PREFIX}{i}":
                return False
        return True
