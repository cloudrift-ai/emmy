"""Shared helpers for matmul decomposition (unsqueeze for broadcast-compatible mul)."""

from __future__ import annotations

from itertools import zip_longest

from emmy.compiler.dim import Dim
from emmy.compiler.ir.expression import placeholder
from emmy.compiler.ir.tensor.ir import IndexMapOp, IndexSource


def matmul_unsqueeze(a_shape: tuple, b_shape: tuple) -> tuple[IndexMapOp, IndexMapOp, tuple, int]:
    """Build IndexMapOps that unsqueeze A and B for broadcast-compatible matmul.

    A(..., M, K) → A(..., M, K, 1)   — trailing size-1 dim where B has an N
    B(..., K, N) → B(..., 1, K, N)   — size-1 dim before K where A has an M

    A one-dimensional A has no M and a one-dimensional B no N, so the product
    has no such axis either. The batch dims right-align, as in NumPy.

    Returns (a_indexmap, b_indexmap, broadcast_shape, k_axis).
    """
    a_shape, b_shape = tuple(a_shape), tuple(b_shape)
    m_unit = (1,) * (len(a_shape) > 1)
    n_unit = (1,) * (len(b_shape) > 1)

    a_out_shape = a_shape + n_unit
    a_coord_map = tuple(placeholder(d) for d in range(len(a_shape)))
    a_unsq = IndexMapOp(out_shape=a_out_shape, sources=(IndexSource(input_idx=0, coord_map=a_coord_map),))

    b_out_shape = b_shape[:-2] + m_unit + b_shape[-2:]
    b_batch = len(b_shape[:-2])
    b_coord_map = tuple(placeholder(d if d < b_batch else d + len(m_unit)) for d in range(len(b_shape)))
    b_unsq = IndexMapOp(out_shape=b_out_shape, sources=(IndexSource(input_idx=0, coord_map=b_coord_map),))

    # Broadcast shape: max of each dim (they should be compatible now:
    # non-matching dims are size-1 from padding or unsqueeze).
    def _max_dim(a, b):
        a_static = (isinstance(a, Dim) and a.is_static) or isinstance(a, int)
        b_static = (isinstance(b, Dim) and b.is_static) or isinstance(b, int)
        a_int = a.as_static() if isinstance(a, Dim) and a.is_static else (a if isinstance(a, int) else None)
        b_int = b.as_static() if isinstance(b, Dim) and b.is_static else (b if isinstance(b, int) else None)
        if a_static and b_static:
            return max(a_int, b_int)
        # Symbolic vs static-1 collapses to the symbolic dim (broadcast). Two
        # symbolic dims fall through to ``b`` — the typical matmul_unsqueeze
        # case never pairs two distinct non-1 symbolic dims because the
        # unsqueeze inserts size-1 entries on opposite sides.
        if a_static and a_int == 1:
            return b
        if b_static and b_int == 1:
            return a
        return b

    right_aligned = zip_longest(reversed(a_out_shape), reversed(b_out_shape), fillvalue=1)
    mul_shape = tuple(_max_dim(a, b) for a, b in right_aligned)[::-1]

    return a_unsq, b_unsq, mul_shape, -1 - len(n_unit)
