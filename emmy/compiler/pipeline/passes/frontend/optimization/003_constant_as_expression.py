"""Spell a constant the program fixes as an expression of its position, where its values are one.

``032_fold_constant_subgraphs`` folds a static computation into a buffer of values. That is right for a table of
real computation and wrong for an index or a mask: a kernel that loads ``[0, 4, 8, ...]`` cannot see what a kernel
that computes ``4 * coordinate`` sees, and a comparison of two loaded values constrains nothing. This rule reads the
values of every constant the program itself fixes and replaces a structured one by the tensor operations that
compute it from a ``RangeOp``, which the Loop lowering writes as a coordinate:

- **an integer sequence**, strided or not, along one axis: ``start + step * i``;
- **equal blocks of one**: ``start + step * (i / block)``, the sequence read through an index map;
- **a comparison of two coordinates**: a mask that holds along one axis up to, or from, a boundary that moves
  with another axis (a causal mask), as ``i + offset <= j``.

Along every axis the values do not depend on, the constant is a broadcast of the rest. Anything else stays a buffer.

Three rules bound the rewrite, and it holds no knob:

- **Only values the program fixes.** A record computed from literals and ``RangeOp``s alone. A checkpoint tensor's
  values are bound at load, one program serves other weights, and a kernel must not depend on them.
- **Exact or not at all.** A form is proposed from a few values and kept only where the reference evaluation of
  its operations gives every value of the constant. Integers and booleans only: no float form occurs in a program.
- **Never more work than the load.** Each form is affine in the coordinates, a quotient of one by a literal, or one
  comparison of two of them.

It runs after the decomposition band, so the fold never sees what it writes, and before the index maps compose.
"""

from __future__ import annotations

import numpy as np

from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import ConstantOp
from emmy.compiler.ir.expression import Literal, placeholder
from emmy.compiler.ir.tensor.ir import ElementwiseOp, IndexMapOp, IndexSource, RangeOp
from emmy.compiler.loader.binder import apply_load_ops, evaluate_source_graph
from emmy.compiler.pipeline import Pattern, RuleSkipped

PATTERN = [Pattern("root", ConstantOp)]


def _fixed_by_the_program(op: ConstantOp) -> bool:
    """Whether ``op`` is a record whose leaves are literals and ``RangeOp``s alone, at any depth."""
    if op.source_graph is None:
        return False
    leaves = (node.op for node in op.source_graph.nodes.values() if isinstance(node.op, ConstantOp))
    return all(leaf.value is not None or _fixed_by_the_program(leaf) for leaf in leaves)


def _placed(frag: Graph, source: str, coord, out: Tensor, name: str) -> str:
    """``source``, a sequence, read at ``coord`` over the constant's whole shape."""
    return frag.add_node(
        op=IndexMapOp(out_shape=out.shape, sources=(IndexSource(input_idx=0, coord_map=(coord,)),)),
        inputs=[source],
        output=Tensor(name, out.shape, frag.nodes[source].output.dtype),
    )


def _sequence(frag: Graph, start: int, step: int, length: int, dtype: str, name: str) -> str:
    """The sequence ``start + step * i`` of ``length`` elements."""
    op = RangeOp(start=start, stop=start + step * length, step=step, dtype=dtype)
    return frag.add_node(op=op, inputs=[], output=Tensor(name, (length,), dtype))


def _blocks_of_a_sequence(frag: Graph, values: np.ndarray, axis: int, out: Tensor) -> str | None:
    """Propose ``start + step * (i / block)`` from the first block and the value after it."""
    block = int(np.argmax(values != values[0]))
    blocks = -(-values.size // block)
    step = int(values[block]) - int(values[0])
    if not -(2**31) <= step * (blocks - 1) < 2**31:
        return None  # the Loop lowering computes ``step * i`` as index arithmetic
    sequence = _sequence(frag, int(values[0]), step, blocks, out.dtype.name, f"{out.name}_range")
    coord = placeholder(axis) if block == 1 else placeholder(axis) / Literal(block, "int")
    return _placed(frag, sequence, coord, out, out.name)


def _comparison_of_coordinates(frag: Graph, mask: np.ndarray, rows: int, cols: int, out: Tensor) -> str:
    """Propose ``i + offset <= j`` or ``j <= i + offset`` from one row that holds both values."""
    held = mask.sum(axis=1)
    row = int(np.argmax((held > 0) & (held < mask.shape[1])))
    upto = bool(mask[row, 0])  # the row holds from its start up to a boundary, or from a boundary to its end
    offset = int(held[row]) - 1 - row if upto else mask.shape[1] - int(held[row]) - row
    moved = _sequence(frag, offset, 1, mask.shape[0], "i32", f"{out.name}_rows")
    fixed = _sequence(frag, 0, 1, mask.shape[1], "i32", f"{out.name}_cols")
    moved = _placed(frag, moved, placeholder(rows), out, f"{out.name}_row")
    fixed = _placed(frag, fixed, placeholder(cols), out, f"{out.name}_col")
    return frag.add_node(
        op=ElementwiseOp(op="less_equal"),
        inputs=[fixed, moved] if upto else [moved, fixed],
        output=Tensor(out.name, out.shape, out.dtype),
    )


def rewrite(root: Node, out: Tensor) -> Graph:
    if not _fixed_by_the_program(root.op):
        raise RuleSkipped("not a constant the program fixes")
    values = apply_load_ops(evaluate_source_graph(root.op.source_graph, {}), root.op.load_ops)
    if values.dtype != out.dtype.np or values.dtype.kind not in "iub":
        raise RuleSkipped("no integer or boolean values")  # a float, or its bits held as integers
    # Along an axis the values do not depend on, the constant is a broadcast of the rest.
    varying = [axis for axis in range(values.ndim) if (values != values.take([0], axis=axis)).any()]
    rest = values[tuple(slice(None) if axis in varying else 0 for axis in range(values.ndim))]
    frag = Graph()
    result = None
    if rest.ndim == 1 and rest.dtype.kind in "iu":
        result = _blocks_of_a_sequence(frag, rest, varying[0], out)
    elif rest.ndim == 2 and rest.dtype.kind == "b":
        result = _comparison_of_coordinates(frag, rest, *varying, out)
    if result is None:
        raise RuleSkipped("the values are no expression of their position this rule spells")
    frag.outputs = [result]
    if not np.array_equal(evaluate_source_graph(frag, {}), values):
        raise RuleSkipped("the proposed expression does not give every value")
    return frag
