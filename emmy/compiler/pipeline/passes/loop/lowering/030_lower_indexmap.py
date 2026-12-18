"""Lower ``IndexMapOp`` to a single-op ``LoopOp`` copy kernel.

Single-source IndexMapOps become a one-Load kernel whose ``Load.index`` is
the IndexMapOp's ``coord_map`` with placeholders substituted by axis Vars.
Multi-source IndexMapOps (cat / concat) become a Select-based kernel: one
Load per source, each guarded by the source's ``select`` predicate, the
chosen value written to the output. Downstream merging folds the copy
kernel into its consumer whenever their axes align via σ.
"""

from __future__ import annotations

from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import PLACEHOLDER_PREFIX, Literal, Var
from emmy.compiler.ir.loop import Load, Select, SelectBranch, Write
from emmy.compiler.ir.tensor.ir import IndexMapOp
from emmy.compiler.pipeline import Match, Pattern
from emmy.compiler.pipeline.passes.loop.lowering._kernel import axes_of, lowered

PATTERN = [Pattern("root", IndexMapOp)]


def rewrite(match: Match, root: Node) -> Graph | None:
    graph = match.graph
    axes = axes_of(root.op.out_shape)
    mapping = {f"{PLACEHOLDER_PREFIX}{i}": Var(a.name) for i, a in enumerate(axes)}
    write_index = tuple(Var(a.name) for a in axes)

    body: list = []

    out_buf = f"loop_{root.id}"
    if len(root.op.sources) == 1:
        src = root.op.sources[0]
        src_id = root.inputs[src.input_idx]
        src_shape = t.shape if (t := graph.buffer(src_id)) is not None else ()
        idx = _substituted_index(src.coord_map, mapping, src_shape)
        body.append(Load(names=("in0",), input=src_id, index=idx))
        body.append(Write(output=out_buf, index=write_index, values=("in0",)))
    else:
        branches: list[SelectBranch] = []
        for i, src in enumerate(root.op.sources):
            src_id = root.inputs[src.input_idx]
            src_shape = t.shape if (t := graph.buffer(src_id)) is not None else ()
            idx = _substituted_index(src.coord_map, mapping, src_shape)
            name = f"in{i}"
            body.append(Load(names=(name,), input=src_id, index=idx))
            select_expression = src.select.substitute(mapping) if src.select is not None else Literal(True, "bool")
            branches.append(SelectBranch(value=name, select=select_expression))
        body.append(Select(name="v", branches=tuple(branches)))
        body.append(Write(output=out_buf, index=write_index, values=("v",)))
    return lowered(graph, root, axes, tuple(body))


def _substituted_index(coord_map: tuple, mapping: dict, src_shape: tuple) -> tuple:
    """Substitute placeholders in ``coord_map``; force ``Literal(0)`` for size-1 source dims."""
    out = []
    for i, c in enumerate(coord_map):
        if i < len(src_shape) and src_shape[i].is_static and src_shape[i].as_static() == 1:
            out.append(Literal(0, "int"))
        else:
            out.append(c.substitute(mapping))
    return tuple(out)
