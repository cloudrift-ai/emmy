"""Cut a recurrence out of the step of another: its kernel carries its state for every outer step ahead.

A Loop kernel may carry a state inside the step of another (the roll writes one where a recurrence's step holds a
recurrence). A Tile kernel's term is one step, so it holds no loop that carries a state: the inner recurrence is cut
out here, at the seam of its last state, the way ``030_cut`` cuts any cone of a step that reads no state. Its seed
and its steps read nothing the outer loop carries, so they are the same whichever outer step runs them: one kernel
stores the seed of every outer step, one carries the inner state with the outer step among its cells and stores the
state each ends with, and the outer kernel reads that back. An inner recurrence that reads the outer state has no
such cut, and the lift refuses the kernel.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body, Carry, Load, Loop, Statement, Write
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.tile._split import input_fragment
from emmy.compiler.tensor import Tensor

PATTERN = [Pattern("root", LoopOp)]

#: The temporary the outer kernel's buffers travel under while the fragment is spliced in.
_OUTER = "__outer"


def _nest(body: Body) -> tuple[Loop, tuple[Loop, ...]] | None:
    """The loop of ``body`` that carries a state and the loops of its step that carry one, or ``None``."""
    outers = [stmt for stmt in body if isinstance(stmt, Loop) and stmt.carries]
    if len(outers) != 1:
        return None
    inners = tuple(stmt for stmt in outers[0].body if isinstance(stmt, Loop) and stmt.carries)
    return (outers[0], inners) if inners else None


def rewrite(match: Match, root: Node) -> Graph:
    op: LoopOp = root.op
    nest = _nest(op.body)
    if nest is None:
        raise RuleSkipped("no loop carries a state inside the step of another")
    outer, inners = nest
    graph = match.graph
    step = Var(outer.axis.name)
    prefix = tuple(stmt for stmt in op.body if stmt is not outer)
    level = Body(stmt for stmt in outer.body if not any(stmt is inner for inner in inners))
    carried = {carry.name for carry in op.body.carries}
    stored = {write.output for write in op.body.writes}
    fragment = input_fragment(root, match.graph.buffer)
    last: dict[str, str] = {}  # an inner state -> the buffer that holds the state each outer step ends with
    seeds: dict[str, str] = {}  # a seed this kernel stores -> the buffer that holds it for every outer step

    def kernel(body: Body, own: tuple[str, ...] = ()) -> tuple[LoopOp, list[str]]:
        """The piece ``body`` writes and the buffers it reads, held to reading no state but its ``own``."""
        body = body.pruned(())  # asked before the kernel is built: normalization names a kernel's states afresh
        piece = LoopOp(body=body)
        if any(load.input in carried - set(own) for load in body.loads):
            raise ValueError(f"the recurrence inside the step of {outer.axis.name!r} reads the state that step carries")
        return piece, [name for name in (*root.inputs, *seeds.values(), *last.values()) if name in piece.inputs]

    def add(body: Body, tensors: tuple[Tensor, ...], own: tuple[str, ...] = ()) -> None:
        piece, reads = kernel(body, own)
        fragment.add_node(replace(piece, outputs={t.name: t for t in tensors}), reads, outputs=tensors, node_id=tensors[0].name)

    for inner in inners:
        states = {carry.name: carry for carry in inner.body.carries if carry.name in inner.carries}
        if list(inner.body.writes):
            raise ValueError(f"the recurrence over {inner.axis.name!r} stores a buffer inside the step of {outer.axis.name!r}")
        ahead = {carry.seed: f"{carry.seed}__ahead" for carry in states.values() if isinstance(carry.seed, str)}
        if not set(ahead) <= stored:
            raise ValueError(f"a state inside the step of {outer.axis.name!r} starts from a buffer of another kernel: {sorted(ahead)}")
        seeds.update(ahead)
        # Not ``<node>__<state>``: that is the port the lift gives a kernel's own state, whose name normalization picks.
        ended = {name: f"{root.id}__last{len(last) + index}" for index, name in enumerate(states)}

        def seeded(stmt: Statement, ahead=ahead) -> Statement | tuple:
            if isinstance(stmt, Write) and stmt.output in ahead:
                return stmt.replace(output=ahead[stmt.output], index=(step, *stmt.index))
            return () if isinstance(stmt, (Carry, Write)) else stmt

        def inside(stmt: Statement, states=states, ahead=ahead, ended=ended) -> Statement | tuple:
            if isinstance(stmt, Load) and stmt.input in states:
                return stmt.replace(index=(stmt.index[0], step, *stmt.index[1:]))
            if isinstance(stmt, Carry) and stmt.name in states:
                cell = (step, *stmt.index[1:])
                kept = stmt.replace(index=(stmt.index[0], *cell), seed=ahead.get(stmt.seed, stmt.seed))
                return (kept, Write(output=ended[stmt.name], index=cell, values=(stmt.value,)))
            return stmt

        if ahead:
            tensors = tuple(
                Tensor(new, (outer.axis.extent, *graph.buffer(old).shape), graph.buffer(old).dtype) for old, new in ahead.items()
            )
            add(Body((*prefix, Loop(axis=outer.axis, body=level.map(seeded)))), tensors)
        tensors = tuple(
            Tensor(
                ended[name],
                (outer.axis.extent, *(Dim(1) if isinstance(axis, int) else axis.extent for axis in inner.carries[name])),
                graph.buffer(carry.seed).dtype if isinstance(carry.seed, str) else F32,
            )
            for name, carry in states.items()
        )
        # The values of the outer step the rows read stand with them, under the outer step as one more cell.
        unstored = level.map(lambda stmt: () if isinstance(stmt, (Carry, Write)) else stmt)
        along = Loop(axis=outer.axis, body=Body((*unstored, *inner.body.map(inside))))
        add(Body((*prefix, inner.replace(body=Body((along,))))), tensors, tuple(states))
        last.update(ended)

    def outside(stmt: Statement) -> Statement | tuple:
        if isinstance(stmt, Load) and stmt.input in last:
            return stmt.replace(input=last[stmt.input], index=(step, *stmt.index[1:]))
        return () if isinstance(stmt, Write) and stmt.output in seeds else stmt

    kept = tuple(tensor for tensor in root.outputs if tensor.name not in seeds)
    if kept[0] is not root.outputs[0] or any(name in graph.outputs or graph.buffer_users(name) for name in seeds):
        raise ValueError(f"a seed of a state inside the step of {outer.axis.name!r} is read outside the kernel")
    names = {tensor.name: f"{tensor.name}{_OUTER}" for tensor in kept}
    piece, reads = kernel(Body((*prefix, outer.replace(body=level.map(outside)))), tuple(outer.carries))
    fragment.add_node(
        replace(piece, body=piece.body.rename_buffers(names), outputs={}),
        reads,
        outputs=(kept[0], *(replace(tensor, name=names[tensor.name]) for tensor in kept[1:])),
        node_id=names[kept[0].name],
    )
    fragment.outputs = list(names.values())
    match.output = names
    return fragment
