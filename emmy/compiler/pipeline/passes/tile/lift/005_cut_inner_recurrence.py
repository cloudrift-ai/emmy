"""Cut a recurrence out of the step of another: its kernel runs its steps for every outer step ahead.

A Loop kernel may hold a recurrence inside the step of another (the roll writes one where a recurrence's step holds a
recurrence, with the outer step among the inner one's cells). A Tile kernel's term is one step, so it holds no
recurrence it does not run step by step: the inner recurrence is cut out here, the way ``030_cut`` cuts any
subroutine (``cut_subroutines``). Its piece runs the inner steps over every cell, the outer step among them, and
stores each; the outer kernel reads them back. A seed the outer step computes is cut too, into a kernel that stores
it for every outer step, which the inner kernel starts from: a kernel reads its seed, a buffer or a number. An inner
recurrence that reads the outer one has no such cut, and the lift refuses the kernel.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import cut_subroutines, definitions, in_step
from emmy.compiler.ir.stmt import Assign, Body, Call, Let, Load, Loop, Statement, Subroutine, Write
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.tile._fromloop import buffer_seed
from emmy.compiler.pipeline.passes.tile._split import input_fragment
from emmy.compiler.tensor import Tensor

PATTERN = [Pattern("root", LoopOp)]

#: The temporary the outer kernel's buffers travel under while the fragment is spliced in.
_OUTER = "__outer"


def rewrite(match: Match, root: Node) -> Graph:
    op: LoopOp = root.op
    recurrences = [target for target in definitions(op.body) if target.seed is not None]
    called = {stmt.target for stmt in op.body.iter() if isinstance(stmt, Call) and in_step(stmt.target, stmt.args) is not None}
    inners = [target for target in recurrences if target not in called]
    if not inners:
        raise RuleSkipped("no recurrence runs inside the step of another")
    for inner in inners:
        if any(target.seed is not None and target is not inner for target in definitions(Body((_call(inner),)))):
            raise ValueError(f"the recurrence {inner.name!r} inside the step of another reads a recurrence")
    workspaces = {inner: f"{root.id}__last{index}" for index, inner in enumerate(inners)}
    pieces, rest = cut_subroutines(op.body, workspaces)
    fragment = input_fragment(root, match.graph.buffer)
    for inner, workspace in workspaces.items():
        body = pieces[workspace]
        if not _read(inner.seed):
            # The seed of every outer step, stored ahead; the inner kernel loads it at its cell.
            seeded = f"{workspace}__seed"
            store = _nest((Call("seed", inner.seed, _at(inner.seed)), Write(seeded, _at(inner.seed), ("seed",))), inner.seed)
            seeder = LoopOp(body=store)
            tensor = Tensor(seeded, tuple(axis.extent for axis in inner.seed.axes), F32)
            reads = [name for name in root.inputs if name in seeder.inputs]
            fragment.add_node(replace(seeder, outputs={seeded: tensor}), reads, outputs=(tensor,), node_id=seeded)
            start = buffer_seed(seeded, inner.seed.axes)

            def started(stmt: Statement, start=start) -> Statement:
                if not isinstance(stmt, Call) or stmt.target.seed is None:
                    return stmt
                target = stmt.target
                return stmt.replace(target=Subroutine(target.name, target.axes, target.body, target.result, start))

            body = body.map(started)
        piece = LoopOp(body=body)
        tensor = Tensor(workspace, tuple(axis.extent for axis in inner.axes), F32)
        reads = [name for name in (*root.inputs, f"{workspace}__seed") if name in piece.inputs]
        fragment.add_node(replace(piece, outputs={workspace: tensor}), reads, outputs=(tensor,), node_id=workspace)
    names = {tensor.name: f"{tensor.name}{_OUTER}" for tensor in root.outputs}
    outer = LoopOp(body=rest)
    reads = [name for name in (*root.inputs, *workspaces.values()) if name in outer.inputs]
    kept = (root.outputs[0], *(replace(tensor, name=names[tensor.name]) for tensor in root.outputs[1:]))
    fragment.add_node(replace(outer, body=outer.body.rename_buffers(names), outputs={}), reads, outputs=kept, node_id=names[kept[0].name])
    fragment.outputs = list(names.values())
    match.output = names
    return fragment


def _at(target: Subroutine) -> tuple[Var, ...]:
    return tuple(Var(axis.name) for axis in target.axes)


def _call(target: Subroutine) -> Call:
    """A call of ``target`` at its own parameters: a body whose definitions are what ``target`` reaches."""
    return Call(target.result, target, _at(target))


def _nest(stmts: tuple[Statement, ...], target: Subroutine) -> Body:
    """``stmts`` under a loop over each parameter of ``target``."""
    for axis in reversed(target.axes):
        stmts = (Loop(axis, stmts),)
    return Body(stmts)


def _read(seed: Subroutine) -> bool:
    """Whether ``seed`` is a buffer or a number: one load or one constant."""
    return len(seed.body) == 1 and isinstance(seed.body[0], (Load, Let, Assign))
