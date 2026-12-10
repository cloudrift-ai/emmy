"""Give every load of a kernel the type of the buffer it reads.

A Loop IR body says what it computes and not, by itself, how wide: the type of a buffer is on the graph's tensor.
Once the loops are fused, what a kernel still loads is storage another kernel or the program wrote, at that
tensor's type. The load says so here, in the kernel's body and in the subroutines it keeps, so the body is the whole
computation: the normal form reads a sum's width off its operands (a typed zero added to a value of its own type
is that value), and a seam's type is read off the seam.

A load fusion turns into a call names no storage, and needs no type. A load that says another type than its
buffer's is an error: the two are one fact, and the kernel's body is where it is read.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.loop import Load, LoopOp
from emmy.compiler.ir.stmt import Body, Call, Statement, Subroutine
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped

PATTERN = [Pattern("root", LoopOp)]


def typed(body: Body, types: dict, done: dict[Subroutine, Subroutine] | None = None) -> Body:
    """``body`` with each load of a buffer of ``types`` that says no type saying that one, at any depth and in every
    subroutine it calls."""
    done = {} if done is None else done

    def over(target: Subroutine) -> Subroutine:
        if target not in done:
            inner = typed(target.body, types, done)
            seed = None if target.seed is None else over(target.seed)
            same = inner == target.body and seed is target.seed
            done[target] = target if same else Subroutine(target.name, target.axes, inner, target.result, seed)
        return done[target]

    def visit(stmt: Statement) -> Statement:
        if isinstance(stmt, Load) and stmt.input in types:
            if stmt.dtype not in (None, types[stmt.input]):
                raise ValueError(f"the load of {stmt.input!r} says {stmt.dtype}, and its buffer is {types[stmt.input]}")
            return stmt if stmt.dtype is not None else stmt.replace(dtype=types[stmt.input])
        if isinstance(stmt, Call):
            target, recur = over(stmt.target), None if stmt.recur is None else over(stmt.recur)
            return stmt if target is stmt.target and recur is stmt.recur else Call(stmt.name, target, stmt.args, recur)
        return stmt

    return body.map(visit)


def rewrite(match: Match, root: Node) -> LoopOp:
    op: LoopOp = root.op
    types = {name: tensor.dtype for name in root.inputs if (tensor := match.graph.buffer(name)) is not None}
    body = typed(op.body, types)
    if body == op.body:
        raise RuleSkipped("every load says its type")
    return replace(op, body=body)
