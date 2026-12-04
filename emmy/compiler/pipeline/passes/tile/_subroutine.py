"""The cut as a rewrite of fusion's body with calls, ahead of the lift.

A subroutine is a seam. Cutting it leaves a piece that stores the subroutine's value over its parameters into a
workspace, and turns every call of it into a load of that workspace at the call's arguments: in the root, in the
other subroutines, and in the other pieces. The bodies that come back still hold the calls nothing cut, so a further
cut is the same rewrite again, and each is a kernel like any other: the lift takes it with its calls expanded.
"""

from __future__ import annotations

from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.stmt import Body, Call, Load, Loop, Statement, Subroutine, Write


def cut_subroutines(body: Body, cuts: dict[Subroutine, str]) -> tuple[dict[str, Body], Body]:
    """``body`` cut at every subroutine of ``cuts``, each named with the workspace that holds its value: the piece
    that writes each workspace, and the rest of ``body`` reading them."""
    rewritten: dict[Subroutine, Subroutine] = {}

    def reads_workspaces(stmts: Body) -> Body:
        return stmts.map(read)

    def read(stmt: Statement):
        if not isinstance(stmt, Call):
            return stmt
        workspace = cuts.get(stmt.target)
        if workspace is not None:
            return (Load((stmt.name,), workspace, stmt.args),)
        return (stmt.replace(target=over_workspaces(stmt.target)),)

    def over_workspaces(target: Subroutine) -> Subroutine:
        """``target`` with the cut values its body calls read from their workspaces; one object for all its calls."""
        found = rewritten.get(target)
        if found is None:
            found = rewritten[target] = Subroutine(target.name, target.axes, reads_workspaces(target.body), target.result)
        return found

    def piece(target: Subroutine, workspace: str) -> Body:
        at = tuple(Var(axis.name) for axis in target.axes)
        stmts: tuple[Statement, ...] = (Call(target.result, over_workspaces(target), at), Write(workspace, at, (target.result,)))
        for axis in reversed(target.axes):
            stmts = (Loop(axis, stmts),)
        return Body(stmts)

    return {workspace: piece(target, workspace) for target, workspace in cuts.items()}, reads_workspaces(body)
