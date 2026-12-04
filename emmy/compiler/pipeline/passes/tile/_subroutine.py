"""The cut as a rewrite of fusion's body with calls, ahead of the lift.

A subroutine is a seam. Cutting it leaves a piece that stores the subroutine's value over its parameters into a
workspace, and turns every call of it into a load of that workspace at the call's arguments: in the root, in the
other subroutines, and in the other pieces. The bodies that come back still hold the calls nothing cut, so a further
cut is the same rewrite again, and ``expand_calls`` gives each the body the lift takes.
"""

from __future__ import annotations

from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop.analysis import BodyAnalysis
from emmy.compiler.ir.loop.assembly import definitions
from emmy.compiler.ir.stmt import Accum, Body, Call, Load, Loop, Statement, Subroutine, Write


def seams(body: Body) -> tuple[Subroutine, ...]:
    """The subroutines of ``body`` a cut can store with something to gain, in dependency order: one with several
    calls, or one whose call does not name every loop around it, so a stored value is read where the fused kernel
    would compute it again; and every reduction such a subroutine computes on the way, which is computed again as
    often. A subroutine called once, at every coordinate of its scope, would be stored and copied."""
    targets = definitions(body)
    calls: dict[Subroutine, int] = {}
    reused: set[Subroutine] = set()
    for stmts, bound in ((body, ()), *((target.body, target.axes) for target in targets)):
        scopes = BodyAnalysis.from_body(stmts, bound).scopes
        for call in stmts.iter_of_type(Call):
            calls[call.target] = calls.get(call.target, 0) + 1
            named = {name for arg in call.args for name in arg.free_vars()}
            if any(axis.name not in named for axis in scopes[call.name].enclosing):
                reused.add(call.target)
    reused |= {target for target in targets if calls[target] > 1}
    under = set(reused)
    for target in reversed(targets):
        if target in under:
            under.update(call.target for call in target.body.iter_of_type(Call))
    return tuple(target for target in targets if target in reused or (target in under and _reduces(target)))


def _reduces(target: Subroutine) -> bool:
    return isinstance(target.body.definitions[target.result], Accum)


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
