"""Body assembly for fusion: a region joined as one body, and a recurrence read from its storing kernel.

A region's loops are joined (``joined``): the value each stores is a subroutine and a load of another loop's buffer a
call of it, and the kernel's normal form says which stay. A reader that needs every operation reads the kernel with
each subroutine as its storage says (``stmt.written_out``, ``stored_in_place``). It consumes bodies and edges, never
graph nodes or LoopOps: the splicer chooses graph regions and wraps the resulting Body in a validated LoopOp.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterator
from functools import partial, reduce
from graphlib import TopologicalSorter

from emmy.compiler.dim import Dim
from emmy.compiler.ir.axis import Axis, extend_simplify_ctx
from emmy.compiler.ir.expression import (
    BinaryExpression,
    Expression,
    IntegerPolyhedron,
    Literal,
    SimplifyCtx,
    TernaryExpression,
    Var,
    affine_form,
)
from emmy.compiler.ir.loop.analysis import BodyAnalysis, Scope
from emmy.compiler.ir.loop.shared import loops_shared
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import (
    Assign,
    Body,
    Call,
    Cond,
    Let,
    Load,
    Loop,
    Recur,
    Select,
    SelectBranch,
    Statement,
    Subroutine,
    Write,
    canonical_subroutine,
    expand_calls,
    loops_in_their_digits,
    steps_written_out,
    stored_subroutine,
    written_out,
)


class NotSupported(Exception):
    """Pattern not handled — caller converts to ``None`` return.

    Always raised with a human-readable reason: ``splice_loops`` logs
    ``type(exc).__name__: <reason>`` at DEBUG, so ``compile -vv`` shows
    *which* unsupported pattern a given producer→consumer edge hit (a missing
    Write, a value that is no subroutine, …) without re-instrumenting the
    splicer."""


class UnfusableStmt(NotSupported):
    """A region cannot be one kernel, and no smaller region is the answer. Two reasons reach it: the region written
    out multiplies its statements past the bound instead of sharing them (a chain of loops each read at several
    cells: a recurrence the roll did not find), and a Write that observes a running accumulator (a scan), whose
    order no merged body preserves. Raised, never folded into ``None``: fusion decides its regions before it joins
    them, so a region it cannot build is a compiler bug to fix."""


def definitions(body: Body) -> tuple[Subroutine, ...]:
    """Definitions in dependency order, each visited once regardless of the number of calls. A call that names the
    recurrence its target reads (``Call.recur``) reaches that recurrence too."""
    seen: set[Subroutine] = set()
    out: list[Subroutine] = []

    def visit(stmts: Body) -> None:
        for stmt in stmts.iter():
            for target in (stmt.target, stmt.recur) if isinstance(stmt, Call) else ():
                if target is not None and target not in seen:
                    seen.add(target)
                    visit(target.body)
                    out.append(target)

    visit(body)
    return tuple(out)


def recurrences(*bodies: Body) -> tuple[Subroutine, ...]:
    """Every recurrence ``bodies`` reach, through steps and seeds, each after the ones it reads."""
    return tuple(dict.fromkeys(target for body in bodies for target in body.reached() if target.seed is not None))


def fed(found: Collection[Subroutine]) -> set[Subroutine]:
    """The recurrences among ``found`` that another's step or seed reads."""
    seeds = [target.seed.body for target in found if isinstance(target.seed, Subroutine)]
    return set(recurrences(*(target.body for target in found), *seeds))


def own_steps(body: Body) -> set[Subroutine]:
    """The recurrences whose steps ``body`` walks itself, so a kernel of their steps would be ``body`` again. No other
    recurrence reads such a one, and its calls name one step: one stands at that step and cells of its own
    (``in_step``), outside every reduction, and every other reads one step back from there; or none does, and every
    one reads one step back at one cell."""

    def one(target: Subroutine, found: list[Call]) -> bool:
        plain = [call for call in found if in_step(target, call.args) == call.args] or found
        (at, *others) = {in_step(target, call.args) for call in plain}
        return (
            at is not None
            and not others
            and not any(loop.is_reduce for call in plain for loop in _around(body, call) or ())
            and all(call.args == at or _one_back(call.args[0]) == at[0] for call in found)
        )

    return {target for target, found in recurrence_calls(body).items() if one(target, found)} - fed(recurrences(body))


def recurrence_calls(body: Body) -> dict[Subroutine, list[Call]]:
    """The calls of each recurrence that stand in ``body`` itself, at any depth of its loops."""
    calls: dict[Subroutine, list[Call]] = {}
    for stmt in body.iter():
        if isinstance(stmt, Call) and stmt.target.seed is not None:
            calls.setdefault(stmt.target, []).append(stmt)
    return calls


def _one_back(at: Expression) -> Expression | None:
    """The step ``at`` reads one step back from (``x`` of ``x - 1``), or ``None``."""
    back = isinstance(at, BinaryExpression) and at.op == "-" and at.right == Literal(1, "int")
    return at.left if back else None


def cells_around(body: Body, inner: Loop, calls: Collection[Call], places: Collection[int]) -> dict[int, Var] | None:
    """What the loops of ``body`` around its loop ``inner`` bind of the value ``calls`` read, a value computed in
    ``inner`` over its cells at the parameters ``places``: per loop, the one parameter every call takes that loop's
    coordinate at. That cell is then the loop's, and ``inner`` computes the others. ``None`` where a loop around
    binds no one cell of every call: each of its rounds would compute the whole value again."""
    bound: dict[int, Var] = {}
    for loop in _around(body, inner):
        cell = Var(loop.axis.name)
        found = [place for place in places if all(call.args[place] == cell for call in calls)]
        if len(found) != 1 or loop.is_reduce:
            return None
        bound[found[0]] = cell
    return bound


def _around(body: Body, inner: Loop, path: tuple[Loop, ...] = ()) -> tuple[Loop, ...] | None:
    """The loops of ``body`` around its loop ``inner``, outermost first."""
    for stmt in body:
        if stmt is inner:
            return path
        for nested in stmt.nested():
            if (found := _around(nested, inner, (*path, stmt) if isinstance(stmt, Loop) else path)) is not None:
                return found
    return None


def walk_orders(body: Body, targets: Collection[Subroutine]) -> dict[Subroutine, tuple[int, ...]]:
    """For each of ``targets``, the order its parameters index its stored value in: the order the parameters and
    loops around its first call bind the coordinates its arguments read, each argument by the innermost one it reads,
    so a stored value is laid out as the kernel that reads it walks it. Inside one loop the order is the same thing:
    the argument that moves slower along the loop stands ahead (:func:`_walked`), a row's quotient ahead of its
    remainder, so the reader's walk of the row is contiguous. An argument under a mask stands where the values it
    selects stand: the mask's test addresses nothing. An argument that reads no loop, a constant, moves slower than
    any and stands first. Arguments that move alike keep the order of their parameters. A call may stand in
    ``body``, in a subroutine it reaches or in a
    recurrence's seed. A seed is not called: the kernel of its recurrence's steps reads it at the recurrence's
    cells, so it is laid out as they are."""
    out: dict[Subroutine, tuple[int, ...]] = {}
    for target, walked in _parameters_walked(body).items():
        if any(target is each for each in targets):
            out[target] = tuple(sorted(range(len(walked)), key=lambda position: (walked[position], position)))
    # A seed is read by the kernel of its recurrence's steps, at the recurrence's cells: it is laid out as they are.
    for target in recurrences(body):
        if target.seed not in out and any(target.seed is each for each in targets):
            cells = out.get(target, range(len(target.axes)))
            out[target.seed] = tuple(position - 1 for position in cells if position)
    return out


#: The key of an argument that addresses with no loop, a constant: it moves along no loop of the walk, so it is the
#: slowest of all and sorts first.
_NOWHERE: tuple = ()


def _parameters_walked(body: Body) -> dict[Subroutine, tuple]:
    """Per subroutine ``body`` calls, at any depth, how each of its parameters moves along the kernel's walk
    (:func:`_walked`), read at its first call.

    A call in ``body`` is walked by the loops around it. A call inside a subroutine's own body is walked through
    that subroutine: there a parameter is a name for the argument the subroutine's own first call binds to it, so it
    moves as that argument moves, and a loop of the subroutine's body is deeper than every loop around that call.
    No parameter list's order is read."""
    first: dict[Subroutine, tuple] = {}
    for owner, stmts, bound in _readers(body):
        scopes = BodyAnalysis.from_body(stmts, bound).scopes
        for call in stmts.iter_of_type(Call):
            first.setdefault(call.target, (call, owner, scopes[call.name].enclosing[len(bound) :]))
    seeded = {target.seed: target for target in recurrences(body)}
    found: dict[Subroutine, tuple | None] = {}

    def site(owner: Subroutine | None) -> tuple:
        """The innermost loop around ``owner``'s body: the innermost one around its first call."""
        if owner in first:
            _, outer, local = first[owner]
            return (*site(outer), len(local) - 1) if local else site(outer)
        return site(seeded[owner]) if owner in seeded else ()

    def parameters(target: Subroutine) -> tuple | None:
        if target not in found:
            if target in first:
                call, owner, local = first[target]
                walk = {axis.name: ((*site(owner), at), 1) for at, axis in enumerate(local)}
                if owner is not None and (keys := parameters(owner)) is not None:
                    for axis, (reached, slow) in zip(owner.axes, keys, strict=True):
                        if reached != _NOWHERE:
                            walk[axis.name] = (reached, -slow)
                found[target] = tuple(_walked(arg, walk) for arg in call.args)
            else:
                # A seed is called by nothing: the kernel of its recurrence's steps reads it at the recurrence's cells.
                cells = parameters(seeded[target]) if target in seeded else None
                found[target] = None if cells is None else cells[1:]
        return found[target]

    return {target: parameters(target) for target in first}


def _walked(arg, walk: dict[str, tuple]) -> tuple:
    """How slowly the argument ``arg`` of a call moves along its reader's walk, as a key that sorts the slower ahead.
    ``walk`` gives, per name the argument can address with, the loop of the walk the name moves along and the block
    of that loop's consecutive positions the name is constant on (one for the loop itself). Between loops the key is
    the innermost loop the argument addresses with (:func:`_addressed`). Within one loop it is the block the argument
    is constant on, the larger block ahead: ``i / 64`` moves once in 64 steps of ``i``, ``i % 64`` at every one. An
    argument that addresses with no loop moves at none: it sorts first."""
    read = [(walk[name][0], walk[name][1] * _block(arg, name)) for name in _addressed(arg) if name in walk]
    if not read:
        return _NOWHERE, 0
    reached = max(loop for loop, _ in read)
    return reached, -min(block for loop, block in read if loop == reached)


def _values(expression) -> tuple:
    """The parts of ``expression`` that address: all of them, but for a select its values alone. A select's test
    says which of its values stands, not where, so an argument under a mask stands where what it selects stands."""
    if isinstance(expression, TernaryExpression):
        return (expression.if_true, expression.if_false)
    return tuple(expression.children())


def _addressed(expression) -> set[str]:
    """The coordinates ``expression`` addresses with: every name it reads, a select's test left out."""
    if isinstance(expression, Var):
        return {expression.name}
    return {name for part in _values(expression) for name in _addressed(part)}


def _block(expression, loop: str) -> int | None:
    """The number of consecutive positions of ``loop`` over which ``expression`` is constant, read off its integer
    divisions: 1 where it addresses with the loop bare or under a remainder, the divisor where it reads the loop only
    through a quotient, and the least of its parts'. ``None`` where it does not address with the loop."""
    if isinstance(expression, Var):
        return 1 if expression.name == loop else None
    if isinstance(expression, BinaryExpression) and expression.op == "/" and isinstance(expression.right, Literal):
        inner = _block(expression.left, loop)
        divisor = expression.right.value
        return inner * divisor if inner is not None and isinstance(divisor, int) and divisor > 0 else inner
    blocks = [found for part in _values(expression) if (found := _block(part, loop)) is not None]
    return min(blocks) if blocks else None


def _readers(body: Body) -> tuple[tuple[Subroutine | None, Body, tuple], ...]:
    """Every scope of ``body`` a call can stand in, as the subroutine whose body it is (``None`` for ``body`` itself),
    its statements and the axes bound around it: ``body``, the body of each subroutine its calls reach, and then the
    seed of each recurrence among those with what that seed reaches."""
    found = list(definitions(body))
    for target in found:  # grows as it is walked: a seed's own calls reach subroutines, recurrences among them
        if isinstance(target.seed, Subroutine):
            found += [each for each in (target.seed, *definitions(target.seed.body)) if each not in found]
    return ((None, body, ()), *((target, target.body, target.axes) for target in found))


def step_parameter(target: Subroutine) -> int | None:
    """Where the step stands among the parameters of ``target``, a value of a step: the one parameter its own
    statements read the recurrence one step back from. ``None`` where they read it at no one such parameter."""
    names = [axis.name for axis in target.axes]
    steps = {_one_back(stmt.args[0]) for stmt in target.body.iter() if isinstance(stmt, Recur)}
    if len(steps) != 1:
        return None
    (step,) = steps
    return names.index(step.name) if isinstance(step, Var) and step.name in names else None


def stepped_at(body: Body, target: Subroutine) -> tuple[int, str, Subroutine, dict[int, Var]] | None:
    """Where the value of a step ``target`` is stored in ``body``: its step parameter's place, the loop of ``body`` that
    binds it, the recurrence its calls name, and the cells the loops around that loop bind (``cells_around``). ``None``
    where no one loop of ``body`` is the step of one recurrence its calls name, or a loop around it binds no one cell
    of every call."""
    position = step_parameter(target)
    named = [stmt for stmt in body.iter() if isinstance(stmt, Call) and stmt.target is target and stmt.recur is not None]
    steps = {stmt.args[position] for stmt in named} if position is not None else set()
    states = {stmt.recur for stmt in named}
    loops = [stmt for stmt in body.iter() if isinstance(stmt, Loop) and Var(stmt.axis.name) in steps]
    cells = [place for place in range(len(target.axes)) if place != position]
    bound = cells_around(body, loops[0], named, cells) if len(steps) == len(loops) == len(states) == 1 else None
    return None if bound is None else (position, loops[0].axis.name, next(iter(states)), bound)


def cut_subroutines(
    body: Body,
    cuts: dict[Subroutine, str],
    orders: dict[Subroutine, tuple[int | None, ...]] | None = None,
    *,
    in_place: frozenset[Subroutine] = frozenset(),
    last: frozenset[Subroutine] = frozenset(),
    parts: dict[Subroutine, tuple[Subroutine, tuple]] | None = None,
):
    """``body`` cut at every subroutine of ``cuts`` it reaches, each named with the workspace that holds its value:
    the piece that writes each workspace, and the rest of ``body`` reading them. ``orders`` gives, per subroutine,
    the order its parameters index the workspace in, where that is not their own; a ``None`` there is a size-one
    dimension, indexed at 0. A subroutine with no parameter is stored in one cell. ``parts`` names values that are
    some of the cells of another one, each with that one and the cell it is there (``parts_of``): where ``cuts`` stores
    that one, a call of the part loads its workspace.

    A recurrence's piece is the kernel of its steps: its workspace holds every step, and a read of it before the
    first step reads its seed, which is a workspace too where ``cuts`` names it. A recurrence of ``last`` is read
    at its last step alone: its workspace has no step, and each step stores over the one before. A recurrence of
    ``in_place`` is its storing kernel: its workspace is its state, which its body reads one step back where it reads
    itself. Its piece runs as many rounds as the longest loop of ``body`` that reads the state one step back from its
    own coordinate, so the two are one loop: nothing reads the state of the last round of such a loop, so the
    recurrence may have a step less.

    A value of a step (``Subroutine.open``) of ``cuts`` has no piece either: it reads its recurrence a step back, so
    it cannot run ahead of the steps. It is stored in the loop of ``body`` that is the step of the recurrence its
    calls name, at the head of that loop, by one call that names the recurrence; every call of it, the one in the
    recurrence's own step too, reads the workspace."""
    orders, parts = orders or {}, parts or {}
    rounds: dict[Subroutine, int] = {}
    for loop in body.loops:
        if in_place and loop.axis.extent.is_static and not loop.is_reduce:
            for stmt in Body((loop,)).iter_of_type(Call):
                if stmt.target in in_place and _one_back(stmt.args[0]) == Var(loop.axis.name):
                    rounds[stmt.target] = max(rounds.get(stmt.target, 0), loop.axis.extent.as_static())

    def held_at(target: Subroutine) -> tuple[int, str, Subroutine, dict[int, Var]]:
        if (found := stepped_at(body, target)) is None:
            raise ValueError(
                f"the value of a step {target.name!r} is stored where one loop of the kernel is the step of the one "
                "recurrence its calls name, and each loop around it binds one cell of every call"
            )
        return found

    held = {target: held_at(target) for target in cuts if target.open}

    def stored_at(target: Subroutine, at: tuple) -> tuple:
        return workspace_cell(at, orders.get(target), target in last)

    def read(stmt: Statement, own: Subroutine | None = None):
        if isinstance(stmt, Recur):
            return (Load((stmt.name,), cuts[own], stored_at(own, stmt.args)),) if own in in_place else stmt
        if not isinstance(stmt, Call):
            return stmt
        workspace = cuts.get(stmt.target)
        if workspace is not None and stmt.target.seed is not None and stmt.target not in in_place:
            return stored_step(stmt, workspace)
        if workspace is not None:
            return (Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),)
        whole, cell = parts.get(stmt.target, (None, ()))
        if whole in cuts:
            given = Sigma(dict(zip(stmt.target.params, stmt.args, strict=True)))
            return (Load((stmt.name,), cuts[whole], stored_at(whole, tuple(given.apply(at) for at in cell))),)
        return (stmt.replace(target=reading[stmt.target], recur=stmt.recur and reading[stmt.recur]),)

    def stored_step(stmt: Call, workspace: str) -> tuple[Statement, ...]:
        """A read of a recurrence's workspace: the step it names, and its seed where that is before the first. A
        call at a number is of a step it has: the normal form reads the seed at one before the first."""
        step, cell, seed = stmt.args[0], stmt.args[1:], stmt.target.seed
        if isinstance(step, (Var, Literal)) or stmt.target in last:
            return (Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),)
        seed = (Let(f"{stmt.name}__seed", seed),) if isinstance(seed, Literal) else read(Call(f"{stmt.name}__seed", seed, cell))
        started = BinaryExpression("<=", Literal(0, "int"), step)
        at = (TernaryExpression(started, step, Literal(0, "int")), *cell)
        held = f"{stmt.name}__step"
        chosen = Select(name=stmt.name, branches=(SelectBranch(held, started), SelectBranch(f"{stmt.name}__seed", Literal(True, "bool"))))
        return (Load((held,), workspace, stored_at(stmt.target, at)), *seed, chosen)

    def stored_seed(seed: Subroutine) -> Subroutine:
        """What a recurrence's piece starts from: the workspace that holds its seed, or the seed over workspaces, or
        the number it is."""
        if isinstance(seed, Literal):
            return seed
        if seed not in cuts:
            return reading[seed]
        at = tuple(Var(axis.name) for axis in seed.axes)
        return Subroutine(f"{cuts[seed]}__seed", seed.axes, Body((Load(("seed",), cuts[seed], stored_at(seed, at)),)), "seed")

    # Each subroutine with the cut values its body calls, and itself where it is a recurrence, read from their
    # workspaces.
    reading: dict[Subroutine, Subroutine] = {}
    for target in body.reached():
        seed = None if target in in_place or target.seed is None else stored_seed(target.seed)
        stmts = target.body.map(lambda stmt, own=target: read(stmt, own))
        reading[target] = Subroutine(target.name, target.axes, stmts, target.result, seed)

    def held_step(target: Subroutine) -> tuple[Statement, ...]:
        """The value of a step ``target`` at the step its loop is at, over the cells no loop around that one binds,
        stored in its workspace."""
        position, loop, state, bound = held[target]
        workspace = cuts[target]
        cells = {
            place: Axis(f"{workspace}__cell{place}", axis.extent)
            for place, axis in enumerate(target.axes)
            if place != position and place not in bound
        }
        at = tuple(Var(cells[place].name) if place in cells else bound.get(place, Var(loop)) for place in range(len(target.axes)))
        value = f"{workspace}__value"
        stmts: tuple[Statement, ...] = (
            Call(value, reading[target], at, recur=reading[state]),
            Write(workspace, stored_at(target, at), (value,)),
        )
        for place in reversed([place for place in orders.get(target, range(len(target.axes))) if place in cells]):
            stmts = (Loop(cells[place], stmts),)
        return stmts

    def placed(stmts: Body, first: dict[str, tuple[Statement, ...]]) -> Body:
        """``stmts`` with, in each loop ``first`` names, its statements at the head."""
        out = []
        for stmt in stmts:
            if nested := stmt.nested():
                stmt = stmt.with_bodies(tuple(placed(child, first) for child in nested))
            if isinstance(stmt, Loop) and stmt.axis.name in first:
                stmt = stmt.with_bodies((Body((*first[stmt.axis.name], *stmt.body)),))
            out.append(stmt)
        return Body(tuple(out))

    rest = body.map(read)
    # A value of a step is stored at the head of its loop, ahead of everything that reads it, another such value among
    # them. Several may share a loop.
    first: dict[str, tuple[Statement, ...]] = {}
    for target in definitions(body):
        if target in held:
            first[held[target][1]] = (*first.get(held[target][1], ()), *held_step(target))
    if first:
        rest = placed(rest, first)
    own = {
        workspace: storing_value(reading[target], workspace, orders.get(target), target in last, rounds.get(target, 0))
        for target, workspace in cuts.items()
        if target in reading and target not in held
    }
    return own, rest


def workspace_cell(at: tuple, order: tuple[int | None, ...] | None = None, last: bool = False) -> tuple:
    """Where a workspace holds the value a subroutine has at ``at``: its coordinates in ``order``, as
    :func:`cut_subroutines` reads one. With ``last`` the first, a recurrence's step, has no place in it."""
    layout = (position for position in (range(len(at)) if order is None else order) if position != 0 or not last)
    return tuple(Literal(0, "int") if position is None else at[position] for position in layout) or (Literal(0, "int"),)


def storing_value(
    target: Subroutine,
    workspace: str,
    order: tuple[int | None, ...] | None = None,
    last: bool = False,
    rounds: int = 0,
) -> Body:
    """The nest that stores the value of ``target`` over its parameters in ``workspace``, its loops and the
    workspace's coordinates in ``order`` (:func:`workspace_cell`). Where ``rounds`` is more than the first parameter's
    extent, its loop runs so many, and each round past the last takes the last again: it reads nothing the value does
    not. The nest stores every cell of the box, which may hold cells no call reads (:func:`clamped`)."""
    axes, at, value = list(target.axes), tuple(Var(axis.name) for axis in target.axes), f"{workspace}__value"
    taken = at
    if axes and axes[0].extent.is_static and rounds > (steps := axes[0].extent.as_static()):
        axes[0] = Axis(axes[0].name, rounds)
        within = BinaryExpression("<", at[0], Literal(steps, "int"))
        taken = (TernaryExpression(within, at[0], Literal(steps - 1, "int")), *at[1:])
    stmts: tuple[Statement, ...] = (Call(value, target, taken), Write(workspace, workspace_cell(at, order, last), (value,)))
    for position in reversed(range(len(at)) if order is None else order):
        if position is not None:
            stmts = (Loop(axes[position], stmts),)
    return Body(stmts)


def clamped(body: Body, shapes: dict[str, tuple[Expression, ...]], stored: Collection[str]) -> Body:
    """``body`` with each value it stores in a buffer of ``stored`` loading inside its buffers. Such a value is stored
    over its box (:func:`storing_value`), which may hold cells no call reads, and there an index may leave its buffer:
    three rows of nine blocks hold the row before the first block. Each entry of a load's index that the loops around
    can take out of the extent ``shapes`` gives its buffer on that axis is clamped into it (:func:`_inside`), so such
    a cell holds what loads inside the buffers give, and nothing reads it. A read of a recurrence, which a value of a
    step makes, is clamped into the recurrence's cells the same way; its step is no cell, since a recurrence is read
    at a step it has or, before the first, at its seed. An entry that reads no coordinate takes there a value it takes
    where a call reads: a number, a size, or a value a buffer holds, which the kernel reads as it finds it. A value
    with nothing to clamp stays as it is; one with a clamped read is written out, as forming the kernel reads the
    call."""

    def walk(stmts: Body, loops: tuple[Loop, ...], within: bool) -> Body:
        values = {stmt.values[0] for stmt in stmts if isinstance(stmt, Write) and stmt.output in stored}
        out: list[Statement] = []
        for stmt in stmts:
            if isinstance(stmt, Call) and stmt.name in values:
                written = expand_calls(Body((stmt,)))
                bounded = walk(written, loops, True)
                out.extend((stmt,) if bounded == written else bounded)
            elif isinstance(stmt, Load) and within and stmt.input in shapes:
                # One entry is a flat index into the buffer, as an address reads it (``flat_index``).
                shape = shapes[stmt.input]
                flat = reduce(partial(BinaryExpression, "*"), shape, Literal(1, "int")).simplify(SimplifyCtx.empty())
                extents = shape if len(stmt.index) == len(shape) else (flat,)
                index = tuple(_inside(entry, extent, loops) for entry, extent in zip(stmt.index, extents, strict=False))
                out.append(stmt.replace(index=index))
            elif isinstance(stmt, Call) and within and stmt.target.seed is not None:
                cells = (_inside(arg, axis.extent.expression, loops) for arg, axis in zip(stmt.args[1:], stmt.target.axes[1:], strict=True))
                out.append(stmt.replace(args=(stmt.args[0], *cells)))
            elif nested := stmt.nested():
                inner = (*loops, stmt) if isinstance(stmt, Loop) else loops
                out.append(stmt.with_bodies(tuple(walk(child, inner, within) for child in nested)))
            else:
                out.append(stmt)
        return Body(tuple(out))

    return walk(body, (), False)


def _inside(entry: Expression, extent: Expression, loops: tuple[Loop, ...]) -> Expression:
    """``entry``, an index along an axis of ``extent`` under ``loops``, clamped into ``0..extent`` on each side the
    loops can take it past. A side holds where the ranges of the coordinates decide it, or where the bounds the loops
    put on them, their extents and ranges, leave no point past it: a size the extent and a coordinate share, or a range
    that starts at another coordinate."""
    if not entry.free_vars() & {loop.axis.name for loop in loops}:
        return entry
    ctx = reduce(extend_simplify_ctx, (loop.axis for loop in loops), SimplifyCtx.empty())
    bounds = []
    for loop in loops:
        at = Var(loop.axis.name)
        bounds += [BinaryExpression("<=", Literal(0, "int"), at), BinaryExpression("<", at, loop.axis.extent.expression)]
        if loop.range is not None:
            bounds += [BinaryExpression("<=", loop.range[0], at), BinaryExpression("<", at, loop.range[1])]
    coordinates = {name for bound in bounds for name in bound.free_vars()}
    held, _ = IntegerPolyhedron.of(reduce(partial(BinaryExpression, "&&"), bounds), coordinates)
    zero, last = Literal(0, "int"), BinaryExpression("-", extent, Literal(1, "int")).simplify(SimplifyCtx.empty())
    sides = (
        (BinaryExpression("<", entry, extent), BinaryExpression("<=", extent, entry), last),
        (BinaryExpression("<=", zero, entry), BinaryExpression("<", entry, zero), zero),
    )
    out = entry
    for side, past, edge in sides:
        told = side.simplify(ctx)
        if not (isinstance(told, Literal) and told.value) and not held.refutes(past):
            out = TernaryExpression(side, out, edge)
    return out


def in_step(target: Subroutine, args: tuple) -> tuple | None:
    """The coordinates a call of the recurrence ``target`` at ``args`` runs its step at, where every argument is a
    coordinate of its own (``0`` on a size-one axis), the step's maybe some steps back: the call reads what the step
    at those coordinates stores."""
    step = args[0] if args else None
    if isinstance(step, BinaryExpression) and step.op == "-" and isinstance(step.right, Literal):
        step = step.left
    at = (step, *args[1:]) if step is not None else ()
    names = [arg.name for arg in at if isinstance(arg, Var)]
    unit = all(isinstance(arg, Var) or (arg == Literal(0, "int") and axis.extent == 1) for arg, axis in zip(at, target.axes, strict=True))
    return at if at and unit and len(set(names)) == len(names) else None


def nest_of(stmt: Statement) -> tuple[list[Loop], list[tuple[Statement, ...]]]:
    """The loops of the nest ``stmt`` is the outermost loop of, one inside the other, and per loop but the last what
    stands in it ahead of the next one. Placement holds values between two loops of a nest, a value of the outer
    loop alone or a reduction: the nest goes on through them, and ends at a loop of the nest that holds a store or
    another loop of its own ahead of the next."""
    chain: list[Loop] = []
    held: list[tuple[Statement, ...]] = []
    inner = stmt
    while isinstance(inner, Loop):
        chain.append(inner)
        *before, last = inner.body or (None,)
        values = all(not (isinstance(each, Loop) and not each.is_reduce) and not Body((each,)).writes for each in before)
        if not isinstance(last, Loop) or last.is_reduce or not values:
            break
        held.append(tuple(before))
        inner = last
    return chain, held


def stored_in_place(body: Body) -> tuple[Body, dict[str, Subroutine]]:
    """The storing kernel of ``body``, its nests over the loops they share, and the seeds (``storing_nests``)."""
    nests, seeds = storing_nests(body)
    return (over_shared_loops(nests, seeds), seeds) if seeds else (nests, seeds)


def over_shared_loops(nests: Body, states: Collection[str]) -> Body:
    """``nests`` written out, the loops two of them share one loop. The nest of a state's steps then stands in one loop
    with what reads the state: a read of the cell its scope has just stored is the value stored there."""
    # Each nest is written out alone: two that wait on each other stand behind their stores only over one loop.
    apart = Body(tuple(stmt for nest in nests for stmt in written_out(Body((nest,)))))
    # The join of the states' nests gives an order the kernel may run in; from there every loop is shared that may be.
    shared = written_out(loops_shared(written_out(_side_by_side_as_one(_behind_their_stores(apart), states))))

    def scope(stmts: Body, stored: dict[tuple, str]) -> Body:
        stored, out = dict(stored), []
        for stmt in stmts:
            if nested := stmt.nested():
                stmt = stmt.with_bodies(tuple(scope(child, stored) for child in nested))
            elif isinstance(stmt, Load) and (stmt.input, stmt.index) in stored:
                stmt = Assign(stmt.name, Var(stored[stmt.input, stmt.index]))
            elif isinstance(stmt, Write) and stmt.output in states:
                stored[stmt.output, stmt.index] = stmt.value
            out.append(stmt)
        return Body(tuple(out))

    read = scope(shared, {})
    return shared if read == shared else written_out(copies_read_through(read))


def loops_apart(body: Body) -> Body:
    """``body`` with its loops named for a reader that keeps one table of loops for the kernel: one name, one extent.

    A loop's name is its nest's own in Loop IR, and fusion stands the nests of a region side by side, so a kernel may
    hold a loop of 40 and a loop of 12 under one name. A term reads a coordinate by its name alone, and the lifted
    kernel holds one extent for it (``TileOp.axes``). So a loop takes a new name where a loop around it holds its own,
    or a loop of another extent anywhere ahead of it. A loop that folds nothing takes one also where a loop beside it
    holds its own: each is a sweep of its own stores. Two loops of one extent in two nests keep one name, the
    coordinate their stores may share. The exact identity of a body reads which loops share a name, so a kernel keeps
    the body it was given and a reader names the loops where it reads them."""
    held: dict[str, Dim] = {}
    values = body.defined | body.free

    def named(stmts: Body, around: frozenset[str]) -> Body:
        out: list[Statement] = []
        beside = around
        for stmt in stmts:
            if isinstance(stmt, Loop):
                name, extent = stmt.axis.name, stmt.axis.extent
                taken = around if stmt.is_reduce else beside
                if name in taken or held.get(name, extent) != extent:
                    # The name of a value, or of a loop inside this one, would read as that where this loop is read.
                    taken |= values | stmt.body.axis_names
                    tried = (f"{name}_{count}" for count in itertools.count(1))
                    new = next(each for each in tried if each not in taken and held.get(each, extent) == extent)
                    stmt, name = stmt.rename({name: new}), new
                held[name] = extent
                beside |= {name}
                stmt = stmt.replace(body=named(stmt.body, around | {name}))
            elif nested := stmt.nested():
                stmt = stmt.with_bodies(tuple(named(child, around) for child in nested))
            out.append(stmt)
        return Body(tuple(out))

    return named(body, frozenset())


def copies_read_through(body: Body, values: Collection[str] | None = None) -> Body:
    """``body`` with each reader of a copy reading what it copies: a definition that is one of ``values`` (those ``body``
    defines) at no type of its own is no operation, and a term reads a load it names a second time as the load. A copy
    stays where a statement after it binds either name again: a running state copied ahead of its update."""
    values = body.defined if values is None else values
    last = {name: at for at, stmt in enumerate(body) for name in Body((stmt,)).defined}
    out: list[Statement] = []
    copied: dict[str, str] = {}
    for at, stmt in enumerate(body):
        stmt = stmt.rename(copied) if copied else stmt
        if isinstance(stmt, Assign) and stmt.dtype is None and isinstance(stmt.value, Var) and stmt.value.name in values:
            if last[stmt.name] == at and last.get(stmt.value.name, at) <= at:
                copied[stmt.name] = stmt.value.name
                continue
        out.append(stmt.with_bodies(tuple(copies_read_through(child, values) for child in stmt.nested())) if stmt.nested() else stmt)
    return Body(tuple(out))


def _side_by_side_as_one(body: Body, states: Collection[str]) -> Body:
    """``body``, the nests of ``states`` and of what reads them, with each loop run as one with the loop right ahead of
    it, at any depth, where the two take the same trips and may: neither carries a fold, the two store no buffer in
    common, and every load of the one loop stands behind the store of its cell. A loop over the steps of a state runs
    as one with a loop over steps alone: one over its cells may be as long, and is no such loop.

    ``loops_shared`` does not do this. It reads a kernel that may run as it is written, and two nests that wait on
    each other a step back, a state and a value kept of its step, may run in neither order until they are one loop."""
    out: list[Statement] = []
    for stmt in body:
        spellings = _steps_outermost(stmt, states) if out else ()
        one = next((one for spelled in spellings if (one := _as_one(out[-1], spelled, states)) is not None), None)
        if one is None:
            out.append(stmt)
        else:
            out[-1] = one

    def inside(stmt: Statement) -> Statement:
        nested = stmt.nested()
        return stmt.with_bodies(tuple(_side_by_side_as_one(child, states) for child in nested)) if nested else stmt

    return Body(tuple(map(inside, out)))


def _steps_outermost(stmt: Statement, states: Collection[str]) -> Iterator[Statement]:
    """``stmt``, then the nest it is with a loop over the steps it reads a state at outermost, as the nest that stores
    the state has it. Every store keeps the order it fills a cell in: of the loop that moves and each loop it moves
    over, one is an entry of the store's index."""
    yield stmt
    chain, held = nest_of(stmt)
    steps = _steps(stmt, states)
    for at, moved in enumerate(chain):
        over = chain[:at]
        named = [{entry.name for entry in write.index if isinstance(entry, Var)} for write in moved.body.writes]
        if not at or moved.is_reduce or moved.axis.name not in steps:
            continue
        if any(not {moved.axis.name, loop.axis.name} & names for loop in over for names in named):
            continue
        body = moved.body
        for loop, before in zip(reversed(over), reversed(held[:at]), strict=True):
            body = Body((loop.replace(body=Body((*before, *body))),))
        yield moved.replace(body=body)


def _steps(stmt: Statement, states: Collection[str]) -> set[str]:
    """The coordinates ``stmt`` reads or stores ``states`` at a step of."""
    body = Body((stmt,))
    at = [load.index[0] for load in body.loads if load.input in states]
    at += [write.index[0] for write in body.writes if write.output in states]
    return {name for step in at for name in step.free_vars()}


def _as_one(first: Statement, second: Statement, states: Collection[str]) -> Loop | None:
    """The two loops as one over ``first``'s coordinate, the statements of ``second`` last and under names of their
    own, or ``None`` where they are no two loops that may run as one."""
    if not (isinstance(first, Loop) and isinstance(second, Loop)) or first.is_reduce or second.is_reduce:
        return None
    if second.replace(axis=first.axis, body=first.body) != first or second.axis.extent != first.axis.extent:
        return None
    if (first.axis.name in _steps(first, states)) != (second.axis.name in _steps(second, states)):
        return None
    ahead, behind = Body((first,)), Body((second,))
    # Two loops that store one buffer run in the order given: nothing says they fill other cells, and as one loop the
    # second would store a cell ahead of a later trip of the first.
    if set(ahead.buffers[1]) & set(behind.buffers[1]):
        return None
    held = {*ahead.defined, *ahead.axis_names}
    if held & behind.free:
        return None
    own = {*behind.defined, *behind.axis_names} - {second.axis.name}
    taken = held | ahead.free | behind.free | own
    names = {second.axis.name: first.axis.name}
    for name in sorted(own & (held | ahead.free)):
        names[name] = next(fresh for count in itertools.count(1) if (fresh := f"{name}__{count}") not in taken)
        taken.add(names[name])
    one = first.replace(body=_behind_their_stores(Body((*first.body, *second.rename(names).body)), first))
    return one if _loads_behind_stores(one) else None


def _loads_behind_stores(loop: Loop) -> bool:
    """Whether every load of ``loop`` stands behind the store of its cell. What a kernel owes its loads is asked in one
    place, the writer's: it refuses a kernel that does not."""
    try:
        written_out(Body((loop,)))
    except ValueError:
        return False
    return True


def _behind_their_stores(nests: Body, around: Loop | None = None) -> Body:
    """``nests``, given in no order, each behind the nests that store a buffer it loads or bind a name it reads, and in
    the order given where it waits on none. In the trips of ``around`` one waits on another only where it loads a cell
    that one stores in the same trip: a state read a step back is there already. A kernel runs in the order it is
    written, and the normal form refuses one that loads a cell ahead of its store; so the order is made here, where
    the nests are. Nests that wait on each other stand as given, for that refusal."""
    read = [Body((stmt,)) for stmt in nests]

    def loads_from(each: Body, behind: Body) -> bool:
        if not set(behind.buffers[1]) & set(each.buffers[0]):
            return False
        return around is None or not _loads_behind_stores(around.replace(body=Body((*each, *behind))))

    waits = [
        {
            other
            for other, behind in enumerate(read)
            if other != at and (loads_from(each, behind) or (other < at and behind.defined & each.free))
        }
        for at, each in enumerate(read)
    ]
    order: list[int] = []
    while len(order) < len(read):
        ready = next((at for at in range(len(read)) if at not in order and waits[at] <= set(order)), None)
        if ready is None:
            return nests
        order.append(ready)
    return Body(tuple(nests[at] for at in order))


def storing_nests(body: Body) -> tuple[Body, dict[str, Subroutine]]:
    """``body``, a kernel written out (``written_out``), with each recurrence as its storage says. It is read as it
    is given: a reader that rewrote the written-out kernel keeps its spelling. Every recurrence ``body`` reaches is read
    from a state of its own, named as the recurrence (a second one of that name, over other buffers, with its number
    after the name): the recurrence's steps are one nest over its steps and cells that stores the state, and every
    call, and every read of the recurrence in its own body, reads the state. The nests are given in no order: each
    stands behind what it reads once they are over the loops they share. The state's seed (``Subroutine.seed``) is
    what a read finds before the first step: the second value, by state, each reading the states of the recurrences it
    calls, over the state's cells in the order the state is stored at. A state is stored at its step, then at its cells
    in the order the kernel's walk reaches them (``walk_orders``), which is no order of the recurrence's parameters. A
    value of a step is computed where it is read (``steps_written_out``): in the step it reads the state, like the
    step."""
    body = steps_written_out(body)
    # Two recurrences of one content over other buffers share a name: each has a state of its own all the same.
    cuts: dict[Subroutine, str] = {}
    for target in recurrences(body):
        alike = sum(other.name == target.name for other in cuts)
        cuts[target] = f"{target.name}_{alike + 1}" if alike else target.name
    if not cuts:
        return body, {}
    in_place = frozenset(cuts)
    # A state is stored at the step, then at its cells as the kernel walks them: the layout every stored value has.
    orders = {target: (0, *(position for position in order if position)) for target, order in walk_orders(body, tuple(cuts)).items()}
    ahead, rest = cut_subroutines(body, cuts, orders, in_place=in_place)
    # Each nest is expanded alone, among its own loops; the normal form of the whole then shares what two nests hold.
    nests = Body((*(stmt for piece in ahead.values() for stmt in expand_calls(piece)), *expand_calls(rest)))

    def over_states(target: Subroutine) -> Subroutine:
        """The seed of ``target`` reading the states, over the state's cells in the order the store keeps them, or the
        number it is."""
        seed = target.seed
        if isinstance(seed, Literal):
            return seed
        at = tuple(Var(axis.name) for axis in seed.axes)
        _, (call,) = cut_subroutines(Body((Call(seed.result, seed, at),)), cuts, orders, in_place=in_place)
        stored = call.target
        cells = tuple(stored.axes[position - 1] for position in orders.get(target, range(len(target.axes)))[1:])
        return stored if cells == stored.axes else Subroutine(stored.name, cells, stored.body, stored.result)

    seeds = {name: over_states(target) for target, name in cuts.items()}
    return nests, seeds


def seeds_stored(nests: Body, seeds: dict[str, Subroutine]) -> Body:
    """``nests``, the storing nests of the states ``seeds`` names (``storing_nests``), behind a nest a state that stores
    its seed, written out, in the state's own buffer at the step ahead of the first. The seed is stored over the state's
    cells in the order its store keeps them."""
    cells: dict[str, tuple[Axis, ...]] = {}
    for write, scope in BodyAnalysis.from_body(nests).writes:
        if write.output in seeds:
            # The cells of a state are the loops it is stored at.
            cells[write.output] = tuple(next(axis for axis in scope.enclosing if cell == Var(axis.name)) for cell in write.index[1:])
    stmts: list[Statement] = []
    for name, seed in seeds.items():
        at = tuple(Var(axis.name) for axis in cells[name])
        read = Let(f"{name}__seed", seed) if isinstance(seed, Literal) else Call(f"{name}__seed", seed, at)
        fill: tuple[Statement, ...] = (read, Write(name, (Literal(-1, "int"), *at), (f"{name}__seed",)))
        for axis in reversed(cells[name]):
            fill = (Loop(axis, fill),)
        # The normal form names the fill's statements its own way; the state's name keeps what the fill defines and
        # the loops it binds apart from the body's. What it reads of the outside, a symbolic size, keeps its name.
        written = written_out(Body(fill))
        own = {*written.defined, *(stmt.axis.name for stmt in written.iter() if isinstance(stmt, Loop))}
        stmts += [stmt.rename(lambda each, name=name, own=own: f"{each}__{name}" if each in own else each) for stmt in written]
    return Body((*stmts, *nests))


def seeded(nests: Body, seeds: dict[str, Subroutine]) -> tuple[Body, dict[str, tuple]]:
    """The storing kernel of the states ``seeds`` names, their seeds stored (``seeds_stored``), written out over the
    loops its nests share, and the extents of each state's buffer. The buffer has one slot ahead of the first step,
    which holds the seed: the slot of step ``k + 1`` holds the state after step ``k``. So a step loads the slot at its
    own coordinate and stores the next one. A read of a step before the first, two steps back or more, reads the
    seed's slot.

    A kernel reads its states this way where it runs their steps itself, among its other statements: the host runner,
    and a kernel whose steps are loops of its term. A buffer has a slot for every step the kernel's loop runs, which
    may be more than the recurrence has."""
    extents: dict[str, tuple] = {}
    for write, scope in BodyAnalysis.from_body(nests).writes:
        if write.output in seeds and write.index[0] != Literal(-1, "int"):
            # A state of one step is stored at ``0``, under no loop of its own.
            sizes = {axis.name: axis.extent for axis in scope.enclosing}
            steps, *cells = (sizes.get(at.name, 1) if isinstance(at, Var) else 1 for at in write.index)
            extents[write.output] = (steps + 1, *cells)

    def slot(stmt: Statement) -> Statement:
        """A read or a store of a state at the slot that holds its step: one past it. A read of a step that may be
        before the first, two steps back or more, reads the seed's slot there: every step before the first is the
        seed."""
        if (isinstance(stmt, Load) and stmt.input in seeds) or (isinstance(stmt, Write) and stmt.output in seeds):
            at = next_step(stmt.index[0])
            if isinstance(stmt, Load) and _may_be_negative(at):
                started = BinaryExpression("<=", Literal(0, "int"), at)
                at = Literal(max(at.value, 0), "int") if isinstance(at, Literal) else TernaryExpression(started, at, Literal(0, "int"))
            return stmt.replace(index=(at, *stmt.index[1:]))
        return stmt

    return over_shared_loops(nests.map(slot), seeds), extents


def _may_be_negative(at: Expression) -> bool:
    """Whether ``at``, affine in loop coordinates (each 0 or more), is below 0 somewhere: its number is, or a
    coordinate takes away from it."""
    found = affine_form(at, at.free_vars())
    if found is None:
        return False
    anchor = found[0].simplify(SimplifyCtx.empty())
    return (isinstance(anchor, Literal) and anchor.value < 0) or any(coefficient < 0 for coefficient in found[1].values())


def next_step(step: Expression) -> Expression:
    """The step after ``step``, a number or a coordinate some steps on, as the normal form spells it."""
    found = affine_form(step, step.free_vars())
    anchor = None if found is None else found[0].simplify(SimplifyCtx.empty())
    if not isinstance(anchor, Literal) or len(found[1]) > 1 or set(found[1].values()) - {1}:
        return step + Literal(1, "int")
    after = Literal(int(anchor.value) + 1, "int")
    if not found[1]:
        return after
    (name,) = found[1]
    return Var(name) if after.value == 0 else BinaryExpression("+" if after.value > 0 else "-", Var(name), Literal(abs(after.value), "int"))


def recurrence(body: Body, state: str, seed: Subroutine) -> Body:
    """``body``, which stores ``state`` at a step and its cell and reads it one step back, as a recurrence: the value
    it stores outlined into a subroutine over the step and the cell, with ``seed`` before the first step, which
    reads itself where ``body`` read ``state``; every other read of ``state`` a call of it, and the store gone. The
    inverse of reading a recurrence's storing kernel (``cut_subroutines`` with the recurrence cut in place)."""
    stored, _ = stored_value(body, state)
    (write,) = (write for write in body.writes if write.output == state)

    def own(stmt: Statement) -> Statement:
        return Recur(stmt.name, stmt.index) if isinstance(stmt, Load) and stmt.input == state else stmt

    target = canonical_subroutine(Subroutine(state, stored.axes, expand_calls(stored.body).map(own), stored.result, seed))
    value = f"{write.values[0]}__steps"

    called = []

    def call(stmt: Statement) -> Statement | tuple[Statement, ...]:
        if isinstance(stmt, Load) and stmt.input == state:
            return Call(stmt.name, target, stmt.index)
        if not isinstance(stmt, Write) or write.values[0] not in stmt.values:
            return stmt
        # The call stands ahead of the first store of the value, in the scope of the state's store.
        first = () if called else (Call(value, target, write.index),)
        called.append(stmt)
        if stmt is write:
            return first
        return (*first, stmt.replace(values=tuple(value if name == write.values[0] else name for name in stmt.values)))

    return body.map(call).pruned(())


def typed(body: Body, types: dict) -> Body:
    """``body`` with each load of a buffer of ``types`` that says no type saying that one, at any depth and in every
    subroutine it reaches."""

    def visit(stmt: Statement) -> Statement:
        if not isinstance(stmt, Load) or stmt.input not in types:
            return stmt
        if stmt.dtype not in (None, types[stmt.input]):
            raise ValueError(f"the load of {stmt.input!r} says {stmt.dtype}, and its buffer is {types[stmt.input]}")
        return stmt if stmt.dtype is not None else stmt.replace(dtype=types[stmt.input])

    return body.map_reached(lambda target: target.with_body(target.body.map(visit))).map(visit)


def joined(
    loops: dict[str, Body],
    edges: dict[tuple[str, str], tuple[str, str]],
    roots: tuple[tuple[str, str], ...],
) -> Body:
    """The loops of a region as one body. The value a loop stores is a subroutine over the cells it stores
    (``stored_subroutine``: the normal form writes it out at once, so it is given no canonical parameters and no
    name), and a load of a buffer another loop of the region stores is a call of it at the cell the load names.
    ``edges`` says which loads those are, ``(loop, buffer)`` to the loop and the output that stores it.
    ``roots`` are the stores the body keeps, ``(loop, output)``: each root loop stands in the body as it is, with
    its reads of the other loops calls, a recurrence's step and seed among them. Nothing is written out where it is
    read and the roots stand side by side: what stays a subroutine, and which loops the roots share, are the normal
    form's to say."""
    # Each loop names its values its own way, and the roots stand in one body: a loop's values are spelled apart.
    loops = {
        tag: Body(stmt.rename({name: f"{name}__{at}" for name in body.defined}) for stmt in body)
        for at, (tag, body) in enumerate(loops.items())
    }
    members: dict[str, Body] = {}
    values: dict[tuple[str, str], tuple[Subroutine, tuple[Expression, ...]]] = {}

    def member(tag: str) -> Body:
        """Loop ``tag``, and each subroutine it reaches, with each read of another loop of the region a call."""
        if tag not in members:
            read = partial(called, tag)
            members[tag] = loops[tag].map_reached(lambda target: target.with_body(target.body.map(read))).map(read)
        return members[tag]

    def called(tag: str, stmt: Statement) -> Statement:
        if not isinstance(stmt, Load) or (tag, stmt.input) not in edges:
            return stmt
        target, last = value(*edges[tag, stmt.input])
        return Call(stmt.name, target, (*stmt.index, *last))

    def value(tag: str, output: str) -> tuple[Subroutine, tuple[Expression, ...]]:
        key = (tag, output)
        if key not in values:
            values[key] = stored_value(member(tag), output)
        return values[key]

    # A loop is made after the loops it reads, each in its turn: a chain of a thousand loops is no thousand calls deep.
    reads: dict[str, set[str]] = {tag: set() for tag in loops}
    for (tag, _), (origin, _) in edges.items():
        reads[tag].add(origin)
    reached = _reached(reads, [tag for tag, _ in roots if tag in loops])
    for tag in TopologicalSorter({tag: reads[tag] for tag in loops if tag in reached}).static_order():
        member(tag)

    nests: list[Statement] = []
    for tag in dict.fromkeys(tag for tag, _ in roots):
        if tag not in loops:
            raise NotSupported(f"root names unknown loop {tag!r}")
        kept = tuple(output for root, output in roots if root == tag)
        for output in kept:
            stored_at(loops[tag], output)
        nests.extend(storing(member(tag), kept))
    return _named_once(Body(tuple(nests)))


def _named_once(body: Body) -> Body:
    """``body`` with each subroutine it reaches under a name of its own, where two of them share one.

    One definition bound to other buffers is another object of the same name, and the join turns each one's reads of
    the region into calls of the loops that store those buffers: the product of a tap and its weight, called once for
    each tap, becomes a product of other calls each time. They are other subroutines then, and a body defines a name
    once. The normal form writes them out and names what stays by its content, so the names hold only until then."""
    met: dict[str, set[Subroutine]] = {}

    def note(target: Subroutine) -> Subroutine:
        met.setdefault(target.name, set()).add(target)
        return target

    body.map_reached(note)
    shared = {name for name, held in met.items() if len(held) > 1}
    if not shared:
        return body
    count = itertools.count()

    def apart(target: Subroutine) -> Subroutine:
        if target.name not in shared:
            return target
        return Subroutine(f"{target.name}__{next(count)}", target.axes, target.body, target.result, target.seed)

    return body.map_reached(apart)


def _reached(reads: dict[str, set[str]], roots: Collection[str]) -> set[str]:
    """``roots`` and every loop they read, through any number of loops."""
    found: set[str] = set()
    pending = list(roots)
    while pending:
        tag = pending.pop()
        if tag not in found:
            found.add(tag)
            pending.extend(reads[tag])
    return found


def stored_at(body: Body, output: str) -> tuple[Write, Scope]:
    """The store of ``output`` in ``body``, a loop of a region, and the loops around it."""
    analysis = BodyAnalysis.from_body(body)
    found = next(((write, scope) for write, scope in analysis.writes if write.output == output), None)
    if found is None:
        raise NotSupported(f"no Write to {output!r}, only to {[write.output for write in body.writes]}")
    if analysis.observes_running_accumulator(*found):
        raise UnfusableStmt(f"the Write to {output!r} observes running accumulator {found[0].value!r}; ordered loop cannot be spliced")
    return found


def stored_value(body: Body, output: str) -> tuple[Subroutine, tuple[Expression, ...]]:
    """The value ``body`` stores to ``output`` as a subroutine over the cells of ``output``, and what its parameters
    after the cell are where the kernel ends: the loops around a store its index does not name store over the cell
    every trip, so a reader reads the last one (the state a recurrence that keeps its last state alone ends with)."""
    # The loop is read in its digits: a nest is one loop in the normal form, and a store that names one digit of it
    # stores over the cell at every value of the others, as it does over a loop its index does not name. The digits
    # are those the reads of the loop name. Where a load cuts the loop at places the store's cells do not stand on
    # (a row of fifteen read into rows of 256) the store's entries are no digits of those, and the loop is read as
    # it stands: the entries are its digits then.
    digits = loops_in_their_digits(body)
    found = _value_of_one_store(digits, output)
    if found is None and digits != body:
        found = _value_of_one_store(body, output)
    if found is None:
        raise NotSupported(f"the value stored to {output!r} is no subroutine over its cells: {stored_at(body, output)[0]}")
    return found


def _value_of_one_store(body: Body, output: str) -> tuple[Subroutine, tuple[Expression, ...]] | None:
    """``stored_value`` of a ``body`` that stores ``output`` once, ``None`` where the value is no subroutine over
    its cells."""
    write, scope = stored_at(body, output)
    around = {axis.name for axis in scope.enclosing}
    # An entry names one loop, or the loops whose digits spell its coordinate (``64 * a0 + a2``): which sums are
    # digits, and that no cell is left out or stored twice, is ``stored_subroutine``'s to say.
    named = {name for entry in write.index for name in entry.free_vars()}
    if not around.issuperset(named):
        raise NotSupported(f"{output!r} is not stored one value per cell: its index is {write.index}")
    if around - named and any(stmt is write for cond in body.iter_of_type(Cond) for stmt in Body((cond,)).iter()):
        raise RuntimeError(f"the store to {output!r} is over itself under a guard the last trip may skip")
    found = stored_subroutine(storing(body, (output,)), output)
    if found is None:
        return None
    target, _ = found
    last = (BinaryExpression("-", axis.extent.expression, Literal(1, "int")) for axis in target.axes[len(write.index) :])
    return target, tuple(last)


def storing(body: Body, outputs: Collection[str]) -> Body:
    """``body`` storing ``outputs`` alone, with what only its other stores read gone."""
    return body.map(lambda stmt: () if isinstance(stmt, Write) and stmt.output not in outputs else stmt).pruned(())
