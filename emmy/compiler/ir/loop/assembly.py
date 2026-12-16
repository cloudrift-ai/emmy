"""Body assembly for fusion: a region joined as one body, and a recurrence read from its storing kernel.

A region's loops are joined (``joined``): the value each stores is a subroutine and a load of another loop's buffer a
call of it, and the kernel's normal form says which stay. A reader that needs every operation reads the kernel with
each subroutine as its storage says (``stmt.written_out``, ``stored_in_place``). The worklist (``Splicer``) outlines
one loop's value, which a recurrence is formed from. It consumes analyses and edges, never graph nodes or LoopOps: the
splicer chooses graph regions and wraps the resulting Body in a validated LoopOp.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import cached_property
from graphlib import TopologicalSorter

from emmy.compiler.dim import Dim
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Expression, Literal, SimplifyCtx, TernaryExpression, Var, affine_form
from emmy.compiler.ir.loop.analysis import BodyAnalysis, Scope
from emmy.compiler.ir.loop.builder import BodyBuilder
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import (
    Accum,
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
    prepare_body,
    steps_written_out,
    stored_subroutine,
    written_out,
)
from emmy.utils import cached_method

logger = logging.getLogger(__name__)


class NotSupported(Exception):
    """Pattern not handled — caller converts to ``None`` return.

    Always raised with a human-readable reason: ``splice_loops`` logs
    ``type(exc).__name__: <reason>`` at DEBUG, so ``compile -vv`` shows
    *which* unsupported pattern a given producer→consumer edge hit (σ-solve
    failure, missing Write, scope shortfall, …) without re-instrumenting the
    splicer."""


class UnfusableStmt(NotSupported):
    """A region cannot be one kernel, and no smaller region is the answer. Two reasons reach it: the region written
    out multiplies its statements past the bound instead of sharing them (a chain of loops each read at several
    cells: a recurrence the roll did not find), and a Write that observes a running accumulator (a scan), whose
    order no merged body preserves. Raised, never folded into ``None``: fusion decides its regions before it joins
    them, so a region it cannot build is a compiler bug to fix."""


# Unified binding key: ``(origin, name, emit_scope, sigma.restrict(enclosing))``.
# ``emit_scope`` is where the stmt lands in the merged body; ``sigma`` is
# restricted to the stmt's own enclosing axis names — the only bindings that
# affect its rewrite (Load.index / Select.select) or its dep resolution.
_BindKey = tuple[str, str, Scope, Sigma]


@dataclass
class _Demand:
    """A pending dep in the worklist.

    ``bound_as`` is the fresh name the dep's def will bind in the merged
    body — allocated at queue time so callers can reference it without
    waiting for resolution.
    """

    name: str
    origin: str  # tag identifying which loop this def came from
    sigma: Sigma
    demand_scope: Scope
    bound_as: str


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


def over_subroutines(stmt: Call, over: Callable[[Subroutine], Subroutine]) -> Call:
    """``stmt`` with the subroutine it calls, and the recurrence it names (``Call.recur``), each what ``over`` gives
    for it; ``stmt`` itself where they are what they were."""
    target = over(stmt.target)
    recur = None if stmt.recur is None else over(stmt.recur)
    return stmt if target is stmt.target and recur is stmt.recur else stmt.replace(target=target, recur=recur)


def recurrences(*bodies: Body) -> tuple[Subroutine, ...]:
    """Every recurrence ``bodies`` reach, through steps and seeds, each after the ones it reads."""
    out: list[Subroutine] = []

    def visit(body: Body) -> None:
        for target in definitions(body):
            if target.seed is not None and target not in out:
                visit(target.seed.body)
                out.append(target)

    for body in bodies:
        visit(body)
    return tuple(out)


def fed(found: Collection[Subroutine]) -> set[Subroutine]:
    """The recurrences among ``found`` that another's step or seed reads."""
    return {each for target in found for each in recurrences(target.body, target.seed.body)}


def in_steps(body: Body) -> set[Subroutine]:
    """The recurrences ``body`` runs step by step, and no other recurrence reads. One of three holds of its calls:

    - one stands at a step of its own (``in_step``), and every other reads a step back from there, at any cell;
    - none does, and every one reads one step at one cell: the step runs where it is read (``read_at_one_cell``);
    - none does, and every one reads steps back along one loop of ``body``, at any cell: the step runs in that loop,
      after what reads it (``stepped_back``).

    A read steps back is of one step back: the storing kernel holds a state one step back and no further. A step
    runs where a call stands only outside every reduction of ``body``: a reduction holds no store. Any other
    recurrence is run over its cells ahead of what reads it."""
    calls = recurrence_calls(body)

    def folded(call: Call) -> bool:
        """Whether ``call`` stands in a reduction of ``body``."""
        return any(loop.is_reduce for loop in _around(body, call) or ())

    def one(target: Subroutine) -> bool:
        runs = {call.args for call in calls[target] if in_step(target, call.args) == call.args}
        if not runs:
            if read_at_one_cell(target, calls[target]):
                return not any(folded(call) for call in calls[target])
            return stepped_back(body, target, calls[target]) is not None
        step = next(iter(runs))[0]
        plain = [call for call in calls[target] if call.args in runs]
        return (
            len(runs) == 1
            and not any(map(folded, plain))
            and all(call.args in runs or _one_back(call.args[0]) == step for call in calls[target])
        )

    return {target for target in calls if one(target)} - fed(recurrences(body))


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


def read_at_one_cell(target: Subroutine, calls: Collection[Call]) -> bool:
    """Whether every one of ``calls``, the calls of ``target``, reads one step of it, one step back, at one cell:
    its step then runs where it is read."""
    found = {in_step(target, call.args) for call in calls}
    return None not in found and len(found) == 1 and all(_one_back(call.args[0]) is not None for call in calls)


def stepped_back(body: Body, target: Subroutine, calls: Collection[Call]) -> tuple[Loop, dict[int, Var]] | None:
    """The loop of ``body`` along which every one of ``calls``, the calls of ``target``, reads the recurrence one
    step back, at more than one cell: each reads step ``x - 1`` of the loop's coordinate ``x``. The recurrence's step
    then runs in that loop, after what reads it, over the cells no loop around it binds. A loop around it binds the
    one cell every call reads at that loop's coordinate, returned by the cell's parameter: its other rounds run the
    step of the other cells. ``None`` where the calls name no one such loop, the loop is a reduction (which reads
    every step, in no order), an extent is not static, or a loop around it binds no cell of every call: its rounds
    would each run every step again."""
    if read_at_one_cell(target, calls):
        return None
    steps = {_one_back(call.args[0]) for call in calls}
    if not all(isinstance(step, Var) for step in steps):
        return None
    along = {step.name for step in steps}
    loops = [stmt for stmt in body.iter() if isinstance(stmt, Loop) and stmt.axis.name in along]
    if len(along) != 1 or len(loops) != 1 or loops[0].is_reduce:
        return None
    if not loops[0].axis.extent.is_static or not target.axes[0].extent.is_static:
        return None
    bound = cells_around(body, loops[0], calls, range(1, len(target.axes)))
    return None if bound is None else (loops[0], bound)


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


def seed_buffers(body: Body) -> set[str]:
    """The buffers the seed of a recurrence ``body`` calls reads."""
    return {name for target in definitions(body) if target.seed is not None for name in target.seed.buffers}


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
        if target.seed is not None:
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


def cut_subroutines(
    body: Body,
    cuts: dict[Subroutine, str],
    orders: dict[Subroutine, tuple[int | None, ...]] | None = None,
    *,
    in_place: frozenset[Subroutine] = frozenset(),
    last: frozenset[Subroutine] = frozenset(),
):
    """``body`` cut at every subroutine of ``cuts``, each named with the workspace that holds its value: the piece
    that writes each workspace, and the rest of ``body`` reading them. ``orders`` gives, per subroutine, the order its
    parameters index the workspace in, where that is not their own; a ``None`` there is a size-one dimension, indexed
    at 0. A subroutine with no parameter is stored in one cell.

    A recurrence's piece is the kernel of its steps: its workspace holds every step, and a read of it before the
    first step reads its seed, which is a workspace too where ``cuts`` names it. A recurrence of ``last`` is read
    at its last step alone: its workspace has no step, and each step stores over the one before. A recurrence of
    ``in_place`` is its storing kernel: its workspace is its state, which its body reads one step back where it reads
    itself. One ``body`` runs step by step (``in_steps``) has no piece: each call of it in its step (``in_step``) runs
    the step where it stands and stores what it returns there, the loops around the call the piece's, and every other
    call reads the workspace. Any other has its piece, and every call of it reads the workspace.

    A value of a step (``Subroutine.open``) of ``cuts`` has no piece either: it reads its recurrence a step back, so
    it cannot run ahead of the steps. It is stored in the loop of ``body`` that is the step of the recurrence its
    calls name, at the head of that loop, by one call that names the recurrence; every call of it, the one in the
    recurrence's own step too, reads the workspace."""
    rewritten: dict[Subroutine, Subroutine] = {}
    orders = orders or {}
    stepped = in_steps(body) & in_place
    # A recurrence called at plain coordinates runs its steps there; one called only steps back, where it is read,
    # or in the loop it is read back along.
    plain = {stmt.target for stmt in body.iter() if isinstance(stmt, Call) and in_step(stmt.target, stmt.args) == stmt.args}
    calls = recurrence_calls(body)
    along = {target: found for target in stepped - plain if (found := stepped_back(body, target, calls[target])) is not None}

    def held_at(target: Subroutine) -> tuple[int, str, Subroutine, dict[int, Var]]:
        """Where a value of a step of ``cuts`` is stored: its step parameter's place, the loop of ``body`` that
        binds it, the recurrence its calls name, and the cells the loops around that loop bind (``cells_around``)."""
        position = step_parameter(target)
        named = [stmt for stmt in body.iter() if isinstance(stmt, Call) and stmt.target is target and stmt.recur is not None]
        steps = {stmt.args[position] for stmt in named} if position is not None else set()
        states = {stmt.recur for stmt in named}
        loops = [stmt for stmt in body.iter() if isinstance(stmt, Loop) and Var(stmt.axis.name) in steps]
        cells = [place for place in range(len(target.axes)) if place != position]
        bound = cells_around(body, loops[0], named, cells) if len(steps) == len(loops) == len(states) == 1 else None
        if bound is None:
            raise ValueError(
                f"the value of a step {target.name!r} is stored where one loop of the kernel is the step of the one "
                "recurrence its calls name, and each loop around it binds one cell of every call"
            )
        return position, loops[0].axis.name, next(iter(states)), bound

    held = {target: held_at(target) for target in cuts if target.open}

    def ordered(target: Subroutine, at: tuple) -> tuple:
        return tuple(at[position] for position in orders.get(target, range(len(at))) if position is not None)

    def stored_at(target: Subroutine, at: tuple) -> tuple:
        # A recurrence kept at its last step has no step in its workspace; its cells keep the layout's order.
        layout = tuple(position for position in orders.get(target, range(len(at))) if position != 0 or target not in last)
        return tuple(Literal(0, "int") if position is None else at[position] for position in layout) or (Literal(0, "int"),)

    def read(stmt: Statement, own: Subroutine | None = None):
        if isinstance(stmt, Recur):
            return (Load((stmt.name,), cuts[own], stored_at(own, stmt.args)),) if own in in_place else stmt
        if not isinstance(stmt, Call):
            return stmt
        workspace = cuts.get(stmt.target)
        at = in_step(stmt.target, stmt.args)
        # A step runs where the body itself calls it; a subroutine reads what is stored.
        if own is None and stmt.target in stepped and at == stmt.args:
            return (stmt.replace(target=over_workspaces(stmt.target)), Write(workspace, stored_at(stmt.target, at), (stmt.name,)))
        if own is None and stmt.target in stepped - plain - set(along) and at is not None:
            value = f"{stmt.name}__step"
            return (
                Call(value, over_workspaces(stmt.target), at),
                Write(workspace, stored_at(stmt.target, at), (value,)),
                Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),
            )
        if workspace is not None and stmt.target.seed is not None and stmt.target not in in_place:
            return stored_step(stmt, workspace)
        if workspace is not None:
            return (Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),)
        return (over_subroutines(stmt, over_workspaces),)

    def stored_step(stmt: Call, workspace: str) -> tuple[Statement, ...]:
        """A read of a recurrence's workspace: the step it names, and its seed where that is before the first."""
        step, cell = stmt.args[0], stmt.args[1:]
        if isinstance(step, Var) or (isinstance(step, Literal) and step.value >= 0) or stmt.target in last:
            return (Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),)
        seed = read(Call(stmt.name if isinstance(step, Literal) else f"{stmt.name}__seed", stmt.target.seed, cell))
        if isinstance(step, Literal):
            return seed
        started = BinaryExpression("<=", Literal(0, "int"), step)
        at = (TernaryExpression(started, step, Literal(0, "int")), *cell)
        held = f"{stmt.name}__step"
        chosen = Select(name=stmt.name, branches=(SelectBranch(held, started), SelectBranch(f"{stmt.name}__seed", Literal(True, "bool"))))
        return (Load((held,), workspace, stored_at(stmt.target, at)), *seed, chosen)

    def over_workspaces(target: Subroutine) -> Subroutine:
        """``target`` with the cut values its body calls, and itself where it is a recurrence, read from their
        workspaces; one object for all its calls."""
        found = rewritten.get(target)
        if found is None:
            body = target.body.map(lambda stmt: read(stmt, target))
            seed = None if target in in_place or target.seed is None else stored_seed(target.seed)
            found = rewritten[target] = Subroutine(target.name, target.axes, body, target.result, seed)
        return found

    def stored_seed(seed: Subroutine) -> Subroutine:
        """What a recurrence's piece starts from: the workspace that holds its seed, or the seed over workspaces."""
        if seed not in cuts:
            return over_workspaces(seed)
        at = tuple(Var(axis.name) for axis in seed.axes)
        return Subroutine(f"{cuts[seed]}__seed", seed.axes, Body((Load(("seed",), cuts[seed], stored_at(seed, at)),)), "seed")

    def piece(target: Subroutine, workspace: str) -> Body:
        at = tuple(Var(axis.name) for axis in target.axes)
        stmts: tuple[Statement, ...] = (
            Call(target.result, over_workspaces(target), at),
            Write(workspace, stored_at(target, at), (target.result,)),
        )
        for axis in reversed(ordered(target, target.axes)):
            stmts = (Loop(axis, stmts),)
        return Body(stmts)

    def step_along(target: Subroutine) -> tuple[Statement, ...]:
        """The step of ``target`` stored at its loop's coordinate, over the cells no loop around that one binds: what
        the loop's body reads steps back. The loop may run more steps than the recurrence has, since nothing reads
        the last ones. There the step is taken at the recurrence's last step again, so it reads nothing the
        recurrence does not."""
        loop, bound = along[target]
        workspace, steps = cuts[target], target.axes[0].extent.as_static()
        step = Var(loop.axis.name)
        cells = {
            place: Axis(f"{workspace}__cell{place - 1}", axis.extent)
            for place, axis in enumerate(target.axes)
            if place and place not in bound
        }
        at = (step, *(bound.get(place) or Var(cells[place].name) for place in range(1, len(target.axes))))
        taken = step
        if loop.axis.extent.as_static() > steps:
            taken = TernaryExpression(BinaryExpression("<", step, Literal(steps, "int")), step, Literal(steps - 1, "int"))
        value = f"{workspace}__step"
        stmts: tuple[Statement, ...] = (
            Call(value, over_workspaces(target), (taken, *at[1:])),
            Write(workspace, stored_at(target, at), (value,)),
        )
        for place in reversed([place for place in orders.get(target, range(len(target.axes))) if place in cells]):
            stmts = (Loop(cells[place], stmts),)
        return stmts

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
            Call(value, over_workspaces(target), at, recur=over_workspaces(state)),
            Write(workspace, stored_at(target, at), (value,)),
        )
        for place in reversed([place for place in orders.get(target, range(len(target.axes))) if place in cells]):
            stmts = (Loop(cells[place], stmts),)
        return stmts

    def placed(stmts: Body, first: dict[str, tuple[Statement, ...]], last: dict[str, tuple[Statement, ...]]) -> Body:
        """``stmts`` with, in each loop ``first`` or ``last`` names, its statements at the head or the tail."""
        out = []
        for stmt in stmts:
            if nested := stmt.nested():
                stmt = stmt.with_bodies(tuple(placed(child, first, last) for child in nested))
            if isinstance(stmt, Loop) and (stmt.axis.name in first or stmt.axis.name in last):
                stmt = stmt.with_bodies((Body((*first.get(stmt.axis.name, ()), *stmt.body, *last.get(stmt.axis.name, ()))),))
            out.append(stmt)
        return Body(tuple(out))

    rest = body.map(read)
    # A value of a step is stored at the head of its loop, ahead of everything that reads it. A state read back
    # along a loop runs its step at the tail, after everything that reads the step before. Several may share a loop.
    first: dict[str, tuple[Statement, ...]] = {}
    for target, (_, loop, _, _) in held.items():
        first[loop] = (*first.get(loop, ()), *held_step(target))
    steps: dict[str, tuple[Statement, ...]] = {}
    for target, (loop, _) in along.items():
        steps[loop.axis.name] = (*steps.get(loop.axis.name, ()), *step_along(target))
    if first or steps:
        rest = placed(rest, first, steps)
    rest = _stores_last(rest, {cuts[target] for target in stepped})
    own = {workspace: piece(target, workspace) for target, workspace in cuts.items() if target not in stepped and target not in held}
    return own, rest


def _stores_last(body: Body, states: Collection[str]) -> Body:
    """``body`` with each store of a state of ``states`` the last statements of its scope. A step is stored where
    it runs, and every other read of the state in that scope is of a step before: it stands ahead of the store."""
    if not states:
        return body

    def scope(stmts: Body) -> Body:
        kept, stores = [], []
        for stmt in stmts:
            if nested := stmt.nested():
                stmt = stmt.with_bodies(tuple(scope(child) for child in nested))
            (stores if isinstance(stmt, Write) and stmt.output in states else kept).append(stmt)
        return Body((*kept, *stores))

    return scope(body)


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
    """``body``, a kernel written out (``written_out``), with each recurrence as its storage says. It is read as it
    is given: a reader that rewrote the written-out kernel keeps its spelling. Every recurrence ``body`` reaches is read
    from a state of its own, named as the recurrence (a second one of that name, over other buffers, with its number
    after the name): the recurrence's body runs where ``body`` calls it at plain
    coordinates and stores the state there, and every other call, and every read of the recurrence in its own body,
    reads the state, one step back from the step it is at. A recurrence ``body`` does not run step by step
    (``in_steps``) — one inside the step of another, one a seed reads, one read at a step of the reader's choice —
    runs its steps ahead of the rest, over its cells. The state's seed (``Subroutine.seed``) is what a read finds
    before the first step: the second value, by state, each reading the states of the recurrences it calls, over the
    state's cells in the order the state is stored at. A state is stored at its step, then at its cells in the order
    the kernel's walk reaches them (``walk_orders``), which is no order of the recurrence's parameters. A value
    of a step is computed where it is read (``steps_written_out``): in the step it reads the state, like the step."""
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
    stored = written_out(Body(tuple(stmt for part in (*ahead.values(), rest) for stmt in expand_calls(part))))

    def over_states(target: Subroutine) -> Subroutine:
        """The seed of ``target`` reading the states, over the state's cells in the order the store keeps them."""
        seed = target.seed
        at = tuple(Var(axis.name) for axis in seed.axes)
        _, (call,) = cut_subroutines(Body((Call(seed.result, seed, at),)), cuts, orders, in_place=in_place)
        stored = call.target
        cells = tuple(stored.axes[position - 1] for position in orders.get(target, range(len(target.axes)))[1:])
        return stored if cells == stored.axes else Subroutine(stored.name, cells, stored.body, stored.result)

    seeds = {name: over_states(target) for target, name in cuts.items()}
    return _seeds_ahead(tuple(stored), seeds), seeds


def first_touch(stmts: list[Statement], state: str) -> int | None:
    """Where the first of ``stmts`` that stores or reads ``state``, at any depth, stands: what the state's seed must
    stand ahead of."""
    touched = (
        {each.input if isinstance(each, Load) else each.output for each in Body((stmt,)).iter() if isinstance(each, (Load, Write))}
        for stmt in stmts
    )
    return next((at for at, names in enumerate(touched) if state in names), None)


def _seeds_ahead(stmts: tuple[Statement, ...], seeds: dict[str, Subroutine]) -> Body:
    """``stmts`` with the stores of every buffer a statement reads ahead of it, and theirs ahead of them: a recurrence
    that runs its steps ahead of the rest may read a value the rest stores, and that value another. A statement that
    stores or reads a state reads what the state's seed reads too: no statement of the storing kernel reads a seed,
    so normalization may have placed its buffers' stores after. A statement keeps its place where nothing it reads is
    stored behind it."""
    accesses = []
    for stmt in stmts:
        leaves = list(Body((stmt,)).iter())
        stored = {each.output for each in leaves if isinstance(each, Write)}
        read = {each.input for each in leaves if isinstance(each, Load)}
        read |= {buffer for state, seed in seeds.items() if state in read | stored for buffer in seed.buffers}
        accesses.append((read, stored))
    out: list[Statement] = []
    placed: set[int] = set()

    def place(at: int, pending: frozenset[int]) -> None:
        read = accesses[at][0]
        for writer, (_, stored) in enumerate(accesses):
            if writer not in placed and writer not in pending and writer != at and stored & read:
                place(writer, pending | {at})
        if at not in placed:
            placed.add(at)
            out.append(stmts[at])

    for at in range(len(stmts)):
        place(at, frozenset())
    return Body(tuple(out))


def seeded(body: Body, seeds: dict[str, Subroutine]) -> tuple[Body, dict[str, tuple]]:
    """``body``, a storing kernel of the states ``seeds`` names (``stored_in_place``), with each state's seed stored in
    the state's own buffer, written out, and the extents of each buffer. The buffer has one slot ahead of the first
    step, which holds the seed: the slot of step ``k + 1`` holds the state after step ``k``. So a step loads the slot
    at its own coordinate and stores the next one, and no read is of a step before the first. The seed is stored ahead
    of the first statement that stores or reads the state, over the state's cells in the order its store keeps them.

    A kernel reads its states this way where it runs their steps itself, among its other statements: the host runner,
    and a kernel whose steps are loops of its term. A buffer has a slot for every step the kernel's loop runs, which
    may be more than the recurrence has; a state nothing reads outside its steps but at the last keeps two slots, a
    step storing over the slot two steps back (:func:`_two_slots`). That is a decision on storage, and it is taken
    last: which reads stand inside the step loop is settled only once the kernel is written out, and no step of the
    normal form may part or join nests over a buffer whose slots are stored twice."""
    extents: dict[str, tuple] = {}
    for write, scope in BodyAnalysis.from_body(body).writes:
        if write.output in seeds:
            # A state of one step is stored at ``0``, under no loop of its own.
            steps = next((axis.extent for axis in scope.enclosing if write.index[0] == Var(axis.name)), 1)
            extents[write.output] = (steps + 1, *(axis.extent for axis in seeds[write.output].axes))
    stmts: list[Statement] = list(body)
    for name, seed in seeds.items():
        first = first_touch(stmts, name)
        at = tuple(Var(axis.name) for axis in seed.axes)
        fill: tuple[Statement, ...] = (Call(f"{name}__seed", seed, at), Write(name, (Literal(-1, "int"), *at), (f"{name}__seed",)))
        for axis in reversed(seed.axes):
            fill = (Loop(axis, fill),)
        # The normal form names the fill's statements its own way; the state's name keeps them apart from the body's.
        stmts[first:first] = (stmt.rename(lambda each, name=name: f"{each}__{name}") for stmt in written_out(Body(fill)))

    def slot(stmt: Statement) -> Statement:
        """A read or a store of a state at the slot that holds its step: one past it."""
        if (isinstance(stmt, Load) and stmt.input in seeds) or (isinstance(stmt, Write) and stmt.output in seeds):
            return stmt.replace(index=(_next(stmt.index[0]), *stmt.index[1:]))
        return stmt

    slotted = written_out(Body(tuple(stmts)).map(slot))
    two = _two_slots(slotted, {name: extents[name][0] for name in seeds if name in extents})
    if not two:
        return slotted, extents

    def ring(stmt: Statement) -> Statement:
        """A read or a store of a state that keeps two slots, at the step's slot of the two."""
        buffer = stmt.input if isinstance(stmt, Load) else stmt.output if isinstance(stmt, Write) else None
        if buffer not in two:
            return stmt
        at = stmt.index[0]
        held = Literal(at.value % 2, "int") if isinstance(at, Literal) else BinaryExpression("%", at, Literal(2, "int"))
        return stmt.replace(index=(held, *stmt.index[1:]))

    return slotted.map(ring), {name: (Dim(2), *extent[1:]) if name in two else extent for name, extent in extents.items()}


def _two_slots(body: Body, slots: dict[str, Dim]) -> set[str]:
    """The states of ``body`` (stored at their slots, ``slots`` many of each) that need two slots alone: each step
    reads the state at its own slot or the one it stores, and every other read is of the last slot, after the steps.
    A step then stores over the slot two steps back, which nothing reads again."""
    analysis = BodyAnalysis.from_body(body)
    steps: dict[str, str] = {}
    for write, scope in analysis.writes:
        if write.output in slots:
            names = {axis.name for axis in scope.enclosing}
            at = write.index[0].free_vars() & names
            if len(at) == 1:
                steps.setdefault(write.output, next(iter(at)))
    found = set()
    for name, step in steps.items():
        last = slots[name] - 1
        own = (Var(step), _next(Var(step)))
        if not last.is_static:
            continue
        reads = [
            (load, analysis.scopes[load.names[0]])
            for load in body.iter()
            if isinstance(load, Load) and load.input == name and load.names and load.names[0] in analysis.scopes
        ]
        if all(
            load.index[0] in own if step in {axis.name for axis in scope.enclosing} else load.index[0] == Literal(last.as_static(), "int")
            for load, scope in reads
        ):
            found.add(name)
    return found


def _next(step: Expression) -> Expression:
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
    analysis = BodyAnalysis.from_body(body)
    ((write, scope),) = ((write, scope) for write, scope in analysis.writes if write.output == state)
    by_name = {axis.name: axis for axis in scope.enclosing}
    if len(write.values) != 1 or not all(
        (isinstance(entry, Var) and entry.name in by_name) or entry == Literal(0, "int") for entry in write.index
    ):
        raise NotSupported(f"the state {state!r} is not stored one value per step and cell")
    outlined = Program({"root": analysis}).subroutine("root", write.values[0])
    # A ``0`` is a size-one dim of the state: an axis of one position.
    axes = tuple(
        by_name[entry.name] if isinstance(entry, Var) else Axis(f"_unit{position}", 1) for position, entry in enumerate(write.index)
    )

    def own(stmt: Statement) -> Statement:
        return Recur(stmt.name, stmt.index) if isinstance(stmt, Load) and stmt.input == state else stmt

    target = canonical_subroutine(Subroutine(state, axes, expand_calls(outlined.body).map(own), outlined.result, seed))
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


def joined(
    loops: dict[str, Body],
    edges: dict[tuple[str, str], tuple[str, str]],
    roots: tuple[tuple[str, str], ...],
    *,
    close: bool = True,
) -> Body:
    """The loops of a region as one body. The value a loop stores is a subroutine over the cells it stores
    (``stored_subroutine``: the normal form writes it out at once, so it is given no canonical parameters and no
    name), and a load of a buffer another loop of the region stores is a call of it at the cell the load names.
    ``edges`` says which loads those are, ``(loop, buffer)`` to the loop and the output that stores it.
    ``roots`` are the stores the body keeps, ``(loop, output)``: each root loop stands in the body as it is, with
    its reads of the other loops calls. Nothing is written out where it is read: what stays a subroutine is the
    normal form's to say.

    With ``close`` a recurrence of a loop reads the region's other loops by calls too, in its step and in its seed,
    as a kernel that keeps no buffer between its loops must. Without, it loads the buffers ``roots`` keeps, and the
    store of such a buffer stands ahead of every other root."""
    # Each loop names its values its own way, and the roots stand in one body: a loop's values are spelled apart.
    loops = {
        tag: Body(stmt.rename({name: f"{name}__{at}" for name in body.defined}) for stmt in body)
        for at, (tag, body) in enumerate(loops.items())
    }
    program = Program({tag: BodyAnalysis.from_body(body) for tag, body in loops.items()})
    members: dict[str, Body] = {}
    values: dict[tuple[str, str], tuple[Subroutine, tuple[Expression, ...]]] = {}
    over: dict[tuple[str, Subroutine], Subroutine] = {}

    def member(tag: str) -> Body:
        """Loop ``tag`` with each read of another loop of the region a call."""
        if tag not in members:
            members[tag] = loops[tag].map(lambda stmt: read(tag, stmt))
        return members[tag]

    def read(tag: str, stmt: Statement) -> Statement:
        if isinstance(stmt, Call):
            return over_subroutines(stmt, lambda target: called(tag, target))
        if not isinstance(stmt, Load) or (tag, stmt.input) not in edges:
            return stmt
        origin, output = edges[tag, stmt.input]
        _, sigma = program.stored(origin, output, stmt.index)
        target, others = value(origin, output)
        (name,) = stmt.names
        return Call(name, target, (*stmt.index, *(sigma.apply(arg) for arg in others)))

    def called(tag: str, target: Subroutine) -> Subroutine:
        """``target``, a subroutine of loop ``tag``, reading the region's other loops by calls, at any depth."""
        key = (tag, target)
        if key not in over:
            if target.seed is not None and not close:
                over[key] = target
            else:
                body = target.body.map(lambda stmt: read(tag, stmt))
                seed = None if target.seed is None else called(tag, target.seed)
                same = body == target.body and seed is target.seed
                over[key] = target if same else Subroutine(target.name, target.axes, body, target.result, seed)
        return over[key]

    def value(tag: str, output: str) -> tuple[Subroutine, tuple[Expression, ...]]:
        """The value loop ``tag`` stores to ``output`` as a subroutine over the cells of ``output``, and the
        coordinates of the loop it reads beside them: its parameters after the cell."""
        key = (tag, output)
        if key not in values:
            found = stored_subroutine(storing(member(tag), (output,)), output)
            if found is None:
                raise NotSupported(f"the value loop {tag!r} stores to {output!r} is no subroutine")
            values[key] = found
        return values[key]

    # A loop is made after the loops it reads, each in its turn: a chain of a thousand loops is no thousand calls deep.
    reads: dict[str, set[str]] = {tag: set() for tag in loops}
    for (tag, _), (origin, _) in edges.items():
        reads[tag].add(origin)
    reached = _reached(reads, [tag for tag, _ in roots if tag in loops])
    for tag in TopologicalSorter({tag: reads[tag] for tag in loops if tag in reached}).static_order():
        member(tag)

    seeds = {name for body in loops.values() for name in seed_buffers(body)}
    nests: list[Statement] = []
    apart = 0
    for ahead in (True, False):
        for tag in dict.fromkeys(tag for tag, output in roots if (output in seeds) is ahead):
            if tag not in loops:
                raise NotSupported(f"root names unknown loop {tag!r}")
            kept = tuple(output for root, output in roots if root == tag and (output in seeds) is ahead)
            analysis = program.loops[tag]
            for output in kept:
                found = next(((write, scope) for write, scope in analysis.writes if write.output == output), None)
                if found is None:
                    raise NotSupported(f"root loop {tag!r} has no Write to {output!r}")
                if analysis.observes_running_accumulator(*found):
                    raise UnfusableStmt(
                        f"root Write to {output!r} of loop {tag!r} observes running accumulator {found[0].value!r}; "
                        "ordered loop cannot be spliced"
                    )
            nests.extend(storing(member(tag), kept))
        if ahead:
            # A buffer a recurrence loads is stored whole, in loops of its own, before any reader runs.
            apart = len(nests)
    return Body((*nests[:apart], *_sharing_loops(nests[apart:])))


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


def _sharing_loops(stmts: Collection[Statement]) -> tuple[Statement, ...]:
    """``stmts`` with the free loops over one axis one loop, at every depth: the roots of a region share the loops
    they agree on, so what two of them read at one cell is one value there."""
    out: list[Statement] = []
    for stmt in stmts:
        twin = None
        if isinstance(stmt, Loop) and not stmt.is_reduce:
            alike = (Loop, stmt.axis, stmt.range, stmt.step)
            twin = next((at for at, held in enumerate(out) if (type(held), *_walk(held)) == alike and not held.is_reduce), None)
        if twin is None:
            out.append(stmt)
        else:
            out[twin] = out[twin].replace(body=Body(_sharing_loops((*out[twin].body, *stmt.body))))
    return tuple(out)


def _walk(stmt: Statement) -> tuple:
    """How a loop walks: its axis, its range and its step; nothing for any other statement."""
    return (stmt.axis, stmt.range, stmt.step) if isinstance(stmt, Loop) else ()


def storing(body: Body, outputs: Collection[str]) -> Body:
    """``body`` storing ``outputs`` alone, with what only its other stores read gone."""
    return body.map(lambda stmt: () if isinstance(stmt, Write) and stmt.output not in outputs else stmt).pruned(())


@dataclass(frozen=True)
class Program:
    """The loops of a region by tag: where each stores a buffer, and the worklist's outline of one loop's value."""

    loops: dict[str, BodyAnalysis]

    @cached_property
    def used_names(self) -> set[str]:
        return set().union(
            *(
                set(meta.body.defined | meta.body.ssa_uses | meta.body.axis_names)
                | {axis.name for scope in meta.scopes.values() for axis in scope.enclosing}
                for meta in self.loops.values()
            )
        )

    def stored(self, tag: str, output: str, index: tuple[Expression, ...]) -> tuple[Write, Sigma]:
        """The store of ``output`` in loop ``tag`` and the coordinates of that loop a read at ``index`` names."""
        target = self.loops[tag]
        found = next(((w, scope) for w, scope in target.writes if w.output == output), None)
        if found is None:
            raise NotSupported(
                f"splice edge into {tag!r}: no Write with output={output!r} "
                f"(target writes {[w.output for w, _ in target.writes]}) — usually a buf-name != node-id mismatch on the producer"
            )
        write, scope = found
        if target.observes_running_accumulator(write, scope):
            raise UnfusableStmt(f"splice edge into {tag!r} observes running accumulator {write.value!r}; ordered loop cannot be spliced")
        sigma = _solve_sigma(write.index, index, target.body.axis_names)
        if sigma is None:
            raise NotSupported(f"σ-solve failed pairing target write index {write.index} against reader index {index}")
        # A store under a loop its index does not name stores over itself every trip: a reader reads the last one,
        # the state a recurrence that keeps its last state alone ends with, static or symbolic.
        overwritten = [axis for axis in scope.enclosing if axis.name not in sigma.mapping]
        if overwritten and any(stmt is write for cond in target.body.iter() if isinstance(cond, Cond) for stmt in Body((cond,)).iter()):
            raise RuntimeError(f"splice edge into {tag!r}: a store over itself under a guard the last trip may skip")
        for axis in overwritten:
            sigma = sigma.extend(axis.name, BinaryExpression("-", axis.extent.expression, Literal(1, "int")))
        return write, sigma

    @cached_method
    def subroutine(self, origin: str, name: str) -> Subroutine:
        meta = self.loops[origin]
        scope = meta.scopes[name]
        params = tuple(axis for axis in scope.enclosing if axis.name in meta.live_axes[name])
        builder = Splicer(self, outline=(origin, name))
        result = builder._ensure_dep(name, origin, Sigma.IDENTITY, scope)
        builder.resolve()
        # A temporary output keeps the returned value live while aliases and unit reductions
        # simplify. It is removed before forming the read-only subroutine.
        body = prepare_body(Body((*builder.finish(), Write(output="_return", index=(), values=(result,)))))
        returned = next(stmt for stmt in body if isinstance(stmt, Write))
        return Subroutine(f"{origin}_{name}", params, Body(stmt for stmt in body if stmt is not returned), returned.value)


class Splicer(BodyBuilder):
    """Outline one value of a loop (``outline``) as a subroutine's body, each other reduction it reads a call of
    its own.

    Worklist dep-resolution is reverse-topological — producers demanded after consumers — so
    the builder's prepend-at-leaf behavior yields defined-before-use ordering. Reusing an already
    emitted producer can invert siblings; normalization restores their topological order.
    """

    def __init__(self, program: Program, *, outline: tuple[str, str]) -> None:
        super().__init__(used_names=program.used_names)
        self.program = program
        self.loops = program.loops
        self.outline = outline
        self.bound = frozenset(axis.name for axis in self.loops[outline[0]].scopes[outline[1]].enclosing)
        self._pending: deque[_Demand] = deque()
        self._binding: dict[_BindKey, str] = {}
        self._free_vars_by_expression_id: dict[int, tuple[Expression, frozenset[str]]] = {}

    def insert(self, stmt: Statement, enclosure: Scope) -> None:
        # A definition's parameters are bound by its call, not by loops in its body.
        super().insert(stmt, Scope(tuple(axis for axis in enclosure.enclosing if axis.name not in self.bound)))

    def resolve(self) -> None:
        while self._pending:
            self._resolve(self._pending.popleft())

    # -- Dep binding: look up or queue --------------------------------------

    def _ensure_dep(self, name: str, origin: str, sigma: Sigma, ref_scope: Scope) -> str:
        """Return the merged-body name for ``(origin, name)`` at the emit
        scope induced by ``ref_scope`` and σ. Queue a new demand the first
        time the key is seen.
        """
        meta = self.loops[origin]
        if name not in meta.defs:
            raise NotSupported(f"_ensure_dep: {name!r} is not defined in loop {origin!r}")

        required_axes = tuple(
            mapped
            for axis in meta.scopes[name].enclosing
            for mapped in _remap_axis_names(axis, sigma, ref_scope, free_vars=self._expression_free_vars)
        )
        emit_scope = _scope_for_axes(ref_scope, required_axes)

        # σ restricted to axes transitively used in Expression subtrees reachable
        # from this stmt. Bindings outside this set don't affect any emitted
        # stmt, so keeping them in the key would cause spurious duplicate
        # emissions.
        restricted = sigma.restrict(meta.live_axes[name])
        key = (origin, name, emit_scope, restricted)
        existing = self._binding.get(key)
        if existing is not None:
            return existing
        bound = self.fresh(name)
        self._binding[key] = bound
        self._pending.append(_Demand(name=name, origin=origin, sigma=sigma, demand_scope=emit_scope, bound_as=bound))
        return bound

    def _expression_free_vars(self, expression: Expression) -> frozenset[str]:
        """Memoize one expression's variables for this splice by object identity."""
        key = id(expression)
        cached = self._free_vars_by_expression_id.get(key)
        if cached is not None and cached[0] is expression:
            return cached[1]
        variables = expression.free_vars()
        self._free_vars_by_expression_id[key] = (expression, variables)
        return variables

    # -- Resolution dispatch -------------------------------------------------

    def _resolve(self, d: _Demand) -> None:
        stmt = self.loops[d.origin].defs[d.name]

        if isinstance(stmt, Load):
            self._resolve_plain(stmt, d)
        elif (d.origin, d.name) != self.outline and isinstance(stmt, Accum):
            target = self.program.subroutine(d.origin, d.name)
            args = tuple(d.sigma.apply(Var(name)) for name in target.params)
            self.insert(Call(d.bound_as, target, args), d.demand_scope)
        elif isinstance(stmt, Accum):
            self._resolve_accum(stmt, d)
        elif isinstance(stmt, (Assign, Select, Let, Recur, Call)):
            # A ``Let`` is a pure binding like an ``Assign``: the twisted carrier's injected literal, an index bound once.
            self._resolve_plain(stmt, d)
        else:
            raise NotSupported(f"_resolve: unsupported stmt type {type(stmt).__name__} for {d.name!r} in loop {d.origin!r}")

    def _resolve_plain(self, stmt: Statement, d: _Demand) -> None:
        """Resolve SSA operands, leaving coordinates to σ, for an ordinary scalar binding."""
        meta = self.loops[d.origin]
        rename = {v: self._ensure_dep(v, d.origin, d.sigma, d.demand_scope) for v in stmt.deps() if v in meta.defs}
        rename[stmt.name] = d.bound_as
        self.insert(stmt.rewrite(lambda n: rename.get(n, n), d.sigma), d.demand_scope)

    def _resolve_accum(self, stmt: Accum, d: _Demand) -> None:
        """Queue the value of the reduction a subroutine is outlined from, under a reduce loop of its own that walks
        the range the source loop walked, read at the coordinates the reader binds."""
        orig_axis = self.loops[d.origin].reduce_axes[stmt.name]
        reduce_axis = Axis(name=self.fresh(orig_axis.name), extent=orig_axis.extent)
        walked = self.loops[d.origin].reduce_ranges.get(stmt.name)
        if walked is not None:
            self.walk(reduce_axis, tuple(d.sigma.apply(bound) for bound in walked))
        fresh_name = reduce_axis.name
        inner_sigma = d.sigma.extend(orig_axis.name, Var(fresh_name))
        inner_scope = Scope(enclosing=d.demand_scope.enclosing + (reduce_axis,))
        meta = self.loops[d.origin]
        rename = {v: self._ensure_dep(v, d.origin, inner_sigma, inner_scope) for v in stmt.deps() if v in meta.defs and v != stmt.name}
        rename[stmt.name] = d.bound_as
        resolved = stmt.rewrite(lambda n: rename.get(n, n), inner_sigma)
        self.insert(resolved.replace(axes=(fresh_name,)), inner_scope)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _scope_for_axes(ref_scope: Scope, required: tuple[str, ...]) -> Scope:
    """Shortest prefix of ``ref_scope`` whose axis set contains ``required``.

    Used two ways:
    - For Accums: places the reduce ``Loop`` at the innermost consumer
      scope where all σ-mapped producer enclosing axes are visible (today's
      behavior — further hoisting is left to later passes).
    - For plain producer stmts: picks the emit scope from the consumer's
      nest, tolerating producer's free-axis order differing from consumer's.
      A matmul producer ``(a0, a1, a2)`` σ-maps to consumer ``(a0, a2, a1)``
      (shuffled), but the consumer's scope ``(a0, a1, a2)`` covers the same
      axis set; emitting at the consumer's nest avoids a duplicate Loop tree.
    """
    names = tuple(a.name for a in ref_scope.enclosing)
    remaining = set(required)
    k = 0
    while remaining and k < len(names):
        remaining.discard(names[k])
        k += 1
    if remaining:
        raise NotSupported(f"emit scope {names} is missing required axes {sorted(remaining)}")
    return Scope(enclosing=ref_scope.enclosing[:k])


def _remap_axis_names(
    axis: Axis,
    sigma: Sigma,
    ref_scope: Scope,
    *,
    free_vars: Callable[[Expression], frozenset[str]] | None = None,
) -> tuple[str, ...]:
    """Pick the merged-kernel axes that ``axis``'s σ target depends on.

    Every occurrence of the producer axis is substituted with the complete target expression by
    the caller's σ rewrite.  Placement therefore needs the shortest consumer scope containing
    *all* variables read by that expression: one for an offset/stride, several for a flatten /
    tile-coordinate map, and none when the reader fixes the producer axis to a constant.  The
    old single-variable restriction unnecessarily materialized a pure producer before layouts
    such as ``(tile_k, tile_n, lane) -> (k, n)`` even though substitution is exact.

    ``_scope_for_axes`` already accepts a set of required axes and chooses the common enclosing
    prefix, so multi-axis targets need no new loop representation.
    """
    target = sigma.get(axis.name)
    if target is None:
        return (axis.name,)
    variables = free_vars(target) if free_vars is not None else target.free_vars()
    scope_axes = tuple(a.name for a in ref_scope.enclosing)
    if any(name not in scope_axes for name in variables):
        # A non-axis variable is an SSA gather index. Keep the producer at the reader's current
        # scope, where the defining load/assign is available, instead of treating the SSA name as
        # a missing loop axis.
        return scope_axes
    return tuple(sorted(variables))


def _solve_sigma(
    writer: tuple[Expression, ...],
    reader: tuple[Expression, ...],
    producer_axes: set[str],
) -> Sigma | None:
    """Solve per-dim pairing ``writer[k] == reader[k]``. Supported writer
    forms: ``Var(a)`` (``a`` in ``producer_axes``) → bind ``a → reader[k]``;
    ``Literal(c)`` → no binding. Anything else → ``None``."""
    if len(writer) != len(reader):
        return None
    mapping: dict[str, Expression] = {}
    for w, r in zip(writer, reader, strict=True):
        if isinstance(w, Literal):
            continue
        if isinstance(w, Var) and w.name in producer_axes:
            existing = mapping.get(w.name)
            if existing is not None and existing != r:
                return None
            mapping[w.name] = r
            continue
        return None
    return Sigma(mapping)
