"""Body assembly for fusion: demand reconstruction over statement analyses and splice edges.

It keeps each source reduction as a call to a shared subroutine while it builds a region, then expands the calls by
the same reconstruction, so no body leaves with one. The same reconstruction over one kernel's body, with every value a
cut can store a call too (``Program.values``), is the body a cut rewrites. It consumes analyses and edges, never graph
nodes or LoopOps: the splicer chooses graph regions and wraps the resulting Body in a validated LoopOp.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import cached_property
from graphlib import TopologicalSorter

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Expression, Interval, Literal, SimplifyCtx, TernaryExpression, Var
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
    normalize_body,
    prepare_body,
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
    """One named loop's statement cannot be spliced, and no other loop in the region is implicated.
    Two reasons reach it: ``origin``'s statements multiply σ-bindings past the construction bound
    instead of deduplicating (a recurrence the roller did not roll), and a Write of ``origin`` that
    observes a running accumulator (a scan), whose order no merged body preserves. Raised, never
    folded into ``None``: fusion decides its regions before it splices, so a region it cannot build
    is a compiler bug to fix, and the roller declines a step it cannot splice."""

    def __init__(self, message: str, origin: str) -> None:
        super().__init__(message)
        self.origin = origin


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
            for target in (stmt.recur, stmt.target) if isinstance(stmt, Call) else ():
                if target is not None and target not in seen:
                    seen.add(target)
                    visit(target.body)
                    out.append(target)

    visit(body)
    return tuple(out)


def read_through(body: Body, only: Collection[Subroutine] | None = None) -> tuple[Body, set[Subroutine]]:
    """``body`` with each call that names the recurrence its target reads (``Call.recur``) a call of the target
    closed over that recurrence: the target's reads of the recurrence a step back are calls of it, and so are those
    of the values of a step the target calls. A value of a step is then a value like any other, which expands where
    it is read. With ``only``, the calls of those targets alone, in ``body`` and in the subroutines it calls. Returns
    the closed targets too."""
    closed: dict[tuple[Subroutine, Subroutine | None], Subroutine] = {}
    made: set[Subroutine] = set()

    def over(target: Subroutine, recurrence: Subroutine | None) -> Subroutine:
        key = (target, recurrence)
        if key not in closed:
            # A recurrence's own step keeps its reads of itself, and the values of a step it calls keep theirs.
            inner = None if target.seed is not None else recurrence
            stmts = target.body.map(lambda stmt: read(stmt, inner))
            closed[key] = target if stmts == target.body else Subroutine(target.name, target.axes, stmts, target.result, target.seed)
            if inner is not None:
                made.add(closed[key])
        return closed[key]

    def read(stmt: Statement, inner: Subroutine | None = None) -> Statement:
        if isinstance(stmt, Recur) and inner is not None:
            return Call(stmt.name, inner, stmt.args)
        if not isinstance(stmt, Call):
            return stmt
        bound = stmt.recur if stmt.recur is not None else inner if stmt.target.open else None
        if bound is not None and only is not None and stmt.target not in only:
            # A value of a step that stays a subroutine keeps the recurrence its call names.
            found = over(stmt.target, None)
            return stmt if found is stmt.target and bound is stmt.recur else Call(stmt.name, found, stmt.args, bound)
        found = over(stmt.target, bound)
        return stmt if found is stmt.target and stmt.recur is None else Call(stmt.name, found, stmt.args)

    return body.map(read), made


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
    """The recurrences ``body`` runs step by step: the calls of one stand at one step of its own (``in_step``), every
    other call of it reads a step back from there, at any cell, and no other recurrence reads it. Any other is run
    over its cells ahead of what reads it."""
    calls: dict[Subroutine, list[Call]] = {}
    for stmt in body.iter():
        if isinstance(stmt, Call) and stmt.target.seed is not None:
            calls.setdefault(stmt.target, []).append(stmt)

    def one(target: Subroutine) -> bool:
        runs = {call.args for call in calls[target] if in_step(target, call.args) == call.args}
        if not runs:
            # Its step runs where it is read: every read is of one step, at one cell.
            return None not in (found := {in_step(target, call.args) for call in calls[target]}) and len(found) == 1
        step = next(iter(runs))[0]

        def earlier(at) -> bool:
            return (
                isinstance(at, BinaryExpression)
                and at.op == "-"
                and at.left == step
                and isinstance(at.right, Literal)
                and at.right.value > 0
            )

        return len(runs) == 1 and all(call.args in runs or earlier(call.args[0]) for call in calls[target])

    return {target for target in calls if one(target)} - fed(recurrences(body))


def seed_buffers(body: Body) -> set[str]:
    """The buffers the seed of a recurrence ``body`` calls reads."""
    return {name for target in definitions(body) if target.seed is not None for name in target.seed.buffers}


def reduction_depths(body: Body, inputs: dict[str, int], calls: dict[Subroutine, int]) -> dict[str, int]:
    """Reduction depth including the reductions held in shared definitions, each one's depth kept in ``calls``."""

    def called(target: Subroutine) -> int:
        depth = calls.get(target)
        if depth is None:
            depth = calls[target] = reduction_depths(target.body, {}, calls)[target.result]
        return depth

    memo = body.fold(
        lambda stmt, children, _: (
            max(
                (*(depth for depth in children if depth is not None), *(inputs.get(name, 0) for name in stmt.external_reads())),
                default=0,
            )
            + (called(stmt.target) if isinstance(stmt, Call) else isinstance(stmt, Accum))
        )
    )
    return {name: memo[id(stmt)] for name, stmt in body.definitions.items()}


def reached(body: Body) -> tuple[Subroutine, ...]:
    """Every subroutine ``body`` reaches: the ones it calls (``definitions``), and the seeds of the recurrences
    among them with what those call."""
    out: list[Subroutine] = []

    def visit(stmts: Body) -> None:
        for target in definitions(stmts):
            if target not in out:
                out.append(target)
                if target.seed is not None and target.seed not in out:
                    visit(target.seed.body)
                    out.append(target.seed)

    visit(body)
    return tuple(out)


def repeated(body: Body) -> set[Subroutine]:
    """The subroutines of ``body`` that name repeated work, and so stay subroutines: a recurrence and its seed, a
    value two places read, and a value a loop repeats and placement cannot hoist (its call reads an inner
    coordinate and not an outer one). A subroutine that computes nothing (a load, a constant, a copy, another
    subroutine's value at other coordinates) names no work.

    Every other subroutine is written out where it is read, so what it calls is read there: the rule follows a call
    through the subroutines that go, from the kernel down, and counts the places a value is read at in what stays.
    A subroutine that stays is such a place: its parameters are coordinates around its body, since its value is
    computed at each of its cells."""

    def works(target: Subroutine) -> bool:
        """Whether ``target`` computes anything from what it reads: it folds, selects, or applies an operation, and
        it loads a buffer or calls a value. A value of coordinates alone costs nothing to write again."""
        stmts = tuple(target.body.iter())
        return any(isinstance(stmt, (Load, Call, Recur)) for stmt in stmts) and any(
            isinstance(stmt, (Accum, Select)) or (isinstance(stmt, Assign) and not isinstance(stmt.value, (Var, Literal))) for stmt in stmts
        )

    # Callers ahead of what they call: a recurrence ahead of its seed.
    order: list[Subroutine] = []
    seen: set[Subroutine] = set()

    def reach(target: Subroutine) -> None:
        if target not in seen:
            seen.add(target)
            for callee in (*definitions(target.body), *(() if target.seed is None else (target.seed,))):
                reach(callee)
            order.append(target)

    for target in definitions(body):
        reach(target)
    order.reverse()
    stay = {each for target in order if target.seed is not None for each in (target, target.seed)}
    #: Per subroutine, the places it is read at: the body that stays (``None`` for the kernel's own) and the
    #: arguments there, with the coordinates around the read, outermost first.
    read_at: dict[Subroutine, dict[tuple, tuple[str, ...]]] = {}

    def walk(place: Subroutine | None, stmts: Body, around: tuple[str, ...], passed: dict[str, Expression], apart: str) -> None:
        """The calls of ``stmts``, a body written out in ``place`` under ``around`` with its parameters ``passed``;
        its own loops are spelled ``apart`` from the loops of every other body written out there."""
        for stmt in stmts:
            if isinstance(stmt, Loop):
                inner = {**passed, stmt.axis.name: Var(f"{stmt.axis.name}{apart}")}
                walk(place, stmt.body, (*around, f"{stmt.axis.name}{apart}"), inner, apart)
            elif isinstance(stmt, Call):
                args = tuple(arg.substitute(passed) for arg in stmt.args)
                read_at.setdefault(stmt.target, {})[(place, args)] = around
            else:
                for nested in stmt.nested():
                    walk(place, nested, around, passed, apart)

    walk(None, body, (), {}, "")
    for index, target in enumerate(order):
        found = read_at.get(target, {})
        if target not in stay and works(target) and found:
            if len(found) > 1:
                stay.add(target)
            else:
                (((_, args), around),) = found.items()
                read = {name for arg in args for name in arg.free_vars()}
                # Placement hoists the call out of the loops inside the innermost one it reads.
                depth = max((at for at, name in enumerate(around) if name in read), default=-1)
                if not read.issuperset(around[: depth + 1]):
                    stay.add(target)
        if target in stay:
            walk(target, target.body, tuple(target.params), {}, "")
        else:
            # Written out where it is read: what it calls is read there, at the coordinates it passes on.
            for (place, args), around in found.items():
                walk(place, target.body, around, dict(zip(target.params, args, strict=True)), f"__{index}")
    return stay


def written_out(body: Body) -> Body:
    """``body`` with every call that names no repeated work written out where it is read (``repeated`` says which
    stay), in normal form. Writing a call out can leave another with one reader, so the rule is read again until it
    names nothing more to write out."""
    if not definitions(body):
        return body
    given = body
    for rounds in range(64):
        stay = repeated(body)
        gone = frozenset(target for target in reached(body) if target not in stay)
        if not gone:
            # A value of a step its recurrence computes too is one subroutine; that can leave a call with one reader.
            shared = step_values(body)
            if shared is not body:
                body = normalize_body(shared)
                continue
            # A kernel that keeps no subroutine is every call written out at once: its form does not follow the
            # order the rule reached it in.
            flat = rounds > 1 and all(target.seed is not None for target in definitions(body))
            return normalize_body(expand_calls(given)) if flat else body
        body = normalize_body(expand_calls(body, gone))
    left = sorted(target.name for target in reached(body) if target not in repeated(body))
    raise RuntimeError(f"writing out the calls that name no repeated work did not settle: {left} are left\n{body}")


def step_values(body: Body) -> Body:
    """``body`` with a value of a step that the step itself computes read as one subroutine: ``body`` itself where
    it holds none.

    A subroutine that calls a recurrence one step back from a parameter of its own is a value of that recurrence's
    step. Where the step computes that value too, written out in its body, the two are one subroutine: it reads the
    recurrence through ``Recur``, the step calls it, and every call outside the step names the recurrence
    (``Call.recur``). Which value of the step it is, and at which coordinates, is found by trying: the step with
    the value replaced by the call has to be the recurrence it was, every call written out.

    The recurrence may stop a step short of the value: nothing reads the last chunk's state, so no step takes it,
    and the last chunk's value is a subroutine of its own that reads the last state there is. Where that one is the
    value at the step past its last (``_past``), the value is over that step too, and the two are one subroutine."""
    for target in reached(body):
        if target.seed is not None or target.open:
            continue
        back = [stmt for stmt in target.body.iter() if isinstance(stmt, Call) and stmt.target.seed is not None]
        states, steps = {stmt.target for stmt in back}, {stmt.args[0] for stmt in back}
        if len(states) != 1 or len(steps) != 1:
            continue
        (state,), (step,) = states, steps
        param = step.left.name if isinstance(step, BinaryExpression) and step.op == "-" and isinstance(step.left, Var) else None
        if param not in target.params or step.right != Literal(1, "int") or isinstance(target.body.definitions.get(target.result), Accum):
            continue
        at = target.params.index(param)
        past = _past(body, target, state, at)
        steps = target.axes[at]
        axes = tuple(Axis(axis.name, steps.extent.as_static() + 1) if past and axis is steps else axis for axis in target.axes)
        opened = Subroutine(
            target.name,
            axes,
            target.body.map(
                lambda stmt, state=state: Recur(stmt.name, stmt.args) if isinstance(stmt, Call) and stmt.target is state else stmt
            ),
            target.result,
        )
        calling = _calling(state, opened, at)
        if calling is None:
            continue

        def read(stmt: Call, target=target, state=state, opened=opened, calling=calling, past=past) -> Call:
            if stmt.target is target:
                return Call(stmt.name, opened, stmt.args, calling)
            if stmt.target in past:
                return Call(
                    stmt.name,
                    opened,
                    tuple(passed if isinstance(passed, Literal) else stmt.args[passed] for passed in past[stmt.target]),
                    calling,
                )
            if stmt.target is state or stmt.recur is state:
                return Call(stmt.name, calling if stmt.target is state else stmt.target, stmt.args, None if stmt.recur is None else calling)
            return stmt

        return _retargeted(body, read)
    return body


def _whole(target: Subroutine) -> Subroutine:
    """``target`` with every call written out, as its one canonical object: two subroutines are one where these
    are."""
    return canonical_subroutine(Subroutine(target.name, target.axes, expand_calls(target.body), target.result, target.seed))


def _past(body: Body, value: Subroutine, state: Subroutine, at: int) -> dict[Subroutine, tuple]:
    """The subroutines of ``body`` that are ``value``, a value of ``state``'s step over the steps its parameter ``at``
    walks, at the step past the last of those: each with the arguments ``value`` takes there, the step as its
    number and every other one as the place of the subroutine's own argument it is."""
    from itertools import permutations  # noqa: PLC0415

    steps = value.axes[at]
    if not steps.extent.is_static:
        return {}
    last = int(steps.extent.as_static())
    cells = [axis for axis in value.axes if axis is not steps]
    there = value.body.map(lambda stmt: stmt.rewrite(lambda name: name, Sigma({steps.name: Literal(last, "int")})))
    found: dict[Subroutine, tuple] = {}
    for other in reached(body):
        if other is value or other.seed is not None or other.open or len(other.axes) != len(cells):
            continue
        back = {stmt.args[0] for stmt in other.body.iter() if isinstance(stmt, Call) and stmt.target is state}
        if back != {Literal(last - 1, "int")}:
            continue
        given = _whole(other)
        for order in permutations(range(len(cells))):
            if any(cells[position].extent != axis.extent for position, axis in zip(order, other.axes, strict=True)):
                continue
            try:
                same = _whole(Subroutine(other.name, tuple(cells[position] for position in order), there, value.result)) is given
            except (ValueError, NotSupported):
                continue
            if same:
                # ``other``'s argument ``index`` is ``value``'s cell ``order[index]``.
                place = {cells[position].name: index for index, position in enumerate(order)}
                found[other] = tuple(Literal(last, "int") if axis is steps else place[axis.name] for axis in value.axes)
                break
    return found


def _calling(state: Subroutine, opened: Subroutine, at: int) -> Subroutine | None:
    """The recurrence ``state`` with one value of its step a call of ``opened``, a value of a step whose parameter
    ``at`` is the step: ``None`` where the step computes no such value. The call's other arguments are tried among
    the coordinates around each value, by extent, and a trial holds where the step, every call written out, is the
    recurrence ``state`` is."""
    from itertools import permutations  # noqa: PLC0415

    given = _whole(state)
    analysis = BodyAnalysis.from_body(state.body, state.axes)
    cells = [axis for position, axis in enumerate(opened.axes) if position != at]
    for name, stmt in analysis.defs.items():
        if not isinstance(stmt, Assign) or name not in state.body.ssa_uses | {state.result}:
            continue
        around = [axis for axis in analysis.scopes[name].enclosing if axis.name != state.params[0]]
        for chosen in permutations(around, len(cells)):
            if any(mine.extent != theirs.extent for mine, theirs in zip(chosen, cells, strict=True)):
                continue
            passed = [Var(axis.name) for axis in chosen]
            passed.insert(at, Var(state.params[0]))
            trial = state.body.map(
                lambda each, name=name, passed=passed: Call(name, opened, tuple(passed)) if each.defines() == (name,) else each
            )
            try:
                formed = Subroutine(state.name, state.axes, trial, state.result, state.seed)
                if _whole(formed) is given:
                    return formed
            except (ValueError, NotSupported):
                continue
    return None


def _retargeted(body: Body, read: Callable[[Call], Call]) -> Body:
    """``body`` with ``read`` on every call, its own and those of every subroutine it reaches, one object per
    subroutine."""
    done: dict[Subroutine, Subroutine] = {}

    def rebuilt(target: Subroutine) -> Subroutine:
        if target not in done:
            stmts = target.body.map(each)
            seed = None if target.seed is None else rebuilt(target.seed)
            same = stmts == target.body and seed is target.seed
            done[target] = target if same else Subroutine(target.name, target.axes, stmts, target.result, seed)
        return done[target]

    def each(stmt: Statement) -> Statement:
        if not isinstance(stmt, Call):
            return stmt
        stmt = read(stmt)
        target, bound = rebuilt(stmt.target), None if stmt.recur is None else rebuilt(stmt.recur)
        return stmt if target is stmt.target and bound is stmt.recur else Call(stmt.name, target, stmt.args, bound)

    return body.map(each)


def expand_calls(body: Body, only: Collection[Subroutine] | None = None, done: dict | None = None) -> Body:
    """``body`` with every subroutine call expanded, through shared demands and reduction-axis unification.
    The calls are simplified and placed first, so equal calls are one demand. A call of a recurrence stays: a value
    that reads itself has no expansion. The calls its body holds are expanded. With ``only``, the calls of those
    subroutines alone are expanded, in ``body`` and in every subroutine that stays. ``done`` is the subroutines
    that stay, as the expansion that reached this body already wrote them."""
    if not definitions(body):
        return body
    body, closed = read_through(body, only)
    if only is not None:
        only = frozenset(only) | closed
    # A subroutine that stays is written once, however many of the others reach it.
    body, only = _inner_expanded(prepare_body(body), only, None if closed else done)
    targets = tuple(target for target in definitions(body) if target.seed is None and (only is None or target in only))
    if not targets:
        return body
    tags = {target: f"sub{index}" for index, target in enumerate(targets)}
    loops = {tags[target]: BodyAnalysis.from_body(target.body, target.axes) for target in targets}
    loops["root"] = BodyAnalysis.from_body(body)
    builder = Splicer(Program(loops, {}), roots=tuple(("root", w.output) for w, _ in loops["root"].writes), expand=tags)
    builder._sinks()
    # A statement body may end in values rather than writes. Keep every terminal definition
    # live, including unused values beside output writes; normalization is not dead-code removal.
    root = loops["root"]
    for name in root.defs:
        if name in body.ssa_uses:
            continue
        scope = root.scopes[name]
        value = builder._ensure_dep(name, "root", Sigma.IDENTITY, scope)
        builder.insert(Assign(name, Var(value)), scope)
    builder.resolve()
    return Body.coerce(builder.finish())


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
    at its last step alone: its workspace has no step, and each step stores over the one before. A subroutine of ``in_place`` has no
    piece: each call of it in its step (``in_step``) runs the step where it stands and stores what it returns there,
    the loops around the call the piece's, and every other call reads the workspace. A recurrence of ``in_place`` is
    its storing kernel: its workspace is its state, which its body reads one step back where it reads itself."""
    rewritten: dict[Subroutine, Subroutine] = {}
    orders = orders or {}
    # A recurrence called at plain coordinates runs its steps there; one called only steps back, where it is read.
    plain = {stmt.target for stmt in body.iter() if isinstance(stmt, Call) and in_step(stmt.target, stmt.args) == stmt.args}

    def ordered(target: Subroutine, at: tuple) -> tuple:
        return tuple(at[position] for position in orders.get(target, range(len(at))) if position is not None)

    def stored_at(target: Subroutine, at: tuple) -> tuple:
        if target in last:
            return tuple(at[1:]) or (Literal(0, "int"),)
        layout = orders.get(target, range(len(at)))
        return tuple(Literal(0, "int") if position is None else at[position] for position in layout) or (Literal(0, "int"),)

    def read(stmt: Statement, own: Subroutine | None = None):
        if isinstance(stmt, Recur):
            return (Load((stmt.name,), cuts[own], stored_at(own, stmt.args)),) if own in in_place else stmt
        if not isinstance(stmt, Call):
            return stmt
        workspace = cuts.get(stmt.target)
        at = in_step(stmt.target, stmt.args)
        # A step runs where the body itself calls it; a subroutine reads what is stored.
        if workspace is not None and own is None and stmt.target in in_place and at == stmt.args:
            return (stmt.replace(target=over_workspaces(stmt.target)), Write(workspace, stored_at(stmt.target, at), (stmt.name,)))
        if workspace is not None and own is None and stmt.target in in_place - plain and at is not None:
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
        return (stmt.replace(target=over_workspaces(stmt.target)),)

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

    rest = body.map(read)
    return {workspace: piece(target, workspace) for target, workspace in cuts.items() if target not in in_place}, rest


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


def _steps_first(stmt: Statement, states: Collection[str]) -> Statement:
    """``stmt``, where it is a nest of loops one in another around the store of a state, with the loop over the
    steps the outermost: the steps run in order over every cell, each step after the one it reads."""
    chain: list[Loop] = []
    inner = stmt
    while isinstance(inner, Loop):
        chain.append(inner)
        if len(inner.body) != 1 or not isinstance(inner.body[0], Loop):
            break
        inner = inner.body[0]
    if len(chain) < 2:
        return stmt
    names = [loop.axis.name for loop in chain]
    steps = {
        found.index[0].name
        for found in chain[-1].body.iter()
        if isinstance(found, Write) and found.output in states and isinstance(found.index[0], Var)
    }
    first = [loop for loop in chain if loop.axis.name in steps]
    if len(first) != 1 or names[0] in steps:
        return stmt
    order = [*first, *(loop for loop in chain if loop is not first[0])]
    nest: Statement | Body = chain[-1].body
    for loop in reversed(order):
        nest = loop.replace(body=Body.coerce(nest) if not isinstance(nest, Loop) else Body((nest,)))
    return nest


def stored_in_place(body: Body) -> tuple[Body, dict[str, Subroutine]]:
    """``body`` with every recurrence it reaches read from a state of its own, named as the recurrence: the
    recurrence's body runs where ``body`` calls it at plain coordinates and stores the state there, and every other
    call, and every read of the recurrence in its own body, reads the state, one step back from the step it is at.
    A recurrence ``body`` does not run step by step (``in_steps``) — one inside the step of another, one a seed
    reads, one read at a step of the reader's choice — runs its steps ahead of the rest, over its cells. The state's
    seed (``Subroutine.seed``) is what a read finds before the first step: the second value, by state, each reading
    the states of the recurrences it calls."""
    cuts = {target: target.name for target in recurrences(body)}
    if not cuts:
        return body, {}
    called = in_steps(body)
    ahead = []
    for target in (target for target in cuts if target not in called):
        stmts: tuple[Statement, ...] = (Call(target.result, target, tuple(Var(axis.name) for axis in target.axes)),)
        for axis in reversed(target.axes):
            stmts = (Loop(axis, stmts),)
        ahead.extend(stmts)
    in_place = frozenset(cuts)

    def filled(stmt: Statement) -> Statement:
        """A read of a recurrence that ran ahead is a load of its state, at any coordinates: only the nest ahead
        runs its steps. A second run where ``body`` calls it would store the state after its other readers."""
        if isinstance(stmt, Call) and stmt.target.seed is not None and stmt.target not in called:
            return Load((stmt.name,), cuts[stmt.target], stmt.args)
        return stmt

    _, rest = cut_subroutines(Body((*ahead, *body.map(filled))), cuts, in_place=in_place)
    # Each nest is expanded alone: the splicer shares a demand between scopes of one body, not between nests.
    parts = (*(Body((stmt,)) for stmt in rest[: len(ahead)]), Body(rest[len(ahead) :]))
    stored = normalize_body(Body(tuple(stmt for part in parts for stmt in expand_calls(part))))

    def over_states(seed: Subroutine) -> Subroutine:
        at = tuple(Var(axis.name) for axis in seed.axes)
        _, (call,) = cut_subroutines(Body((Call(seed.result, seed, at),)), cuts, in_place=in_place)
        return call.target

    seeds = {name: over_states(target.seed) for target, name in cuts.items()}
    # Normalization orders the loops of a nest its own way; the steps run outermost.
    return _seeds_ahead(tuple(_steps_first(stmt, cuts.values()) for stmt in stored), seeds), seeds


def first_touch(stmts: list[Statement], state: str) -> int | None:
    """Where the first of ``stmts`` that stores or reads ``state``, at any depth, stands: what the state's seed must
    stand ahead of."""
    touched = (
        {each.input if isinstance(each, Load) else each.output for each in Body((stmt,)).iter() if isinstance(each, (Load, Write))}
        for stmt in stmts
    )
    return next((at for at, names in enumerate(touched) if state in names), None)


def _seeds_ahead(stmts: tuple[Statement, ...], seeds: dict[str, Subroutine]) -> Body:
    """``stmts`` with the store of a buffer a state's seed reads ahead of the first statement that stores or reads
    the state. No statement of the storing kernel reads a seed, so normalization may have placed it after."""
    out = list(stmts)
    for state, seed in seeds.items():
        first = first_touch(out, state)
        if first is None:
            continue
        moved = [
            stmt for stmt in out[first:] if any(isinstance(each, Write) and each.output in seed.buffers for each in Body((stmt,)).iter())
        ]
        if moved:
            out = [*out[:first], *moved, *(stmt for stmt in out[first:] if not any(stmt is each for each in moved))]
    return Body(tuple(out))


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
    outlined = Program({"root": analysis}, {}).subroutine("root", write.values[0])
    # A ``0`` is a size-one dim of the state: an axis of one position.
    axes = tuple(
        by_name[entry.name] if isinstance(entry, Var) else Axis(f"_unit{position}", 1) for position, entry in enumerate(write.index)
    )

    def own(stmt: Statement) -> Statement:
        return Recur(stmt.name, stmt.index) if isinstance(stmt, Load) and stmt.input == state else stmt

    # The splicer places a new demand ahead of what it emitted before; the canonical form restores the order.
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


def _inner_expanded(
    body: Body, only: Collection[Subroutine] | None = None, done: dict[Subroutine, Subroutine] | None = None
) -> tuple[Body, frozenset[Subroutine] | None]:
    """``body`` with each subroutine that stays holding its own calls expanded, one object per subroutine: a
    recurrence and its seed, and with ``only`` every subroutine outside it. Where the body calls one, where a
    subroutine it calls does, and where a call names one as the recurrence its target reads. Returns ``only`` too,
    as the body now holds it: a subroutine of it that calls one that stays is another object."""
    done = {} if done is None else done

    def expanded(target: Subroutine, seeds: bool = False) -> Subroutine:
        if target not in done:
            # What stays has its own calls expanded; what is expanded keeps its calls, of what stays.
            stays = seeds or target.seed is not None or (only is not None and target not in only)
            if stays and only is not None and not only.intersection(reached(target.body)):
                inner = target.body  # it calls nothing that is expanded: it stays as it stands
            else:
                inner = expand_calls(target.body, only, done) if stays else target.body.map(visit)
            seed = None if target.seed is None else expanded(target.seed, seeds=True)
            if (inner is target.body or inner == target.body) and seed is target.seed:
                done[target] = target
            elif target.seed is not None:
                done[target] = canonical_subroutine(Subroutine(target.name, target.axes, inner, target.result, seed))
            else:
                done[target] = Subroutine(target.name, target.axes, inner, target.result)
        return done[target]

    def visit(stmt: Statement) -> Statement:
        if not isinstance(stmt, Call):
            return stmt
        target = expanded(stmt.target)
        bound = None if stmt.recur is None else expanded(stmt.recur)
        return stmt if target is stmt.target and bound is stmt.recur else Call(stmt.name, target, stmt.args, bound)

    body = body.map(visit)
    return body, None if only is None else frozenset(done.get(target, target) for target in only)


@dataclass(frozen=True)
class Program:
    """The source DAG and its shared reduction definitions for one complete splice."""

    loops: dict[str, BodyAnalysis]
    splice_edges: dict[tuple[str, str], tuple[str, str]]
    #: Whether a value read at more coordinates than it is computed over is a subroutine too, beside every
    #: reduction: the body a cut rewrites, where each such value is one it can store.
    values: bool = False
    #: Whether a loop's stored value is a subroutine over the cells it is stored at, and a load of the buffer a call
    #: of it: a region joined, with nothing written out where it is read.
    joined: bool = False
    #: Whether a recurrence reads what the region's other loops store as calls of their values (``closed``), as a
    #: kernel that keeps no buffer between its loops must. Without, it loads the buffers the roots keep: the step
    #: of a roll, whose recurrences are closed over the walk once the steps are proved one.
    closes: bool = False
    #: Whether a recurrence closed over the region keeps the calls it reads the other loops through, where it
    #: would have them written out: the region a kernel's form is read off (``written_out``).
    keeps: bool = False

    @cached_method
    def shared_values(self, tag: str) -> frozenset[str]:
        """The values of loop ``tag`` that are subroutines beside its reductions: one an operation reads at more
        coordinates than it is computed over (a row statistic with its scalar tail, a computed operand of a product),
        and one the loop both stores and reads, which its store and its readers then call as one."""
        meta = self.loops[tag]
        if not self.values:
            return frozenset()
        pointwise = {name for name, stmt in meta.defs.items() if isinstance(stmt, (Assign, Select))}
        read = {name: reader.name for reader in meta.defs.values() for name in reader.deps() if name in pointwise}
        wider = {name for name, reader in read.items() if meta.live_axes[name] < meta.live_axes[reader]}
        stored = {value for write, _ in meta.writes for value in write.values}
        return frozenset(wider | (stored & read.keys()))

    @cached_property
    def used_names(self) -> set[str]:
        return set().union(
            *(
                set(meta.body.defined | meta.body.ssa_uses | meta.body.axis_names)
                | {axis.name for scope in meta.scopes.values() for axis in scope.enclosing}
                for meta in self.loops.values()
            )
        )

    @cached_property
    def reduction_depth(self) -> dict[str, dict[str, int]]:
        dependencies = {tag: {} for tag in self.loops}
        for (origin, source), target in self.splice_edges.items():
            dependencies[origin][source] = target
        depths: dict[str, dict[str, int]] = {}
        calls: dict[Subroutine, int] = {}
        order = TopologicalSorter({tag: {origin for origin, _ in edges.values()} for tag, edges in dependencies.items()})
        for tag in order.static_order():
            inputs = {
                source: max((depths[origin][w.value] for w, _ in self.loops[origin].writes if w.output == output), default=0)
                for source, (origin, output) in dependencies[tag].items()
            }
            depths[tag] = reduction_depths(self.loops[tag].body, inputs, calls)
        return depths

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
            raise UnfusableStmt(
                f"splice edge into {tag!r} observes running accumulator {write.value!r}; ordered loop cannot be spliced",
                origin=tag,
            )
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
    def closed(self, origin: str, target: Subroutine) -> Subroutine:
        """The recurrence ``target`` of loop ``origin`` (or its seed) with each load of a buffer another loop of the
        region stores a call of the value stored there, at the coordinates the load names: a recurrence is a value
        of its arguments over the kernel's inputs, and a merged kernel keeps no buffer between its loops. A
        recurrence the stored value reads stays a call, so one recurrence that feeds another is called from it."""
        edges = {source: edge for (tag, source), edge in self.splice_edges.items() if tag == origin}
        if not edges.keys() & set(target.buffers):
            return target

        def read(stmt: Statement) -> Statement:
            if isinstance(stmt, Call):
                return stmt.replace(target=self.closed(origin, stmt.target))
            if not isinstance(stmt, Load) or stmt.input not in edges:
                return stmt
            tag, output = edges[stmt.input]
            write, sigma = self.stored(tag, output, stmt.index)
            value = self.subroutine(tag, write.values[0])
            (name,) = stmt.names
            return Call(name, value, tuple(sigma.apply(Var(param)) for param in value.params))

        seed = None if target.seed is None else self.closed(origin, target.seed)
        if self.keeps:
            # The region as the kernel's form reads it: the recurrence calls the subroutine its other readers call.
            return Subroutine(target.name, target.axes, target.body.map(read), target.result, seed)
        return canonical_subroutine(Subroutine(target.name, target.axes, expand_calls(target.body.map(read)), target.result, seed))

    @cached_property
    def source_stmts(self) -> int:
        return sum(1 for meta in self.loops.values() for _ in meta.body.iter())

    @cached_method
    def subroutine(self, origin: str, name: str) -> Subroutine:
        meta = self.loops[origin]
        scope = meta.scopes[name]
        params = tuple(axis for axis in scope.enclosing if axis.name in meta.live_axes[name])
        builder = Splicer(self, roots=(), outline=(origin, name))
        result = builder._ensure_dep(name, origin, Sigma.IDENTITY, scope)
        builder.resolve()
        if self.joined:
            # A member is written as it stands: the kernel it joins is simplified whole, once.
            return Subroutine(f"{origin}_{name}", params, Body.coerce(builder.finish()), result)
        # A temporary output keeps the returned value live while aliases and unit reductions
        # simplify. It is removed before forming the read-only subroutine.
        body = prepare_body(Body((*builder.finish(), Write(output="_return", index=(), values=(result,)))))
        returned = next(stmt for stmt in body if isinstance(stmt, Write))
        return Subroutine(f"{origin}_{name}", params, Body(stmt for stmt in body if stmt is not returned), returned.value)


class Splicer(BodyBuilder):
    """Build a maximal region, keeping reduction cones as shared calls until the region is whole.

    Worklist dep-resolution is reverse-topological — producers demanded after consumers — so
    the builder's prepend-at-leaf behavior yields defined-before-use ordering. Reusing an already
    emitted producer can invert siblings; normalization restores their topological order.
    """

    def __init__(
        self,
        program: Program,
        *,
        roots: tuple[tuple[str, str], ...],
        outline: tuple[str, str] | None = None,
        expand: dict[Subroutine, str] | None = None,
    ) -> None:
        super().__init__(used_names=program.used_names)
        self.program = program
        self.loops = program.loops
        self.splice_edges = program.splice_edges
        self.roots = roots
        self.outline = outline
        self.expand = expand
        self.bound = frozenset(axis.name for axis in self.loops[outline[0]].scopes[outline[1]].enclosing) if outline else frozenset()
        self._pending: deque[_Demand] = deque()
        self._binding: dict[_BindKey, str] = {}
        self._reduce_axes: dict[tuple[Scope, Expression, int], Axis] = {}
        self._free_vars_by_expression_id: dict[int, tuple[Expression, frozenset[str]]] = {}

    # Construction bound: how many DISTINCT bindings the merged body may take per source
    # statement. The dedup table shares each (stmt, emit scope, σ) binding, and a legitimate
    # splice emits about one binding per input statement — a value read at a few offsets a
    # few. A recurrence left unrolled breaks that sharing: each stage is re-demanded under
    # COMPOSITIONS of σs, so bindings multiply per stage instead of deduplicating (DeepSeek-V4's
    # 20-iteration Sinkhorn chain drove 4.5M distinct bindings from 2,287 input statements and
    # never finished). Such a merge cannot be constructed at any budget; the first binding past
    # the bound raises, and the answer is the roller (``loop/fusion/_recurrence``), never
    # a smaller region — a termination bound, not a fusion-quality gate: placement still owns
    # every cut on a merge that CAN be built.
    # Whole layers legitimately take over a hundred bindings per source statement: the tracer
    # unrolls per-head work into copies that each re-derive the shared input. Hence 256, rather
    # than a bound that would reject those layers; a chain left unrolled doubles per stage.
    _BINDING_RATIO = 256

    def insert(self, stmt: Statement, enclosure: Scope) -> None:
        # A definition's parameters are bound by its call, not by loops in its body.
        super().insert(stmt, Scope(tuple(axis for axis in enclosure.enclosing if axis.name not in self.bound)))

    def resolve(self) -> None:
        while self._pending:
            self._resolve(self._pending.popleft())

    def compact(self) -> Body:
        """The region with every reduction a call of its shared subroutine, and with ``Program.values`` every value
        a cut can store too: the body a cut rewrites."""
        self._sinks()
        self.resolve()
        # Body normalization restores sibling order when a consumer prepends above
        # an already-emitted producer. Reconstruction itself only orders new demands.
        body = Body.coerce(self.finish())
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Compact fusion:\n%s", body)
        return body

    def run(self) -> Body:
        # A region joined leaves as it is: the kernel it forms writes every call out, and keeps the form that
        # writes out only the calls that name no repeated work (``written_out``).
        return self.compact() if self.program.joined else expand_calls(self.compact())

    # -- Seed: every selected root Write, with its value queued -------------

    def _sinks(self) -> None:
        """Emit what the body is for: its stores. A new statement goes ahead of the ones emitted before it, so the
        store of a buffer that seeds a recurrence is emitted last, in loops of its own: it is stored before the
        statements that call the recurrence run."""
        seeds = {name for loop in self.loops.values() for name in seed_buffers(loop.body)}
        self._seed([root for root in self.roots if root[1] not in seeds], apart=False)
        self._seed([root for root in self.roots if root[1] in seeds], apart=True)

    def _seed(self, roots: list[tuple[str, str]], apart: bool) -> None:
        for root_tag, output in roots:
            root = self.loops.get(root_tag)
            if root is None:
                raise NotSupported(f"root names unknown loop {root_tag!r}")
            found = next(((write, scope) for write, scope in root.writes if write.output == output), None)
            if found is None:
                raise NotSupported(f"root loop {root_tag!r} has no Write to {output!r}")
            w, scope = found
            if root.observes_running_accumulator(w, scope):
                raise UnfusableStmt(
                    f"root Write to {w.output!r} observes running accumulator {w.value!r}; ordered loop cannot be spliced",
                    origin=root_tag,
                )
            sigma, call = Sigma(), None
            if apart and self.expand is None:
                # Loops of its own, which no reader's loop shares: the seed is stored whole before any reader runs.
                axes = {axis: Axis(self.fresh(axis.name), axis.extent) for axis in scope.enclosing}
                sigma = Sigma({axis.name: Var(fresh.name) for axis, fresh in axes.items()})
                scope = Scope(tuple(axes.values()))
            if not apart and (self.program.joined or (self.program.values and isinstance(root.defs[w.value], (Assign, Select)))):
                # The stored value is the subroutine its readers call (``Program.shared_values``): a value the body
                # stores and reads is one value, and a seam.
                definition = self.program.subroutine(root_tag, w.value)
                v_bound = self.fresh(w.value)
                call = Call(v_bound, definition, tuple(Var(name) for name in definition.params))
            else:
                v_bound = self._ensure_dep(w.value, root_tag, sigma, scope)
            # A scatter's index and guard read values of the body too: they are demanded like the stored
            # value, and the store keeps its guard.
            guard = root.guards.get(id(w))
            read = {name for expression in (*w.index, *(() if guard is None else (guard,))) for name in expression.free_vars()}
            rename = {name: Var(self._ensure_dep(name, root_tag, sigma, scope)) for name in read if name in root.defs}
            store = Write(
                output=w.output,
                index=tuple(sigma.apply(e).substitute(rename) for e in w.index),
                values=(v_bound,),
                value_dtype=w.value_dtype,
                atomic=w.atomic,
                swizzle=w.swizzle,
            )
            if guard is not None:
                store = Cond(cond=sigma.apply(guard).substitute(rename), body=(store,))
            self.insert(store, scope)
            if call is not None:
                self.insert(call, scope)

    # -- Dep binding: look up or queue --------------------------------------

    def _ensure_dep(self, name: str, origin: str, sigma: Sigma, ref_scope: Scope) -> str:
        """Return the merged-body name for ``(origin, name)`` at the emit
        scope induced by ``ref_scope`` and σ. Queue a new demand the first
        time the key is seen.
        """
        meta = self.loops[origin]
        if name not in meta.defs:
            raise NotSupported(f"_ensure_dep: {name!r} is not defined in loop {origin!r}")

        # A parameter of a subroutine is no loop around a statement that does not read it: the statement is emitted
        # where the coordinates it reads are bound, so two calls that differ in that parameter alone share it.
        around = meta.scopes[name].enclosing
        if self.expand is not None and origin != "root":
            around = tuple(axis for axis in around if axis.name in meta.live_axes[name])
        required_axes = tuple(
            mapped for axis in around for mapped in _remap_axis_names(axis, sigma, ref_scope, free_vars=self._expression_free_vars)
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
        if len(self._binding) >= self._BINDING_RATIO * self.program.source_stmts:
            raise UnfusableStmt(
                f"the merged body takes over {self._BINDING_RATIO} bindings per source statement, at {name!r} of loop "
                f"{origin!r} — the region's σ-bindings multiply instead of deduplicating: a recurrence the roller did not roll",
                origin=origin,
            )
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
            edge = self.splice_edges.get((d.origin, stmt.input))
            if edge is not None:
                target_tag, target_output_buf = edge
                self._resolve_splice_load(stmt, d, target_tag, target_output_buf)
            else:
                self._resolve_plain(stmt, d)
        elif (
            self.expand is None
            and (d.origin, d.name) != self.outline
            and (isinstance(stmt, Accum) or d.name in self.program.shared_values(d.origin))
        ):
            target = self.program.subroutine(d.origin, d.name)
            args = tuple(d.sigma.apply(Var(name)) for name in target.params)
            self.insert(Call(d.bound_as, target, args), d.demand_scope)
        elif isinstance(stmt, Accum):
            self._resolve_accum(stmt, d)
        elif isinstance(stmt, Call) and self.expand is not None and stmt.target in self.expand:
            if stmt.target.seed is not None:
                # A recurrence's steps are a loop, and a read of it is no value to expand: the demand reading drops
                # the guards of its arguments only because it stays a call.
                raise RuntimeError(f"a call of the recurrence {stmt.target.name!r} cannot be expanded")
            rename = {
                arg: Var(self._ensure_dep(arg, d.origin, d.sigma, d.demand_scope))
                for arg in stmt.deps()
                if arg in self.loops[d.origin].defs
            }
            args = tuple(d.sigma.apply(arg).substitute(rename) for arg in stmt.args)
            sigma = _canonical(Sigma(dict(zip(stmt.target.params, args, strict=True))), d.demand_scope)
            value = self._ensure_dep(stmt.target.result, self.expand[stmt.target], sigma, d.demand_scope)
            self.insert(Assign(name=d.bound_as, value=Var(value)), d.demand_scope)
        elif isinstance(stmt, (Assign, Select, Let, Recur, Call)):
            # A ``Let`` is a pure binding like an ``Assign``: the twisted carrier's injected literal, an index bound once.
            if isinstance(stmt, Call) and self.program.closes and stmt.target.seed is not None:
                # A recurrence is a value of its arguments over the kernel's inputs: what it loads of another loop
                # of the region is a call of the value stored there.
                stmt = stmt.replace(target=self.program.closed(d.origin, stmt.target))
            self._resolve_plain(stmt, d)
        else:
            raise NotSupported(f"_resolve: unsupported stmt type {type(stmt).__name__} for {d.name!r} in loop {d.origin!r}")

    def _resolve_plain(self, stmt: Statement, d: _Demand) -> None:
        """Resolve SSA operands, leaving coordinates to σ, for an ordinary scalar binding."""
        meta = self.loops[d.origin]
        rename = {v: self._ensure_dep(v, d.origin, d.sigma, d.demand_scope) for v in stmt.deps() if v in meta.defs}
        rename[stmt.name] = d.bound_as
        self.insert(stmt.rewrite(lambda n: rename.get(n, n), d.sigma), d.demand_scope)

    def _resolve_splice_load(self, stmt: Load, d: _Demand, target_tag: str, target_output_buf: str) -> None:
        """A Load that's a splice edge to another registered loop — emit a
        copy alias and queue the target loop's ``Write.value`` under the
        solved σ. The target's expression chain reconstructs piecemeal over
        subsequent iterations. ``target_output_buf`` selects which ``Write``
        of the target is the splice source when the target has multiple outputs."""
        source_meta = self.loops[d.origin]
        index_rename = {
            name: Var(self._ensure_dep(name, d.origin, d.sigma, d.demand_scope)) for name in stmt.deps() if name in source_meta.defs
        }
        effective_index = tuple(d.sigma.apply(e).substitute(index_rename) for e in stmt.index)
        target_write, sigma = self.program.stored(target_tag, target_output_buf, effective_index)
        sigma = _canonical(sigma, d.demand_scope)
        if self.program.joined:
            value = self.program.subroutine(target_tag, target_write.value)
            self.insert(Call(d.bound_as, value, tuple(sigma.apply(Var(param)) for param in value.params)), d.demand_scope)
            return
        v_bound = self._ensure_dep(target_write.value, target_tag, sigma, d.demand_scope)
        self.insert(Assign(d.bound_as, Var(v_bound)), d.demand_scope)

    def _resolve_accum(self, stmt: Accum, d: _Demand) -> None:
        """Queue the value under a shared iteration scope for independent reductions of equal extent that walk
        the same range, the range read at the coordinates the reader binds."""
        orig_axis = self.loops[d.origin].reduce_axes[stmt.name]
        walked = self.loops[d.origin].reduce_ranges.get(stmt.name)
        if walked is not None:
            walked = tuple(d.sigma.apply(bound) for bound in walked)
        key = (d.demand_scope, orig_axis.extent.expression, self.program.reduction_depth[d.origin][stmt.name], walked)
        reduce_axis = self._reduce_axes.get(key)
        if reduce_axis is None:
            reduce_axis = self._reduce_axes[key] = Axis(name=self.fresh(orig_axis.name), extent=orig_axis.extent)
            if walked is not None:
                self.walk(reduce_axis, walked)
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


def _canonical(sigma: Sigma, scope: Scope) -> Sigma:
    """``sigma`` with each binding simplified under the ranges of ``scope``'s axes, so two readers
    that spell one address differently — the block of the even nibble, ``2·a / 16``, and of the odd,
    ``(2·a + 1) / 16`` — demand one binding, not two: the dedup table keys on the spelling."""
    ctx = SimplifyCtx.empty()
    for axis in scope.enclosing:
        if axis.extent.is_static:
            extent = axis.extent.as_static()
            ctx = ctx.extend(axis.name, Interval(0, extent - 1), Literal(extent, "int"))
    return Sigma({name: expression.simplify(ctx) for name, expression in sigma.mapping.items()})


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
