"""Body assembly for fusion: demand reconstruction over statement analyses and splice edges.

It builds a region with each source reduction a call of a shared subroutine, and that is the body the kernel keeps.
A reader that needs every operation reads it with each subroutine as its storage says (``written_out``,
``stored_in_place``). The same reconstruction over one kernel's body written out, with every value a cut can store a
call too (``Program.values``), is the body a cut rewrites. It consumes analyses and edges, never graph nodes or
LoopOps: the splicer chooses graph regions and wraps the resulting Body in a validated LoopOp.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import cached_property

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
    expand_calls,
    outline_value,
    prepare_body,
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
    """Definitions in dependency order, each visited once regardless of the number of calls."""
    seen: set[Subroutine] = set()
    out: list[Subroutine] = []

    def visit(stmts: Body) -> None:
        for stmt in stmts.iter():
            if isinstance(stmt, Call) and stmt.target not in seen:
                seen.add(stmt.target)
                visit(stmt.target.body)
                out.append(stmt.target)

    visit(body)
    return tuple(out)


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
    call reads the workspace. Any other has its piece, and every call of it reads the workspace."""
    rewritten: dict[Subroutine, Subroutine] = {}
    orders = orders or {}
    stepped = in_steps(body) & in_place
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
        if own is None and stmt.target in stepped and at == stmt.args:
            return (stmt.replace(target=over_workspaces(stmt.target)), Write(workspace, stored_at(stmt.target, at), (stmt.name,)))
        if own is None and stmt.target in stepped - plain and at is not None:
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

    rest = _stores_last(body.map(read), {cuts[target] for target in stepped})
    return {workspace: piece(target, workspace) for target, workspace in cuts.items() if target not in stepped}, rest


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
    """``body`` as a reader that needs every operation reads it, each subroutine as its storage says. A subroutine
    that is no recurrence is computed where it is read (``written_out``). Every recurrence ``body`` reaches is read
    from a state of its own, named as the recurrence: the recurrence's body runs where ``body`` calls it at plain
    coordinates and stores the state there, and every other call, and every read of the recurrence in its own body,
    reads the state, one step back from the step it is at. A recurrence ``body`` does not run step by step
    (``in_steps``) — one inside the step of another, one a seed reads, one read at a step of the reader's choice —
    runs its steps ahead of the rest, over its cells. The state's seed (``Subroutine.seed``) is what a read finds
    before the first step: the second value, by state, each reading the states of the recurrences it calls."""
    body = written_out(body)
    cuts = {target: target.name for target in recurrences(body)}
    if not cuts:
        return body, {}
    in_place = frozenset(cuts)
    ahead, rest = cut_subroutines(body, cuts, in_place=in_place)
    # Each nest is expanded alone, among its own loops; the normal form of the whole then shares what two nests hold.
    stored = written_out(Body(tuple(stmt for part in (*ahead.values(), rest) for stmt in expand_calls(part))))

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
    """The loops of a region as one body. The value a loop stores is a subroutine over the coordinates it reads
    (``outline_value``), and a load of a buffer another loop of the region stores is a call of it at the cell the
    load names. ``edges`` says which loads those are, ``(loop, buffer)`` to the loop and the output that stores it.
    ``roots`` are the stores the body keeps, ``(loop, output)``: each root loop stands in the body as it is, with
    its reads of the other loops calls. Nothing is written out where it is read: what stays a subroutine is the
    normal form's to say.

    With ``close`` a recurrence of a loop reads the region's other loops by calls too, in its step and in its seed,
    as a kernel that keeps no buffer between its loops must. Without, it loads the buffers ``roots`` keeps, and the
    store of such a buffer stands ahead of every other root."""
    program = Program({tag: BodyAnalysis.from_body(body) for tag, body in loops.items()}, edges)
    members: dict[str, Body] = {}
    values: dict[tuple[str, str], tuple[Subroutine, tuple[str, ...]]] = {}
    over: dict[tuple[str, Subroutine], Subroutine] = {}

    def member(tag: str) -> Body:
        """Loop ``tag`` with each read of another loop of the region a call."""
        if tag not in members:
            members[tag] = loops[tag].map(lambda stmt: read(tag, stmt))
        return members[tag]

    def read(tag: str, stmt: Statement) -> Statement:
        if isinstance(stmt, Call):
            target = called(tag, stmt.target)
            return stmt if target is stmt.target else stmt.replace(target=target)
        if not isinstance(stmt, Load) or (tag, stmt.input) not in edges:
            return stmt
        origin, output = edges[tag, stmt.input]
        _, sigma = program.stored(origin, output, stmt.index)
        target, at = value(origin, output)
        (name,) = stmt.names
        return Call(name, target, tuple(sigma.apply(Var(axis)) for axis in at))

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

    def value(tag: str, output: str) -> tuple[Subroutine, tuple[str, ...]]:
        """The value loop ``tag`` stores to ``output`` as a subroutine, and the coordinates of the loop its
        parameters are."""
        key = (tag, output)
        if key not in values:
            (write,) = (write for write, _ in program.loops[tag].writes if write.output == output)
            found = outline_value(_storing(member(tag), (output,)), write.values[0])
            if found is None:
                raise NotSupported(f"the value loop {tag!r} stores to {output!r} is no subroutine")
            kept, target = found
            (call,) = (stmt for stmt in kept.iter_of_type(Call) if stmt.name == write.values[0])
            values[key] = (target, tuple(arg.name for arg in call.args))
        return values[key]

    seeds = {name for body in loops.values() for name in seed_buffers(body)}
    nests: list[Statement] = []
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
                        f"root Write to {output!r} observes running accumulator {found[0].value!r}; ordered loop cannot be spliced",
                        origin=tag,
                    )
            nests.extend(_storing(member(tag), kept))
    return Body(nests)


def _storing(body: Body, outputs: Collection[str]) -> Body:
    """``body`` storing ``outputs`` alone, with what only its other stores read gone."""
    return body.map(lambda stmt: () if isinstance(stmt, Write) and stmt.output not in outputs else stmt).pruned(())


@dataclass(frozen=True)
class Program:
    """The source DAG and its shared reduction definitions for one complete splice."""

    loops: dict[str, BodyAnalysis]
    splice_edges: dict[tuple[str, str], tuple[str, str]]
    #: Whether a value read at more coordinates than it is computed over is a subroutine too, beside every
    #: reduction: the body a cut rewrites, where each such value is one it can store.
    values: bool = False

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
        # A temporary output keeps the returned value live while aliases and unit reductions
        # simplify. It is removed before forming the read-only subroutine.
        body = prepare_body(Body((*builder.finish(), Write(output="_return", index=(), values=(result,)))))
        returned = next(stmt for stmt in body if isinstance(stmt, Write))
        return Subroutine(f"{origin}_{name}", params, Body(stmt for stmt in body if stmt is not returned), returned.value)


class Splicer(BodyBuilder):
    """Build a maximal region, each reduction cone a call of a shared subroutine.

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
    ) -> None:
        super().__init__(used_names=program.used_names)
        self.program = program
        self.loops = program.loops
        self.splice_edges = program.splice_edges
        self.roots = roots
        self.outline = outline
        self.bound = frozenset(axis.name for axis in self.loops[outline[0]].scopes[outline[1]].enclosing) if outline else frozenset()
        self._pending: deque[_Demand] = deque()
        self._binding: dict[_BindKey, str] = {}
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
        """The region with every reduction a call of its shared subroutine, the body its kernel keeps, and with
        ``Program.values`` every value a cut can store too: the body a cut rewrites."""
        self._sinks()
        self.resolve()
        # Body normalization restores sibling order when a consumer prepends above
        # an already-emitted producer. Reconstruction itself only orders new demands.
        body = Body.coerce(self.finish())
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Compact fusion:\n%s", body)
        return body

    # -- Seed: every selected root Write, with its value queued -------------

    def _sinks(self) -> None:
        """Emit what the body is for: its stores. A new statement goes ahead of the ones emitted before it, so the
        store of a buffer that seeds a recurrence is emitted last, in loops of its own: it is stored before the
        statements that call the recurrence run."""
        seeds = {name for loop in self.loops.values() for name in seed_buffers(loop.body)}
        self._seed([root for root in self.roots if root[1] not in seeds], apart=False)
        self._seed([root for root in self.roots if root[1] in seeds], apart=True)

    def _seed(self, roots: list[tuple[str, str]], apart: bool) -> None:
        calls: list[tuple[Call, Scope]] = []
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
            sigma = Sigma()
            if apart:
                # Loops of its own, which no reader's loop shares: the seed is stored whole before any reader runs.
                axes = {axis: Axis(self.fresh(axis.name), axis.extent) for axis in scope.enclosing}
                sigma = Sigma({axis.name: Var(fresh.name) for axis, fresh in axes.items()})
                scope = Scope(tuple(axes.values()))
            if self.program.values and not apart and isinstance(root.defs[w.value], (Assign, Select)):
                # The stored value is the subroutine its readers call (``Program.shared_values``): a value the body
                # stores and reads is one value, and a seam. Two stores of it in one scope read one call.
                key = (root_tag, w.value, scope, sigma)
                v_bound = self._binding.get(key)
                if v_bound is None:
                    v_bound = self._binding[key] = self.fresh(w.value)
                    definition = self.program.subroutine(root_tag, w.value)
                    calls.append((Call(v_bound, definition, tuple(Var(name) for name in definition.params)), scope))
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
        # A call stands ahead of every store: a value that reads a buffer the body stores reads it as it was.
        for call, scope in calls:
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
        elif (d.origin, d.name) != self.outline and (isinstance(stmt, Accum) or d.name in self.program.shared_values(d.origin)):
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
        v_bound = self._ensure_dep(target_write.value, target_tag, _canonical(sigma, d.demand_scope), d.demand_scope)
        self.insert(Assign(d.bound_as, Var(v_bound)), d.demand_scope)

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
