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
from dataclasses import dataclass, field
from functools import cached_property
from graphlib import TopologicalSorter

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Expression, Interval, Literal, SimplifyCtx, Var
from emmy.compiler.ir.loop.analysis import BodyAnalysis, Scope
from emmy.compiler.ir.loop.builder import BodyBuilder
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Carry,
    Recur,
    Cond,
    Let,
    Load,
    Loop,
    Select,
    Statement,
    Subroutine,
    Write,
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


def expand_calls(body: Body) -> Body:
    """``body`` with every subroutine call expanded, through shared demands and reduction-axis unification.
    The calls are simplified and placed first, so equal calls are one demand. A call of a recurrence stays: a value
    that reads itself has no expansion. The calls its body holds are expanded."""
    if not definitions(body):
        return body
    body = _recurrences_expanded(prepare_body(body))
    targets = tuple(target for target in definitions(body) if target.seed is None)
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
):
    """``body`` cut at every subroutine of ``cuts``, each named with the workspace that holds its value: the piece
    that writes each workspace, and the rest of ``body`` reading them. ``orders`` gives, per subroutine, the order its
    parameters index the workspace in, where that is not their own; a ``None`` there is a size-one dimension, indexed
    at 0. A subroutine with no parameter is stored in one cell.

    A recurrence's piece is the kernel of its steps. A subroutine of ``in_place`` has no piece: each call of it
    in its step (``in_step``) runs the step where it stands and stores what it returns there, the loops around the
    call the piece's, and every other call reads the workspace. A recurrence of ``in_place`` is its storing kernel:
    its workspace is its state, which its body reads one step back where it reads itself."""
    rewritten: dict[Subroutine, Subroutine] = {}
    orders = orders or {}
    # A recurrence called at plain coordinates runs its steps there; one called only steps back, where it is read.
    plain = {stmt.target for stmt in body.iter() if isinstance(stmt, Call) and in_step(stmt.target, stmt.args) == stmt.args}

    def ordered(target: Subroutine, at: tuple) -> tuple:
        return tuple(at[position] for position in orders.get(target, range(len(at))) if position is not None)

    def stored_at(target: Subroutine, at: tuple) -> tuple:
        layout = orders.get(target, range(len(at)))
        return tuple(Literal(0, "int") if position is None else at[position] for position in layout) or (Literal(0, "int"),)

    def read(stmt: Statement, own: Subroutine | None = None):
        if isinstance(stmt, Recur):
            return (Load((stmt.name,), cuts[own], stored_at(own, stmt.args)),) if own in in_place else stmt
        if not isinstance(stmt, Call):
            return stmt
        workspace = cuts.get(stmt.target)
        at = in_step(stmt.target, stmt.args)
        if workspace is not None and stmt.target in in_place and at == stmt.args:
            return (stmt.replace(target=over_workspaces(stmt.target)), Write(workspace, stored_at(stmt.target, at), (stmt.name,)))
        if workspace is not None and stmt.target in in_place - plain and at is not None:
            value = f"{stmt.name}__step"
            return (
                Call(value, over_workspaces(stmt.target), at),
                Write(workspace, stored_at(stmt.target, at), (value,)),
                Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),
            )
        if workspace is not None:
            return (Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),)
        return (stmt.replace(target=over_workspaces(stmt.target)),)

    def over_workspaces(target: Subroutine) -> Subroutine:
        """``target`` with the cut values its body calls, and itself where it is a recurrence, read from their
        workspaces; one object for all its calls."""
        found = rewritten.get(target)
        if found is None:
            body = target.body.map(lambda stmt: read(stmt, target))
            seed = None if target in in_place else target.seed
            found = rewritten[target] = Subroutine(target.name, target.axes, body, target.result, seed)
        return found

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
    unit = all(isinstance(arg, Var) or (arg == Literal(0, "int") and axis.extent == 1) for arg, axis in zip(at, target.axes))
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
    """``body`` with every recurrence it calls read from a state of its own, named as the recurrence: the
    recurrence's body runs where ``body`` calls it at plain coordinates and stores the state there, and every other
    call, and every read of the recurrence in its own body, reads the state, one step back from the step it is at.
    A recurrence ``body`` calls in no step of its own — one inside the step of another — runs its steps ahead of the
    rest, over its cells. The state's seed (``Subroutine.seed``) is what a read finds before the first step: the
    second value, by state."""
    cuts = {target: target.name for target in definitions(body) if target.seed is not None}
    if not cuts:
        return body, {}
    called = {stmt.target for stmt in body.iter() if isinstance(stmt, Call) and in_step(stmt.target, stmt.args) is not None}
    ahead = []
    for target in (target for target in cuts if target not in called):
        stmts: tuple[Statement, ...] = (Call(target.result, target, tuple(Var(axis.name) for axis in target.axes)),)
        for axis in reversed(target.axes):
            stmts = (Loop(axis, stmts),)
        ahead.extend(stmts)
    _, rest = cut_subroutines(Body((*ahead, *body)), cuts, in_place=frozenset(cuts))
    # Each nest is expanded alone: the splicer shares a demand between scopes of one body, not between nests.
    parts = (*(Body((stmt,)) for stmt in rest[: len(ahead)]), Body(rest[len(ahead) :]))
    stored = normalize_body(Body(tuple(stmt for part in parts for stmt in expand_calls(part))))
    # Normalization orders the loops of a nest its own way; the steps run outermost.
    return Body(tuple(_steps_first(stmt, cuts.values()) for stmt in stored)), {name: target.seed for target, name in cuts.items()}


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

    target = Subroutine(state, axes, *_in_order(expand_calls(outlined.body).map(own), outlined.result), seed)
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


def _in_order(body: Body, result: str) -> tuple[Body, str]:
    """A subroutine's ``body`` and its ``result`` with every statement after those it reads: the splicer places a
    new demand ahead of what it emitted before, and normalization restores the order (and renames the values)."""
    returned = "__returned"
    stored = normalize_body(Body((*body, Write(returned, (Literal(0, "int"),), (result,)))))
    (write,) = (stmt for stmt in stored if isinstance(stmt, Write) and stmt.output == returned)
    return Body(tuple(stmt for stmt in stored if stmt is not write)), write.values[0]


def _recurrences_expanded(body: Body) -> Body:
    """``body`` with each recurrence it calls holding its own calls expanded, one object per recurrence."""
    done: dict[Subroutine, Subroutine] = {}

    def expanded(target: Subroutine) -> Subroutine:
        if target not in done:
            inner = expand_calls(target.body)
            if inner is target.body:
                done[target] = target
            else:
                done[target] = Subroutine(target.name, target.axes, *_in_order(inner, target.result), target.seed)
        return done[target]

    def visit(stmt: Statement) -> Statement:
        if isinstance(stmt, Call) and stmt.target.seed is not None:
            target = expanded(stmt.target)
            return stmt if target is stmt.target else stmt.replace(target=target)
        return stmt

    return body.map(visit)


@dataclass(frozen=True)
class Program:
    """The source DAG and its shared reduction definitions for one complete splice."""

    loops: dict[str, BodyAnalysis]
    splice_edges: dict[tuple[str, str], tuple[str, str]]
    #: The name each loop's carried state takes in the merged body, by ``(loop, state)``: a state is a buffer of its
    #: kernel's own, and two loops of a region may each call theirs by one name. Empty where one body is spliced
    #: alone (the expansion of its calls), which keeps its names.
    states: dict[tuple[str, str], str] = field(default_factory=dict)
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
        self._carried: dict[tuple[str, str | None], dict[Axis, Axis]] = {}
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
        # Calls are storage sharing while the region is built: the body that leaves holds every operation.
        return expand_calls(self.compact())

    # -- Seed: every selected root Write, with its value queued -------------

    def _sinks(self) -> None:
        """Emit what the body is for: its stores and the states it carries. A new statement goes ahead of the ones
        emitted before it, so the store of a buffer that seeds a state is emitted after the state: it is stored
        before the loop that starts from it runs."""
        seeds = {carry.seed for loop in self.loops.values() for carry, _ in loop.carries if isinstance(carry.seed, str)}
        self._seed([root for root in self.roots if root[1] not in seeds], apart=False)
        for tag in self.loops:
            self._carry(tag)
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
            # A store under a loop that carries a state is a statement of that step (``_steps``).
            stored = scope
            sigma, scope = self._steps(root_tag, scope, output if apart else None)
            call = None
            if self.program.values and scope is stored and isinstance(root.defs[w.value], (Assign, Select)):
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

    def _carry(self, tag: str) -> None:
        """Emit the carried states of loop ``tag``: each ``Carry`` under the loops of its own nest, the loop over the
        steps among them, with the value it defines demanded there. A state is a sink of the body like a ``Write``,
        and no reader's coordinates reach it: the steps run once, in order, whoever reads the state they leave."""
        for carry, scope in self.loops[tag].carries:
            sigma, own = self._steps(tag, scope)
            value = self._ensure_dep(carry.value, tag, sigma, own)
            name = self.program.states.get((tag, carry.name), carry.name)
            self.insert(carry.replace(name=name, value=value, index=tuple(sigma.apply(entry) for entry in carry.index)), own)

    def _steps(self, tag: str, scope: Scope, seed: str | None = None) -> tuple[Sigma, Scope]:
        """``scope`` of loop ``tag`` in the merged body, where it lies under a loop that carries a state: the loops
        of that nest under names of their own, and the σ that takes the loop's coordinates to them. The steps of a
        recurrence are no reader's loop, so they share an axis with no other loop of the region. Nor do the loops
        that store ``seed``, the buffer a state starts from: they run before that state's steps, where a reader's
        loop may have to run after them. Any other scope is itself."""
        carrying = {carry.step for carry, _ in self.loops[tag].carries}
        stepped = any(axis.name in carrying for axis in scope.enclosing)
        if self.expand is not None or not (stepped or seed):
            return Sigma(), scope
        axes = self._carried.setdefault((tag, None if stepped else seed), {})
        for axis in scope.enclosing:
            if axis not in axes:
                axes[axis] = Axis(self.fresh(axis.name), axis.extent)
        return Sigma({axis.name: Var(axes[axis].name) for axis in scope.enclosing}), Scope(tuple(axes[axis] for axis in scope.enclosing))

    def _stored_state(self, target: BodyAnalysis, write: Write, scope: Scope) -> Carry | None:
        """The carried state ``write`` stores as each step leaves it, where it stores one: the store of a rolled
        recurrence that keeps the last state alone, which a reader after the loop reads as the state itself."""
        return next(
            (
                carry
                for carry, carried in target.carries
                if carried == scope and write.values == (carry.value,) and tuple(write.index) == tuple(carry.cell)
            ),
            None,
        )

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
            state = self.program.states.get((d.origin, stmt.input))
            if state is not None:
                # A read of the loop's own state, one step back or after its steps: the state under its merged name.
                self._resolve_plain(stmt.replace(input=state), d)
            elif edge is not None:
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
        target = self.loops[target_tag]
        found = next(((w, scope) for w, scope in target.writes if w.output == target_output_buf), None)
        if found is None:
            raise NotSupported(
                f"splice edge into {target_tag!r}: no Write with output={target_output_buf!r} "
                f"(target writes {[w.output for w, _ in target.writes]}) — usually a buf-name != node-id mismatch on the producer"
            )
        target_write, target_scope = found
        if target.observes_running_accumulator(target_write, target_scope):
            raise UnfusableStmt(
                f"splice edge into {target_tag!r} observes running accumulator {target_write.value!r}; ordered loop cannot be spliced",
                origin=target_tag,
            )
        source_meta = self.loops[d.origin]
        index_rename = {
            name: Var(self._ensure_dep(name, d.origin, d.sigma, d.demand_scope)) for name in stmt.deps() if name in source_meta.defs
        }
        effective_index = tuple(d.sigma.apply(e).substitute(index_rename) for e in stmt.index)
        sigma = _solve_sigma(target_write.index, effective_index, target.body.axis_names)
        if sigma is None:
            raise NotSupported(f"σ-solve failed pairing target write index {target_write.index} against reader index {effective_index}")
        # A store under a loop its index does not name stores over itself every trip: a reader reads the last one,
        # the state a recurrence that keeps its last state alone ends with.
        for axis in target_scope.enclosing:
            if axis.name not in sigma.mapping:
                sigma = sigma.extend(axis.name, Literal(axis.extent.as_static() - 1, "int"))
        v_bound = self._ensure_dep(target_write.value, target_tag, _canonical(sigma, d.demand_scope), d.demand_scope)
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
