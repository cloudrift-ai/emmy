"""The cut as a rewrite of a kernel's outlined body.

A stored Loop kernel holds every operation. Its outlined body (:func:`outlined`) is computed from it where a cut reads
it: every seam a call of a subroutine, named by its content. Cutting a subroutine leaves a piece that stores the
subroutine's value over its parameters into a workspace, and turns every call of it into a load of that workspace at
the call's arguments: in the root, in the other subroutines, and in the other pieces. A kernel that stores outputs
with nothing computed in common has a second kind of seam: the outputs one piece takes, with what only they read. No
buffer is added for that one.

Each body that comes back forms a kernel like any other, its calls expanded: it is lifted once, from its own body, and
a further cut of it is the same rewrite of its own outlined body.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F32
from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Expression, Interval, Literal, SimplifyCtx, Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.analysis import BodyAnalysis
from emmy.compiler.ir.loop.assembly import Program, Splicer, UnfusableStmt, definitions, expand_calls, read_again
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Carry,
    Init,
    Let,
    Load,
    Loop,
    Select,
    Statement,
    Subroutine,
    Write,
    dtype_promote,
    normalize_body,
    simplify_body,
)
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import assign_dtype, owns_outputs_it_cannot_bind
from emmy.compiler.pipeline.knob import consume_kernel_row
from emmy.compiler.pipeline.passes.loop.fusion._region import build_merged_region, live_outputs_of, wrap_multi_output_fragment
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._split import input_fragment
from emmy.compiler.pipeline.passes.tile._twist import rewrite_twisted
from emmy.compiler.structural import digest
from emmy.compiler.tensor import Tensor

#: The node hint a cut leaves on every kernel it mints. A graph fact, like op provenance: each such kernel is a new
#: kernel, which reads only the pins that name it, and the schedule pass reads it as one piece of a cut kernel set.
PIECE = "cut.piece"

#: The temporary every piece of a placement cut travels under while the fragment is spliced in.
#: One suffix per rewrite (``_split`` mints ``__split``), so a fragment's names say which decision
#: minted them.
_PLACED = "__placed"

#: The most coordinates an argument of a value read at other coordinates is evaluated at, to hold it in range.
_POINTS = 1 << 16

#: Joins the two seams of a JOINED key, ``PLACE@<subroutine>+<output region>``.
JOIN = "+"


@dataclass(frozen=True)
class Seam:
    """One place a kernel can be cut: a subroutine whose value a piece stores (``target``), or the outputs a piece
    takes with what only they read (``outputs``). ``spelling`` is its ``PLACE`` key: the subroutine's name, which is
    its content's, or ``store.<n>`` for the region of the kernel's ``n``-th store."""

    spelling: str
    target: Subroutine | None = None
    outputs: tuple[str, ...] = ()


def cut_subroutines(body: Body, cuts: dict[Subroutine, str], orders: dict[Subroutine, tuple[int | None, ...]] | None = None):
    """``body`` cut at every subroutine of ``cuts``, each named with the workspace that holds its value: the piece
    that writes each workspace, and the rest of ``body`` reading them. ``orders`` gives, per subroutine, the order its
    parameters index the workspace in, where that is not their own; a ``None`` there is a size-one dimension, indexed
    at 0. A subroutine with no parameter is stored in one cell."""
    rewritten: dict[Subroutine, Subroutine] = {}
    orders = orders or {}

    def ordered(target: Subroutine, at: tuple) -> tuple:
        return tuple(at[position] for position in orders.get(target, range(len(at))) if position is not None)

    def stored_at(target: Subroutine, at: tuple) -> tuple:
        layout = orders.get(target, range(len(at)))
        return tuple(Literal(0, "int") if position is None else at[position] for position in layout) or (Literal(0, "int"),)

    def reads_workspaces(stmts: Body) -> Body:
        return stmts.map(read)

    def read(stmt: Statement):
        if not isinstance(stmt, Call):
            return stmt
        workspace = cuts.get(stmt.target)
        if workspace is not None:
            return (Load((stmt.name,), workspace, stored_at(stmt.target, stmt.args)),)
        return (stmt.replace(target=over_workspaces(stmt.target)),)

    def over_workspaces(target: Subroutine) -> Subroutine:
        """``target`` with the cut values its body calls read from their workspaces; one object for all its calls."""
        found = rewritten.get(target)
        if found is None:
            found = rewritten[target] = Subroutine(target.name, target.axes, reads_workspaces(target.body), target.result)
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

    return {workspace: piece(target, workspace) for target, workspace in cuts.items()}, reads_workspaces(body)


def workspace_orders(body: Body, targets, units: tuple[int, ...] = ()) -> dict[Subroutine, tuple[int | None, ...]]:
    """For each of ``targets``, the order its parameters index its workspace in: the order the parameters and loops
    around its first call bind the coordinates the call names, so a workspace is laid out as the kernel that reads it
    walks it. A call that names something else than one coordinate per parameter keeps the parameters' own order.

    ``units`` are the size-one axes the kernel's placement holds, each as the number of the placement's other axes
    ahead of it: the row the lift binds back, a matvec's unit row. A workspace keeps them, as the value has them in
    the kernel (``None``, a size-one dimension), ahead of its first parameter that is not bound by one of the
    placement's axes ahead of the unit, which are the loops around every store of ``body``, outermost first. A piece
    that computes what a program's kernel computes then stores it in the shape that kernel does, and is that kernel.
    A sum of products whose parameters only index its loads keeps none: its workspace is laid out in the
    contraction's own coordinates."""
    out: dict[Subroutine, tuple[int | None, ...]] = {}
    for stmts, bound in ((body, ()), *((target.body, target.axes) for target in definitions(body))):
        scopes = BodyAnalysis.from_body(stmts, bound).scopes
        for call in stmts.iter_of_type(Call):
            if call.target in out or not any(call.target is target for target in targets):
                continue
            depth = {axis.name: at for at, axis in enumerate((*bound, *scopes[call.name].enclosing))}
            named = [arg.name if isinstance(arg, Var) else None for arg in call.args]
            if None in named or len(set(named)) < len(named) or any(name not in depth for name in named):
                out[call.target] = tuple(range(len(named)))
            else:
                out[call.target] = tuple(sorted(range(len(named)), key=lambda position: depth[named[position]]))
    if not units:
        return out
    held = _held_coordinates(body)
    for target, layout in out.items():
        if _sums_products(target) and _indexes_only(target):
            continue
        pending, laid = sorted(units), []
        for position in layout:
            at = held.get(target, {}).get(position)
            while pending and (at is None or at >= pending[0]):
                pending.pop(0)
                laid.append(None)
            laid.append(position)
        out[target] = (*laid, *(None for _ in pending))
    return out


def _indexes_only(target: Subroutine) -> bool:
    """Whether ``target``'s parameters, its calls expanded, are read only by load indices, each index reading them
    alone: the free operand indices of a contraction, which its own coordinates are."""
    names = {axis.name for axis in target.axes}
    for stmt in expand_calls(target.body).iter():
        load = isinstance(stmt, Load)
        if any(expression.free_vars() & names and not (load and expression.free_vars() <= names) for expression in stmt.expressions()):
            return False
    return True


def _held_coordinates(body: Body) -> dict[Subroutine, dict[int, int]]:
    """Per subroutine, the parameters its first call binds to one of the loops around every store of ``body``, and
    that loop's place among them, outermost first: through the calls of the subroutines that pass one on."""
    loops: list[str] = []
    stmts = body
    while len(holders := [stmt for stmt in stmts if any(isinstance(inner, Write) for inner in Body((stmt,)).iter())]) == 1:
        if not isinstance(holders[0], Loop) or holders[0].is_reduce:
            break
        loops.append(holders[0].axis.name)
        stmts = holders[0].body
    out: dict[Subroutine, dict[int, int]] = {}
    for stmts, bound in ((body, None), *((target, target.axes) for target in reversed(definitions(body)))):
        if bound is None:
            names = {name: at for at, name in enumerate(loops)}
        else:
            names = {bound[position].name: at for position, at in out.get(stmts, {}).items()}
            stmts = stmts.body
        for call in stmts.iter_of_type(Call):
            if call.target not in out:
                out[call.target] = {
                    position: names[arg.name] for position, arg in enumerate(call.args) if isinstance(arg, Var) and arg.name in names
                }
    return out


def seam_token(parent: TileOp, spelling: str) -> str:
    """The token the workspace a cut of ``parent`` at the seam ``spelling`` writes carries,
    ``<root>__place_<token>``: the parent's structural identity and the seam's ``PLACE`` key, digested, so the
    workspaces of two cuts in one graph never share a buffer name."""
    return digest(parent.identity_key(structural=False) or "", spelling)[:10]


def _only(body: Body, outputs: tuple[str, ...]) -> Body:
    """``body`` storing ``outputs`` alone, with what only its other stores read gone."""
    return body.map(lambda stmt: () if isinstance(stmt, Write) and stmt.output not in outputs else stmt).pruned(())


def _regions(body: Body) -> tuple[tuple[str, ...], ...]:
    """The kernel's outputs, grouped by what their stores compute in common past the reductions, in store order: a
    statement both read, or a pointwise value both call. Two outputs of one group cannot be stored by two kernels
    without computing that twice. A reduction two stores call does not join them: each piece is a kernel around its
    own reductions, and a cut of that one is a seam of its own."""
    groups: list[tuple[list[str], set]] = []
    for output in dict.fromkeys(write.output for write in body.iter_of_type(Write)):
        only = _only(body, (output,))
        computed: set = {name for stmt in only.iter() if isinstance(stmt, (Assign, Accum, Select)) for name in stmt.defines()}
        frontier = [only]
        while frontier:  # the pointwise values the store calls, through one another; a reduction or a scalar ends the walk
            found = {
                call.target
                for stmts in frontier
                for call in stmts.iter_of_type(Call)
                if call.target not in computed
                and call.target.axes
                and not isinstance(call.target.body.definitions[call.target.result], Accum)
            }
            computed.update(found)
            frontier = [target.body for target in found]
        shared = [group for group in groups if group[1] & computed]
        merged = ([name for group in shared for name in group[0]] + [output], computed.union(*(group[1] for group in shared)))
        groups = [group for group in groups if not any(group is other for other in shared)] + [merged]
    return tuple(tuple(names) for names, _ in groups)


def outlined(tile: TileOp) -> Body:
    """The body of ``tile``'s kernel a cut rewrites: every seam a call of its subroutine. It is computed from the
    kernel the lift took, which holds every operation, so one kernel offers the same seams however fusion built it."""
    body = tile.loop.body
    return _outlined(body.exact_hash, body)


@lru_cache(maxsize=256)
def _outlined(exact: int, body: Body) -> Body:
    # ``exact`` keys the memo beside the body: two bodies that differ in a size hint alone are equal, and each
    # keeps its own hint in the body outlined from it.
    analysis = BodyAnalysis.from_body(body)
    states = {("kernel", carry.name): carry.name for carry, _ in analysis.carries}
    roots = tuple(("kernel", write.output) for write, _ in analysis.writes)
    try:
        compact = Splicer(Program({"kernel": analysis}, {}, states, values=True), roots=roots).compact()
    except UnfusableStmt:
        return body  # an ordered loop is stored as it runs: no value of it is a subroutine
    return _stored_as_codes(_one_per_value(normalize_body(compact)))


def _stores(target: Subroutine, axes: tuple, args: tuple) -> Body:
    """The kernel that stores ``target`` at ``args`` over ``axes``: its body, every call expanded."""
    stmts: tuple[Statement, ...] = (Call(target.result, target, args), Write("_", tuple(Var(axis.name) for axis in axes), (target.result,)))
    for axis in reversed(axes):
        stmts = (Loop(axis, stmts),)
    return LoopOp(body=Body(stmts)).body


def _at_other_coordinates(wide: Subroutine, other: Subroutine) -> tuple[Subroutine, tuple] | None:
    """``wide`` and the arguments it gives ``other``'s value at, over ``other``'s parameters, or ``None`` where
    ``other`` is not ``wide`` read at other coordinates: a view of the value at every second column, at a row of a
    reshaped buffer, at a transposed pair. The arguments are read off the loads the two bodies hold in the same places
    with every call put back in, so a reader that calls a value and one that computes it in place compare as one; they
    hold only where the two kernels they describe are one.

    Where ``other`` reads one coordinate right past ``wide``'s extent (the second half of a row whose first half is
    ``wide``), the subroutine returned is ``wide`` over both: one value, stored once over the whole row."""
    if wide.name == other.name or set(wide.buffers) != set(other.buffers):
        return None

    # The reads of one buffer pair in the order each body holds them: the normal form orders the reads of different
    # buffers by their spelling, which differs between the two.
    ours, theirs = _loads(wide), _loads(other)
    if ours.keys() != theirs.keys() or any(len(ours[key]) != len(theirs[key]) for key in ours):
        return None
    bound: dict[str, object] = {}
    for key, mine in ours.items():
        for here_at, there_at in zip(mine, theirs[key], strict=True):
            if len(here_at) != len(there_at):
                return None
            for here, there in zip(here_at, there_at, strict=True):
                if isinstance(here, Var) and here.name in wide.params and bound.setdefault(here.name, there) != there:
                    return None
    # A parameter no read names alone keeps its own coordinate; the two kernels compared below decide.
    args = tuple(bound.get(name, Var(name) if name in other.params else None) for name in wide.params)
    if None in args or any(not arg.free_vars() <= set(other.params) for arg in args):
        return None
    ctx = SimplifyCtx.empty()
    extents = {axis.name: axis.extent.as_static() for axis in other.axes if axis.extent.is_static}
    for name, extent in extents.items():
        ctx = ctx.extend(name, Interval(0, extent - 1), Literal(extent, "int"))
    same = {axis.name: axis.extent for axis in other.axes}
    over: list[Axis] = []
    widened = False
    for axis, arg in zip(wide.axes, args, strict=True):
        if isinstance(arg, Var) and same.get(arg.name) == axis.extent:
            over.append(axis)  # the coordinate itself, whatever its extent: a symbolic row count
            continue
        if not arg.free_vars() <= extents.keys():
            return None
        span = arg.exact_range(ctx, _POINTS)  # a clamped or shifted window stays inside where an interval does not
        if span is None or not axis.extent.is_static or span.lo < 0:
            return None
        extent = axis.extent.as_static()
        if span.hi >= extent:
            names = sorted(arg.free_vars())
            past = len(names) == 1 and np.array_equal(
                np.asarray(arg.eval({names[0]: np.arange(extents[names[0]])})), extent + np.arange(extents[names[0]])
            )
            if not past or widened:
                return None  # only one coordinate, read right past the extent, widens it
            axis, widened = Axis(axis.name, span.hi + 1), True
        over.append(axis)
    if widened:
        wide = Subroutine(wide.name, tuple(over), wide.body, wide.result)
    at = tuple(Var(axis.name) for axis in other.axes)
    return (wide, args) if _stores(wide, other.axes, args) == _stores(other, other.axes, at) else None


@lru_cache(maxsize=1024)
def _loads(target: Subroutine) -> dict[object, list[tuple]]:
    """The indices ``target`` loads each buffer at, every call it makes put back in."""
    found: dict[object, list[tuple]] = {}
    for stmt in expand_calls(target.body).iter():
        if isinstance(stmt, Load):
            found.setdefault(stmt.input, []).append(stmt.index)
    return found


def _swapped(expression: Expression, old: Expression, new: Expression) -> Expression:
    """``expression`` with every ``old`` in it ``new``."""
    return expression.rebuild(lambda term: new if term == old else term)


def _over_what_it_reads(target: Subroutine) -> tuple[Subroutine, tuple] | None:
    """``target`` over the coordinates its body reads, and the arguments that give its value at its own. Parameters
    every read names through one expression become that expression's value: a key head read at half the query head's
    index, a row clamped at an edge, a block and an element in it read as one feature. The value is then stored once
    per coordinate it differs at, over the fewest coordinates that name them."""
    expressions = [expression for stmt in target.body.iter() for expression in stmt.expressions()]
    extents = {axis.name: axis.extent.as_static() for axis in target.axes if axis.extent.is_static}
    found: tuple | None = None
    for term in dict.fromkeys(term for expression in expressions for term in expression.subterms()):
        names = term.free_vars()
        if isinstance(term, Var) or not names or not names <= extents.keys():
            continue
        points = math.prod(extents[name] for name in names)
        if points > _POINTS or any(names & _swapped(expression, term, Var("_")).free_vars() for expression in expressions):
            continue  # too many coordinates to walk, or a read names one of the parameters some other way
        over = [name for name in target.params if name in names]
        grids = np.meshgrid(*(np.arange(extents[name]) for name in over), indexing="ij")
        values = np.unique(np.asarray(term.eval(dict(zip(over, grids, strict=True)))))
        if values.dtype.kind not in "iu" or not (values == np.arange(len(values))).all():
            continue
        if len(values) < points or len(names) > 1:
            rank = (len(values) / points, -len(names))
            if found is None or rank < found[0]:
                found = (rank, term, over, len(values))
    if found is None:
        return None
    _, read, over, extent = found
    own = Var(over[0])
    axes = tuple(Axis(axis.name, extent) if axis.name == over[0] else axis for axis in target.axes if axis.name not in over[1:])
    stmts = target.body.map(lambda stmt: stmt.map_expressions(lambda expression: _swapped(expression, read, own)))
    return Subroutine(target.name, axes, stmts, target.result), tuple(read if axis.name == over[0] else Var(axis.name) for axis in axes)


def _over_quotients(target: Subroutine) -> tuple[Subroutine, tuple] | None:
    """``target`` over the quotient of a parameter its body reads only inside floor divisions by constants, and the
    arguments that give its value at its own; ``None`` where it reads none that way. The parameter becomes its
    quotient by the greatest common divisor ``d`` of those constants, over ``ceil(extent / d)``, and the body reads it
    divided by what is left of each (``p / 256`` becomes ``p / 2``). That is exact because a coordinate is never
    negative: ``(p / d) / (k / d) == p / k`` for floor division when ``d`` divides ``k``. A value of one head read at
    every column of it is then a value over the head, stored once per head. A call passes the quotient, so a caller
    whose only use of a coordinate is such a call takes the quotient in the next round (:func:`_one_per_value`)."""
    expressions = [expression for stmt in target.body.iter() for expression in stmt.expressions()]

    def divisor(term, name: str) -> int | None:
        if getattr(term, "op", None) != "/" or term.left != Var(name) or not isinstance(term.right, Literal):
            return None
        return int(term.right.value) if int(term.right.value) > 0 else None

    def elsewhere(expression: Expression, name: str) -> bool:
        """Whether ``expression`` reads ``name`` other than as the left of a division by a constant."""
        return name in expression.rebuild(lambda term: Var("_") if divisor(term, name) else term).free_vars()

    for axis in target.axes:
        name = axis.name
        found = {d for expression in expressions for term in expression.subterms() if (d := divisor(term, name)) is not None}
        if not found or any(elsewhere(expression, name) for expression in expressions):
            continue
        common = math.gcd(*found)
        if common == 1 or not axis.extent.is_static:
            continue

        def coarse(term, name=name, common=common):
            if (d := divisor(term, name)) is None:
                return term
            return Var(name) if d == common else Var(name) / Literal(d // common, "int")

        stmts = target.body.map(lambda stmt, coarse=coarse: stmt.map_expressions(lambda read: read.rebuild(coarse)))
        axes = tuple(Axis(name, -(-axis.extent.as_static() // common)) if other is axis else other for other in target.axes)
        args = tuple(Var(name) / Literal(common, "int") if other is axis else Var(other.name) for other in target.axes)
        return Subroutine(target.name, axes, stmts, target.result), args
    return None


def _one_per_value(body: Body) -> Body:
    """``body`` with a value read at several coordinates one subroutine, over the coordinates it differs at: each
    subroutine that is another read at other coordinates becomes a call of that one at them, so a cut stores the value
    once for all its readers. To fixpoint: two readers of one value are one subroutine only once the value they call
    is."""
    while (merged := _merged_once(body)) is not body:
        body = merged
    return body


def _merged_once(body: Body) -> Body:
    # The value is kept over the fewest coordinates that give it: a read clamped at an edge or repeated along a
    # loop is a call of the smaller one.
    targets = sorted(
        definitions(body),
        key=lambda target: (math.prod(axis.extent.as_static() if axis.extent.is_static else 1 for axis in target.axes), target.name),
    )
    into: dict[Subroutine, tuple[Subroutine, tuple]] = {}
    for other in reversed(targets):
        if (narrowed := _over_what_it_reads(other) or _over_quotients(other)) is not None:
            into[other] = narrowed
            continue
        for wide in targets:
            if wide is not other and wide not in into and (found := _at_other_coordinates(wide, other)) is not None:
                into[other] = found
                if found[0] is not wide:  # the value over both: its first readers call that one too
                    into[wide] = (found[0], tuple(Var(axis.name) for axis in wide.axes))
                break
    if not into:
        return body
    rewritten: dict[Subroutine, Subroutine] = {}

    def over(target: Subroutine) -> Subroutine:
        found = rewritten.get(target)
        if found is None:
            found = rewritten[target] = Subroutine(target.name, target.axes, target.body.map(call), target.result)
        return found

    def call(stmt: Statement):
        if not isinstance(stmt, Call):
            return stmt
        if stmt.target not in into:
            return (stmt.replace(target=over(stmt.target)),)
        wide, args = into[stmt.target]
        given = dict(zip(stmt.target.params, stmt.args, strict=True))
        return (Call(stmt.name, over(wide), tuple(arg.substitute(given) for arg in args)),)

    return normalize_body(body.map(call))


def _codes(target: Subroutine) -> Subroutine | None:
    """``target`` as the value its readers decode: a subroutine that computes codes and decodes them itself (an
    activation quantized inside the kernel) calls the subroutine of the codes and decodes that. ``None`` where the
    body holds no single decode of a value it computes, or the codes do not move with every parameter."""
    body = target.body
    if any(not isinstance(stmt, (Load, Assign, Let, Call)) for stmt in body):
        return None
    computed = {name for stmt in body if isinstance(stmt, Assign) for name in stmt.defines()}
    decoded = [
        term.operands[0].name
        for stmt in body
        if isinstance(stmt, Assign)
        for term in stmt.value.subterms()
        if term.operation is not None and term.operation.decodes is not None and len(term.operands) == 1
        if isinstance(term.operands[0], Var) and term.operands[0].name in computed
    ]
    if len(decoded) != 1 or decoded[0] == target.result:
        return None
    (codes,) = decoded
    prefix = Body(body.backward_cone((codes,)).members)
    named = {name for stmt in prefix.iter() for expression in stmt.expressions() for name in expression.free_vars()}
    if not set(target.params) <= named:
        return None
    rest = Body(stmt for stmt in body if codes not in stmt.defines()).backward_cone((target.result,)).members
    stored = Subroutine(f"{target.name}_codes", target.axes, prefix, codes)  # named by its content at normalization
    read = Call(codes, stored, tuple(Var(axis.name) for axis in target.axes))
    return Subroutine(target.name, target.axes, Body((read, *rest)), target.result)


def _stored_as_codes(body: Body) -> Body:
    """``body`` with every value decoded from codes the kernel computes read through the subroutine of the codes: a
    cut stores the codes, the exact element the kernel's own quantize produced at its storage width, and each reader
    decodes them, so a contraction reads its operand as a stored tensor of that dtype."""
    decoding = {target: found for target in definitions(body) if (found := _codes(target)) is not None}
    if not decoding:
        return body
    rewritten: dict[Subroutine, Subroutine] = {}

    def over(target: Subroutine) -> Subroutine:
        found = rewritten.get(target)
        if found is None:
            found = rewritten[target] = Subroutine(target.name, target.axes, target.body.map(call), target.result)
        return found

    def call(stmt: Statement):
        if not isinstance(stmt, Call):
            return stmt
        read = decoding.get(stmt.target)
        if read is None:
            return (stmt.replace(target=over(stmt.target)),)
        # The decode is computed where its value is read, from a call of the codes.
        rename = {name: f"{stmt.name}_{name}" for name in read.body.definitions}
        given = Sigma(dict(zip(read.params, stmt.args, strict=True)))
        return (*(inner.rename(rename).substitute(given) for inner in read.body.map(call)), Assign(stmt.name, Var(rename[read.result])))

    return normalize_body(body.map(call))


def _stored_whole(body: Body) -> set[Subroutine]:
    """The subroutines of ``body`` whose value is only stored: the value of an output, which a cut would store and
    copy."""
    read: set[Subroutine] = set()
    written: set[Subroutine] = set()
    for stmts, result in ((body, None), *((target.body, target.result) for target in definitions(body))):
        called = {call.name: call.target for call in stmts.iter_of_type(Call)}
        for stmt in (stmt for stmt in stmts.iter() if not stmt.nested()):
            used = {called[name] for name in Body((stmt,)).ssa_uses if name in called}
            (written if isinstance(stmt, Write) else read).update(used)
        if result in called:
            read.add(called[result])
    return {target for target in written - read if not isinstance(target.body.definitions[target.result], Accum)}


def _only_copied(body: Body, target: Subroutine, narrow) -> bool:
    """Whether cutting ``target`` alone leaves a kernel that only copies its workspace out: ``target`` is every value
    ``body`` stores, each store at the coordinates it is computed at, converted at most to the dtype the workspace
    already holds (``narrow``) or by the store itself. The piece is then the kernel itself, so the cut is no decision:
    its price is the kernel's own plus a copy, and a stored decision whose piece is its parent prices itself without
    end."""
    _, rest = cut_subroutines(body, {target: "_"})
    read: tuple | None = None
    for stmt in rest.iter():
        if isinstance(stmt, Load) and stmt.input == "_" and read in (None, stmt.index if target.axes else ()):
            read = stmt.index if target.axes else ()
        elif isinstance(stmt, Write):
            if tuple(at for at in stmt.index if not isinstance(at, Literal)) != read:
                return False
        elif not (isinstance(stmt, Loop) or (isinstance(stmt, Assign) and isinstance(stmt.value, Var) and stmt.dtype == narrow)):
            return False
    return read is not None


def cuttable_seams(tile: TileOp) -> tuple[Seam, ...]:
    """Every seam of ``tile``'s kernel: the reductions of its body and the values it reads again, at any depth, and
    its output regions where it has several. A subroutine with no parameter that folds nothing is a scalar the kernel
    computes in passing, and one that only loads copies global memory: storing either removes no work. One that reads
    a carried state runs inside the step, after the step before it, so its own kernel would run every step ahead of
    the first. One the kernel only copies to its outputs is the kernel itself (:func:`_only_copied`)."""
    if tile.loop is None:
        return ()
    body = outlined(tile)
    states = {carry.name for carry in body.iter_of_type(Carry)}
    stored = _stored_whole(body)
    narrowed = _narrowed(body)
    kept = kept_targets(tile)  # the parent decided this value: kept, not cut
    offered = [
        target
        for target in definitions(body)
        if target not in stored
        and target.name not in kept
        and (target.axes or _folds(target))
        and not states & set(target.buffers)
        and not all(isinstance(stmt, Load) for stmt in target.body.iter())
        and not _only_copied(body, target, narrowed.get(target))
    ]
    listed = _listed(tile)
    alike: dict[str, list[Subroutine]] = {}
    for target in offered:
        alike.setdefault(target.name, []).append(target)
    for targets in alike.values():
        targets.sort(key=lambda target: tuple(listed.get(name, len(listed)) for name in target.buffers))
    found = [
        Seam(f"PLACE@{target.name}" + (f".{alike[target.name].index(target) + 1}" if len(alike[target.name]) > 1 else ""), target)
        for target in offered
    ]
    return (*found, *region_seams(tile))


def _folds(target: Subroutine) -> bool:
    """Whether ``target`` is a reduction or calls one, at any depth: a one-row kernel's statistic has no parameter."""
    bodies = (target.body, *(called.body for called in definitions(target.body)))
    return any(isinstance(stmt, Accum) for stmts in bodies for stmt in stmts.iter())


def _listed(tile: TileOp) -> dict[str, int]:
    """Where the body the kernel's identity is computed from first names each buffer. Two subroutines of one content
    differ by the buffers they read, and two output regions by the buffers they store: each is numbered by this, which
    neither a buffer's name nor the graph around the kernel moves."""
    listed: dict[str, int] = {}
    for stmt in tile.loop_body.iter():
        if isinstance(stmt, (Load, Write)):
            listed.setdefault(stmt.input if isinstance(stmt, Load) else stmt.output, len(listed))
    return listed


def region_seams(tile: TileOp, cut: tuple = ()) -> tuple[Seam, ...]:
    """The output regions of ``tile``'s kernel once the subroutines ``cut`` are stored, or none where it has one: the
    outputs whose stores compute nothing in common with the other stores, each group a seam. ``store.<n>`` is the
    region of the kernel's ``n``-th output. A value two stores call keeps them in one region until a cut of the same
    decision stores it; then each reads the workspace and they part. A kernel that carries a state has no region."""
    body = outlined(tile)
    if any(True for _ in body.iter_of_type(Carry)):
        return ()
    if cut:
        _, body = cut_subroutines(body, {target: f"_{at}" for at, target in enumerate(cut)})
    regions = _regions(body)
    if len(regions) < 2:
        return ()
    listed = _listed(tile)
    order = sorted({write.output for write in body.iter_of_type(Write)}, key=lambda name: listed.get(name, len(listed)))
    return tuple(
        Seam(f"PLACE@store.{at + 1}", outputs=region)
        for at, region in sorted((min(map(order.index, region)), region) for region in regions)
    )


def rootmost(tile: TileOp, seams) -> Seam | None:
    """The subroutine among ``seams`` the fewest calls away from the kernel's stores, the first of them in
    dependency order: the seam a bare ``PLACE=cut`` names."""
    depth: dict[Subroutine, int] = {}
    frontier, level = [outlined(tile)], 1
    while frontier:
        found = [call.target for stmts in frontier for call in stmts.iter_of_type(Call) if call.target not in depth]
        depth.update((target, level) for target in found)
        frontier, level = [target.body for target in dict.fromkeys(found)], level + 1
    stored = [seam for seam in seams if seam.target is not None]
    return min(stored, key=lambda seam: depth[seam.target], default=None)


def _quotients(body: Body, target: Subroutine) -> dict[str, set[int]]:
    """The divisors each loop of ``body``'s root is read at by ``target``'s value: ``i / d`` in an argument some call
    evaluates it at, through the calls of the subroutines that call it. A root coordinate is told from a loop of a
    subroutine's own by a mark the root's names take here."""
    marked = {loop.axis.name: Var(f"^{loop.axis.name}") for loop in body.iter_of_type(Loop)}
    found: dict[str, set[int]] = {}
    seen: set = set()

    def walk(stmts: Body, given: dict) -> None:
        for call in stmts.iter_of_type(Call):
            args = tuple(arg.substitute(given) for arg in call.args)
            if call.target is target:
                for term in (term for arg in args for term in arg.subterms()):
                    if getattr(term, "op", None) == "/" and isinstance(term.left, Var) and isinstance(term.right, Literal):
                        if term.left.name.startswith("^"):
                            found.setdefault(term.left.name[1:], set()).add(int(term.right.value))
            elif (call.target, args) not in seen:
                seen.add((call.target, args))
                walk(call.target.body, dict(zip(call.target.params, args, strict=True)))

    walk(body, marked)
    return found


def kept_splits(body: Body, target: Subroutine) -> dict[str, int]:
    """The loops of ``body``'s root a keep of ``target`` splits, each with the divisor it splits at: a loop whose
    coordinate the value is read at as ``i / d``, one ``d`` for the loop, which divides its extent. Split there, the
    value's coordinate is a loop of its own, and the normal form computes the value once per trip of that loop, ahead
    of the loop over the rest. Empty where a keep changes nothing: a kernel that carries a state, or a value read at
    its loops' own coordinates, which the normal form already computes once ahead of what it does not read."""
    if any(True for _ in body.iter_of_type(Carry)):
        return {}
    extents = {
        loop.axis.name: loop.axis.extent.as_static()
        for loop in body.iter_of_type(Loop)
        if loop.axis.extent.is_static and loop.range is None and loop.step is None
    }
    return {
        name: divisor
        for name, (divisor, *others) in ((name, sorted(found)) for name, found in _quotients(body, target).items())
        if not others and name in extents and 1 < divisor < extents[name] and extents[name] % divisor == 0
    }


def split_loops(body: Body, splits: dict[str, int]) -> Body:
    """``body`` with each loop of ``splits`` split at its divisor: ``i`` becomes ``d * i_q + i_r``, the quotient's loop
    outside the remainder's."""

    def split(stmt: Statement):
        if not isinstance(stmt, Loop) or stmt.axis.name not in splits:
            return stmt
        divisor, name = splits[stmt.axis.name], stmt.axis.name
        quotient, remainder = Axis(f"{name}_q", stmt.axis.extent.as_static() // divisor), Axis(f"{name}_r", divisor)
        at = {name: Literal(divisor, "int") * Var(quotient.name) + Var(remainder.name)}
        return (Loop(quotient, (Loop(remainder, tuple(inner.substitute(at) for inner in stmt.body)),)),)

    return body.map(split)


def kept_targets(tile: TileOp) -> frozenset[str]:
    """The names of the subroutines ``tile`` keeps: the decision its parent's keep arm took, a knob of this kernel."""
    return frozenset(key.partition("@")[2].partition(".")[0] for key, value in (tile.knobs or {}).items() if value == "keep")


def keepable(tile: TileOp, seams) -> tuple[Seam, ...]:
    """The subroutine seams among ``seams`` a keep can hold in the kernel that reads them: a value the fused kernel
    computes for more than one reader of one coordinate. Its calls are several, or one does not name a loop around a
    loop it does name (:func:`read_again`, the fact that makes it a seam), or it is read at a quotient of a loop
    (:func:`kept_splits`)."""
    body = outlined(tile)
    if any(True for _ in body.iter_of_type(Carry)):
        return ()
    again = read_again(body)
    return tuple(seam for seam in seams if seam.target is not None and (seam.target in again or kept_splits(body, seam.target)))


def _ahead_of_a_sweep(body: Body) -> set[Subroutine]:
    """The subroutines of ``body`` some call reads under more loops than it names coordinates: a value computed once
    ahead of a sweep that does not move it, like a row's statistic."""
    found: set[Subroutine] = set()
    for stmts, bound in ((body, ()), *((target.body, target.axes) for target in definitions(body))):
        scopes = BodyAnalysis.from_body(stmts, bound).scopes
        for call in stmts.iter_of_type(Call):
            named = {name for arg in call.args for name in arg.free_vars()}
            if len({axis.name for axis in (*bound, *scopes[call.name].enclosing)}) > len(named):
                found.add(call.target)
    return found


def _sums_products(target: Subroutine) -> bool:
    """Whether ``target`` is a sum of products: the reduction a kernel of its own runs on tensor cores."""
    folded = target.body.definitions[target.result]
    if not isinstance(folded, Accum) or folded.op.name != "add" or not isinstance(folded.value, Var):
        return False
    product = target.body.definitions.get(folded.value.name)
    return isinstance(product, Assign) and getattr(product.value, "op", None) == "*"


def full_projection_seams(tile: TileOp, seams) -> tuple[Seam, ...]:
    """The seams of the full-projection cut, or ``()`` where the kernel has none to offer: every sum of products,
    every other reduction computed once ahead of a sweep, and every output region those cuts leave.

    Offered on a projection that owns more outputs than it can bind
    (:func:`~emmy.compiler.ir.tile.ops.owns_outputs_it_cannot_bind`). Such a kernel builds around one reduce and
    lowers every other serially inside the projection. Cut whole, each such reduction is the root of its own kernel
    and each output region a kernel over the sweep its stores ride; any other reduction each cell of a sweep folds
    for itself replicates nothing and stays in its region's piece. It is one decision: each seam alone leaves the
    rest of the shape standing."""
    if not owns_outputs_it_cannot_bind(tile.op, tile.output_specs):
        return ()
    ahead = _ahead_of_a_sweep(outlined(tile))
    reductions = tuple(
        seam
        for seam in seams
        if seam.target is not None
        and isinstance(seam.target.body.definitions[seam.target.result], Accum)
        and (seam.target in ahead or _sums_products(seam.target))
    )
    chosen = (*reductions, *region_seams(tile, tuple(seam.target for seam in reductions)))
    return chosen if len(chosen) > 1 else ()


def joined_spelling(producer: Seam, region: Seam) -> str:
    """The one key a join of ``producer`` (a subroutine) and ``region`` (an output region) is spelled by."""
    return f"{producer.spelling}{JOIN}{region.spelling.partition('@')[2]}"


def joined_halves(key: str) -> tuple[str, ...]:
    """The keys of a joined key's seams, in order; ``(key,)`` for any other key."""
    family, at, suffix = key.partition("@")
    return tuple(f"{family}@{part}" for part in suffix.split(JOIN)) if at and JOIN in suffix else (key,)


def join_pairs(tile: TileOp, seams) -> tuple[tuple[Seam, Seam], ...]:
    """The ``(subroutine, output region)`` pairs a joined cut may hand one piece: a region the subroutine's cut
    leaves, which does not read the subroutine and calls a seam the subroutine calls too. Joined, one kernel computes
    that value for both. In the GDN decode recurrence the recurrence output's producer and the new state's region
    share the correction the state update subtracts."""
    body = outlined(tile)
    offered = {seam.target for seam in seams if seam.target is not None}
    pairs = []
    for producer in (seam for seam in seams if seam.target is not None):
        inside = set(definitions(producer.target.body))
        for region in region_seams(tile, (producer.target,)):
            within = set(definitions(_only(body, region.outputs)))
            if producer.target not in within and (within & inside & offered):
                pairs.append((producer, region))
    return tuple(pairs)


def _narrowed(body: Body) -> dict[Subroutine, object]:
    """Each subroutine of ``body`` whose every call is read only through a conversion to one narrower dtype, with
    that dtype. A reduction's result is an f32 accumulator; the rounding its source program performed reads it back
    through such a conversion."""
    casts: dict[Subroutine, set] = {}
    for stmts, result in ((body, None), *((target.body, target.result) for target in definitions(body))):
        called = {call.name: call.target for call in stmts.iter_of_type(Call)}
        for stmt in (stmt for stmt in stmts.iter() if not stmt.nested()):
            narrowing = isinstance(stmt, Assign) and isinstance(stmt.value, Var) and stmt.dtype is not None and stmt.dtype.nbytes < 4
            for name in Body((stmt,)).ssa_uses:
                if name in called:
                    casts.setdefault(called[name], set()).add(stmt.dtype if narrowing else None)
        if result in called:
            casts.setdefault(called[result], set()).add(None)
    return {target: dtype for target, found in casts.items() if len(found) == 1 and (dtype := next(iter(found))) is not None}


def value_dtype(target: Subroutine, inputs, known: dict[Subroutine, object]):
    """The dtype of the value ``target`` returns: a load at its buffer's element type, an operation at the promotion
    of its operands (:func:`~emmy.compiler.ir.tile.ops.assign_dtype`, as the lift types a term's results), a
    reduction at the type of what it folds, and a select at the promotion of its branches, as an addition's operands
    (:func:`~emmy.compiler.ir.expression.promoted_dtype`), where the lift requires them to agree: a zero-padded read
    selects between a 16-bit load and an f32 zero. ``None`` where a value it reads is untyped."""
    if target in known:
        return known[target]
    env: dict[str, object] = {}

    def walk(stmts) -> None:
        for stmt in stmts:
            if isinstance(stmt, Load):
                tensor = inputs.get(stmt.input)
                env.update((name, stmt.dtype or (tensor.dtype if tensor is not None else None)) for name in stmt.names)
            elif isinstance(stmt, Call):
                env[stmt.name] = value_dtype(stmt.target, inputs, known)
            elif isinstance(stmt, Assign):
                env[stmt.name] = assign_dtype(stmt, env)
            elif isinstance(stmt, Accum):
                folded = [env.get(name) for name in stmt.deps() if name != stmt.name]
                env[stmt.name] = stmt.dtype or (None if None in folded else max(folded, key=lambda dtype: dtype.nbytes, default=F32))
            elif isinstance(stmt, (Init, Let)):
                env[stmt.name] = stmt.dtype
            elif isinstance(stmt, Select):
                found = [env.get(branch.value) for branch in stmt.branches]
                env[stmt.name] = get_dtype(dtype_promote("add", [dtype.name for dtype in found])) if found and None not in found else None
            for nested in stmt.nested():
                walk(nested)

    walk(target.body)
    known[target] = env.get(target.result)
    return known[target]


def workspace_dtype(target: Subroutine, inputs, narrowed: dict[Subroutine, object], known: dict[Subroutine, object]):
    """The dtype a workspace holds ``target``'s value at. A reduction's carrier is f32 until lowering decides it,
    whatever it folds; one every reader only converts to one narrower dtype (``narrowed``) is stored at that dtype:
    the conversion happens once in the piece, the value is the same, and a 16-bit workspace is one a warp atom's copy
    transports can stage. Any other value is stored at the type it is computed at (:func:`value_dtype`)."""
    if isinstance(target.body.definitions[target.result], Accum):
        return narrowed.get(target, F32)
    return value_dtype(target, inputs, known)


def stored_as(tile: TileOp, seams) -> dict[Seam, tuple[str, tuple]]:
    """What the workspace of each subroutine among ``seams`` holds: its dtype, and the extents it is stored over."""
    narrowed = _narrowed(outlined(tile))
    known: dict[Subroutine, object] = {}
    return {
        seam: (str(workspace_dtype(seam.target, tile.inputs, narrowed, known)), tuple(axis.extent for axis in seam.target.axes))
        for seam in seams
        if seam.target is not None
    }


def output_map(root: Node) -> dict[str, str]:
    """Stable temporary output names used by every cut sibling of ``root``."""
    return {name: f"{name}{_PLACED}" for name in root.buffer_names()}


def _reads(body: Body, buffers) -> list[str]:
    """The names of ``buffers`` that ``body`` reads, in their order."""
    read = set(LoopOp(body=body).inputs)
    return [name for name in buffers if name in read]


def _divided(expression: Expression, name: str) -> int | None:
    """What ``expression`` divides the bare coordinate ``name`` by through positive integer divisions, or ``None``."""
    if expression == Var(name):
        return 1
    if not (isinstance(expression, BinaryExpression) and expression.op in ("/", "//") and isinstance(expression.right, Literal)):
        return None
    if expression.right.dtype != "int" or expression.right.value <= 0 or (inner := _divided(expression.left, name)) is None:
        return None
    return inner * int(expression.right.value)


def _divmod_reads(expression: Expression, name: str) -> list[tuple[str, int]]:
    """How ``expression`` reads the coordinate ``name``: ``("/", d)`` per outermost chain of integer divisions
    (``(i / a) / b`` reads ``i / (a * b)``), ``("%", m)`` per remainder, ``("", 1)`` per bare use."""
    parts = tuple(expression.subterms())
    chains = {
        id(part): divisor
        for part in parts
        if isinstance(part, BinaryExpression) and (divisor := _divided(part, name)) is not None and divisor > 1
    }
    inner = {id(part.left) for part in parts if id(part) in chains}
    reads = [("/", divisor) for key, divisor in chains.items() if key not in inner]
    reads += [
        ("%", int(part.right.value))
        for part in parts
        if isinstance(part, BinaryExpression)
        and part.op == "%"
        and part.left == Var(name)
        and isinstance(part.right, Literal)
        and part.right.dtype == "int"
        and isinstance(part.right.value, int)
        and part.right.value > 1
    ]
    uses = sum(isinstance(part, Var) and part.name == name for part in parts)
    return reads + [("", 1)] * (uses - len(reads))


def _loops(body: Body, enclosing: tuple[Loop, ...] = ()):
    """Every loop of ``body`` with the loops around it, outermost first."""
    for stmt in body:
        if isinstance(stmt, Loop):
            yield stmt, enclosing
            yield from _loops(stmt.body, (*enclosing, stmt))


def _cone(children: tuple[Statement, ...], value: str) -> list[Statement]:
    """The statements of ``children`` that ``value`` is computed through, the one that defines it first."""
    found: list[Statement] = []
    pending = [value]
    while pending:
        wanted = pending.pop()
        for child in children:
            if not any(child is seen for seen in found) and any(wanted in stmt.defines() for stmt in Body((child,)).iter()):
                found.append(child)
                pending.extend(var for stmt in Body((child,)).iter() for var in stmt.deps())
    return found


def _straddles_a_contraction(body: Body, name: str, factor: int) -> bool:
    """Whether one contraction of ``body`` reads ``name / factor`` on one operand and ``name``'s low part (``name %
    factor``, or ``name`` itself, which depends on both halves) on another. The operand read at the quotient then
    depends on the coordinate the other contracts into, so the contraction is not a matmul the warp tier can tile.
    The operands are the values the accumulated value is computed from, each with the statements of the reduction it
    is computed through: a weight and its block scale read for one operand straddle nothing. A division by a multiple
    of ``factor`` reads the quotient again (GQA's k at the head's group)."""
    for loop, enclosing in _loops(body):
        if not loop.is_reduce or len(enclosing) < 2:
            continue
        children = tuple(loop.body)
        for accum in (child for child in children if isinstance(child, Accum)):
            producer = next(iter(_cone(children, next(iter(accum.deps()), ""))), None)
            if producer is None:
                continue
            divs, mods = set(), set()
            for position, operand in enumerate(sorted(set(producer.deps()))):
                for stmt in (inner for child in _cone(children, operand) for inner in Body((child,)).iter()):
                    for expression in stmt.expressions():
                        for op, value in _divmod_reads(expression, name):
                            (divs if op == "/" and value % factor == 0 else mods).add(position)
            if divs and mods and divs != mods:
                return True
    return False


def _split_fused_pair(body: Body, workspace: str) -> Body:
    """``body``, the piece that stores ``workspace``, with one loop around the store split in two where its coordinate
    ``i`` is two coordinates under one name: read as ``i / c`` beside ``i % c`` or ``i`` itself, every division a
    multiple of ``c``, with one contraction straddling the pair (:func:`_straddles_a_contraction`). The loop becomes
    its quotient over ``extent / c`` around its remainder over ``c``, and the contraction's operands read the bare
    coordinates. Attention's (chunk, position) and (head, head-dim) pairs arrive fused that way: a reshape downstream
    flattened them, and the kernel the cut reads keeps that spelling.

    Only the first such loop around the store, outermost first, is split. The store keeps the fused index, so the
    workspace and the piece that reads it are unchanged. A contraction with fewer than two loops around it does not
    count: there the split invents its second free axis, and the DeepSeek V4 post block measured what that costs, a
    piece that did not complete one iteration in 90 s."""
    around = next(
        ((*enclosing, loop) for loop, enclosing in _loops(body) if any(isinstance(s, Write) and s.output == workspace for s in loop.body)),
        (),
    )
    for loop in around:
        axis, name = loop.axis, loop.axis.name
        if loop.is_reduce or axis.window is not None or not axis.extent.is_static:
            continue
        extent = axis.extent.as_static()
        reads = {read for stmt in loop.body.iter() for expression in stmt.expressions() for read in _divmod_reads(expression, name)}
        divisors = {value for op, value in reads if op == "/"}
        remainders = {value for op, value in reads if op == "%"}
        factor = min(divisors, default=0)
        if not divisors or any(value % factor for value in divisors) or not remainders <= {factor}:
            continue
        if not (remainders or ("", 1) in reads) or not (1 < factor < extent and extent % factor == 0):
            continue
        if not _straddles_a_contraction(body, name, factor):
            continue
        quotient = name + "_quotient"
        while quotient in body.axis_names:
            quotient += "_"
        sigma = Sigma({name: Var(quotient) * Literal(factor, "int") + Var(name)})
        inner = loop.replace(axis=Axis(name, factor), body=Body(stmt.substitute(sigma) for stmt in loop.body))
        (split,) = simplify_body((Loop(Axis(quotient, extent // factor), Body((inner,)), unroll=loop.unroll, seed=loop.seed),))

        def placed(stmts: Body, loop=loop, split=split) -> Body:
            return Body(
                split if stmt is loop else stmt.replace(body=placed(stmt.body)) if isinstance(stmt, Loop) else stmt for stmt in stmts
            )

        return placed(body)
    return body


def _splice_pieces(fragment: Graph, members: set[str], workspaces: tuple[str, ...], parent: TileOp) -> None:
    """Replace the piece nodes ``members`` with one piece: their bodies spliced by the fusion splicer."""
    live = live_outputs_of(fragment, members)
    merged = build_merged_region(fragment, members, live)
    if merged is None:
        raise ValueError(f"fusion cannot splice cut pieces: {sorted(members)}")
    # Re-cut pieces retain the parent's input ABI, independent of sibling traversal order.
    inputs = (*workspaces, *parent.inputs)
    merged = replace(merged, inputs={name: merged.inputs[name] for name in inputs if name in merged.inputs})
    replacement, renamed = wrap_multi_output_fragment(fragment, merged, live)
    fragment.splice(replacement, consumed=members, output=renamed)


def _fuse_sibling_producers(fragment: Graph, workspaces: tuple[str, ...], parent: TileOp) -> None:
    """Fuse the workspace producers that read the same workspaces into one kernel, through the fusion splicer: the
    reader is outside each such region, and producers with different workspace dependencies stay apart for the same
    reason. A producer nothing reads is dropped first: a chosen seam goes unread when another chosen seam's piece
    reads none of it, and a buffer no launch reads is dead scratch the backend refuses."""
    fragment.remove_orphans()
    by_dependencies: dict[frozenset[str], set[str]] = {}
    for buffer in workspaces:
        if (node := fragment.producer(buffer)) is None:
            continue  # dropped above
        if any(tensor.dtype.logical_elems > 1 for tensor in node.outputs):
            continue  # the Loop splicer cannot remove a packed tensor's storage relation
        by_dependencies.setdefault(frozenset(set(node.inputs) & set(workspaces)), set()).add(node.id)
    for members in by_dependencies.values():
        if len(members) > 1:
            _splice_pieces(fragment, members, workspaces, parent)


def realize(root: Node, seams, *, joins: tuple = (), kept_seams: tuple = ()) -> Graph:
    """The fragment that replaces ``root``'s kernel cut at ``seams``: one piece per subroutine, storing its
    workspace, one per output region, storing the kernel's own outputs, and the piece that keeps the rest. Several
    seams are one composed decision. ``joins`` pairs a subroutine with an output region, both among ``seams``: their
    two pieces are spliced into one. The piece that keeps the rest keeps the values of ``kept_seams`` too: its loops
    are split where those values are read (:func:`kept_splits`), so it computes each once per coordinate it is read at.

    Every piece leaves its placement open, so it can decide the seams it still holds. A cut never erases an earlier
    cross-CTA decision: every piece inherits the parent's split receipt. Every kernel the cut leaves is a new kernel
    and carries the :data:`PIECE` hint."""
    tile: TileOp = root.op
    body = outlined(tile)
    stored = [seam for seam in seams if seam.target is not None]
    owning = [seam for seam in seams if seam.outputs]
    workspaces = {seam.target: f"{root.id}__place_{seam_token(tile, seam.spelling)}_0" for seam in stored}
    held = (*tile.place.serial, *tile.place.free)
    units = tuple(sum(other.extent != 1 for other in held[:at]) for at, axis in enumerate(held) if axis.extent == 1)
    orders = workspace_orders(body, tuple(workspaces), units)
    pieces, rest = cut_subroutines(body, workspaces, orders)
    rest = split_loops(rest, {name: divisor for seam in kept_seams for name, divisor in kept_splits(body, seam.target).items()})
    known: dict[Subroutine, object] = {}
    narrowed = _narrowed(body)
    tensors = {
        workspace: Tensor(
            name=workspace,
            shape=tuple(Dim(1) if position is None else target.axes[position].extent for position in orders[target]) or (Dim(1),),
            dtype=workspace_dtype(target, tile.inputs, narrowed, known),
        )
        for target, workspace in workspaces.items()
    }

    fragment = input_fragment(root, tile.inputs.__getitem__)
    pending = dict(pieces)
    while pending:  # a piece that reads another's workspace follows the node that writes it
        ready = {workspace: piece for workspace, piece in pending.items() if not set(_reads(piece, pending)) - {workspace}}
        assert ready, "cut pieces read each other's workspaces in a cycle"
        for workspace, piece in ready.items():
            inputs = [*_reads(piece, tensors), *_reads(piece, root.inputs)]
            op = LoopOp(body=_split_fused_pair(LoopOp(body=piece).body, workspace))
            fragment.add_node(op=op, inputs=inputs, outputs=(tensors[workspace],), node_id=workspace)
            del pending[workspace]

    renamed = output_map(root)
    by_name = dict(zip(root.buffer_names(), root.outputs, strict=True))
    taken = [name for seam in owning for name in seam.outputs]
    kept = tuple(name for name in root.buffer_names() if name not in taken)
    for outputs in (*(seam.outputs for seam in owning), kept):
        if not outputs:
            continue  # a composed decision may hand every output away: no piece keeps the rest
        piece = _only(rest, outputs) if owning else rest
        ordered = tuple(name for name in root.buffer_names() if name in outputs)
        inputs = [*_reads(piece, tensors), *_reads(piece, root.inputs)]
        ports = tuple(replace(by_name[name], name=name if index == 0 else renamed[name]) for index, name in enumerate(ordered))
        op = LoopOp(body=piece).rename_buffers({name: renamed[name] for name in ordered})
        fragment.add_node(op=op, inputs=inputs, outputs=ports, node_id=renamed[ordered[0]])
        fragment.outputs.extend(renamed[name] for name in ordered)

    _fuse_sibling_producers(fragment, tuple(tensors), tile)
    for producer, region in joins:
        if (node := fragment.producer(workspaces[producer.target])) is None:
            continue  # nothing read the workspace and its piece was dropped: the region's piece stands alone
        _splice_pieces(fragment, {node.id, fragment.producer(renamed[region.outputs[0]]).id}, tuple(tensors), tile)

    keeps = {key.partition("@")[2].partition(".")[0]: key for key, value in (tile.knobs or {}).items() if value == "keep"}
    keeps.update((seam.target.name, seam.spelling) for seam in kept_seams)
    for node in fragment.nodes.values():
        if isinstance(node.op, LoopOp):
            loop = node.op.with_io(fragment, node)
            # The keep is the decision the piece holding the value was minted under, or one its parent was: a knob of
            # the piece, which holds the value whatever later cut mints it.
            defined = {target.name for target in definitions(_outlined(loop.body.exact_hash, loop.body))} if keeps else set()
            held_here = {key: "keep" for name, key in keeps.items() if name in defined}
            lifted = lift_kernel(loop, kept=frozenset(name for name in keeps if name in defined))
            node.op = replace(
                lifted,
                op=rewrite_twisted(lifted.op, lifted.axes),
                loop=loop,
                split_consumed=tile.split_taken,
                knobs={**consume_kernel_row(lifted.knobs), **held_here},
            )
            node.hints.set(PIECE, True)
    return fragment
