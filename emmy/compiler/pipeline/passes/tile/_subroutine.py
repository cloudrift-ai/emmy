"""The cut as a rewrite of a kernel's body.

A Loop kernel keeps a subroutine where it names repeated work, and each is a seam. A reduction the kernel reads once
is a seam too, the boundary between two kernels: the cut makes it a subroutine where it reads the kernel
(:func:`outlined`). Cutting a subroutine leaves a piece that stores the subroutine's value over its parameters into
a workspace, and turns every call of it into a load of that workspace at the call's arguments: in the root, in the
other subroutines, and in the other pieces. A kernel that stores outputs with nothing computed in common has a
second kind of seam: the outputs one piece takes, with what only they read. No buffer is added for that one.

Each body that comes back forms a kernel like any other, which keeps the subroutines the rule names: it is lifted
once, from its own body, and a further cut of it is the same rewrite of that body. A cut is evidence's choice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F32
from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import Expression, Interval, Literal, SimplifyCtx, Var, promoted_dtype
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import (
    clamped,
    cut_subroutines,
    definitions,
    own_steps,
    recurrences,
    stepped_at,
    storing,
    storing_value,
    typed,
    walk_orders,
    workspace_cell,
)
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Init,
    Let,
    Load,
    Loop,
    Recur,
    Select,
    Statement,
    Subroutine,
    Write,
    canonical_subroutine,
    dtype_promote,
    expand_calls,
    loops_in_their_digits,
    parts_of,
    reductions_outlined,
    steps_written_out,
    written_out,
)
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ops import assign_dtype, owns_outputs_it_cannot_bind
from emmy.compiler.ir.types import folded_dtype
from emmy.compiler.pipeline.fork import DeferredFork
from emmy.compiler.pipeline.knob import consume_kernel_row
from emmy.compiler.pipeline.passes.tile._cut_name import REGION, Buffers, Named, buffer_labels, value_name
from emmy.compiler.pipeline.passes.tile._fromloop import node_ports, read_whole
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._split import input_fragment, state_ports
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

#: Joins the two seams of a JOINED key, ``PLACE@<subroutine>+<output region>``.
JOIN = "+"


@dataclass(frozen=True)
class Seam:
    """One place a kernel can be cut or can keep a value: a subroutine whose value a piece stores or the kernel keeps
    (``target``), the outputs a piece takes with what only they read (``outputs``), or both, joined in one piece.
    ``spelling`` is its ``PLACE`` key: the name of the value by its key, ``named`` (``v_<12 hex>``,
    :func:`~emmy.compiler.pipeline.passes.tile._cut_name.value_name`), ``store.b<n>`` for a region
    (:func:`region_name`), or the two joined (:func:`joined_spelling`). ``values`` are the values the key takes,
    ``fuse`` first."""

    spelling: str
    target: Subroutine | None = None
    outputs: tuple[str, ...] = ()
    values: tuple[str, ...] = ("fuse", "cut")
    named: Named | None = None


def workspace_orders(body: Body, targets, units: tuple[int, ...] = ()) -> dict[Subroutine, tuple[int | None, ...]]:
    """For each of ``targets``, the order its parameters index its workspace in: as the kernel that reads it walks
    it (:func:`walk_orders`), with the size-one axes the kernel's placement holds.

    ``units`` are those axes, each as the number of the placement's other axes ahead of it: the row the lift binds
    back, a matvec's unit row. A workspace keeps them, as the value has them in the kernel (``None``, a size-one
    dimension), ahead of its first parameter that is not bound by one of the placement's axes ahead of the unit,
    which are the loops around every store of ``body``, outermost first. A piece that computes what a program's
    kernel computes then stores it in the shape that kernel does, and is that kernel. A sum of products whose
    parameters only index its loads keeps none: its workspace is laid out in the contraction's own coordinates."""
    out: dict[Subroutine, tuple[int | None, ...]] = dict(walk_orders(body, targets))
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
    with nothing but its own loops: the free operand indices of a contraction, which its own coordinates are. An
    index may fold the reduction loop in (a flat operand's ``4 * k + n``), so the answer is the same for every
    layout of the operands."""
    body = expand_calls(target.body)
    names = {axis.name for axis in target.axes}
    own = names | {loop.axis.name for loop in body.iter_of_type(Loop)}
    for stmt in body.iter():
        load = isinstance(stmt, Load)
        if any(expression.free_vars() & names and not (load and expression.free_vars() <= own) for expression in stmt.expressions()):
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
    """The token the buffer a decision on ``parent`` at the seam ``spelling`` writes carries: a cut's workspace
    ``<root>__place_<token>_0``, a kept value's ``<root>__kept_<token>``. It is the parent's exact identity and
    the seam's ``PLACE`` key, digested, so the buffers of two decisions in one graph never share a name."""
    return digest(parent.identity_key() or "", spelling)[:10]


def reduction(target: Subroutine) -> Accum | None:
    """The reduction ``target``'s value is, or ``None``: what it folds, or what it folds rounded as its reader takes it
    (``reductions_outlined``)."""
    value = target.body.definitions[target.result]
    if isinstance(value, Assign) and isinstance(value.value, Var):
        value = target.body.definitions.get(value.value.name)
    return value if isinstance(value, Accum) else None


def _regions(body: Body) -> tuple[tuple[str, ...], ...]:
    """The kernel's outputs, grouped by what their stores compute in common past the reductions, in store order: a
    statement both read, a pointwise value both call, or a recurrence both reach. Two outputs of one group cannot be
    stored by two kernels without computing that twice. A reduction two stores call does not join them: each piece is
    a kernel around its own reductions, and a cut of that one is a seam of its own. A recurrence does, through any
    reduction: each piece would run every step of it again, and its cut is a seam of its own too."""
    groups: list[tuple[list[str], set]] = []
    for output in dict.fromkeys(write.output for write in body.iter_of_type(Write)):
        only = storing(body, (output,))
        computed: set = {name for stmt in only.iter() if isinstance(stmt, (Assign, Accum, Select)) for name in stmt.defines()}
        computed.update(recurrences(only))
        frontier = [only]
        while frontier:  # the pointwise values the store calls, through one another; a reduction or a scalar ends the walk
            found = {
                call.target
                for stmts in frontier
                for call in stmts.iter_of_type(Call)
                if call.target not in computed and call.target.axes and reduction(call.target) is None
            }
            computed.update(found)
            frontier = [target.body for target in found]
        shared = [group for group in groups if group[1] & computed]
        merged = ([name for group in shared for name in group[0]] + [output], computed.union(*(group[1] for group in shared)))
        groups = [group for group in groups if not any(group is other for other in shared)] + [merged]
    return tuple(tuple(names) for names, _ in groups)


def _kernel(tile: TileOp) -> Body:
    """``tile``'s kernel in normal form with its loops in their digits (``loops_in_their_digits``). The normal form
    writes a nest as one loop; the lift placed the kernel by the loops of that nest, and a seam, the loop a value of a
    step is stored in and the block that owns a kept cell are read off the same loops."""
    return loops_in_their_digits(tile.loop.body)


def outlined(tile: TileOp) -> Body:
    """The body of ``tile``'s kernel a cut rewrites: every seam a call of its subroutine. The subroutines are the
    kernel's own, and each reduction it reads once, which the kernel keeps written out, is made one here, as its
    reader takes it (``reductions_outlined``)."""
    return _outlined_body(_kernel(tile))


def _outlined_body(body: Body) -> Body:
    """:func:`outlined` of a kernel's Loop ``body``."""
    return _outlined(body.exact_hash, body)


@lru_cache(maxsize=256)
def _outlined(exact: int, body: Body) -> Body:
    # ``exact`` keys the memo beside the body: two bodies that differ in a size hint alone are equal, and each
    # keeps its own hint in the body outlined from it.
    # A value of a step is no seam: the cut reads the kernel with each computed where it is read.
    return _stored_as_codes(reductions_outlined(steps_written_out(body)))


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
    stored = canonical_subroutine(Subroutine(f"{target.name}_codes", target.axes, prefix, codes))
    read = Call(codes, stored, tuple(Var(axis.name) for axis in target.axes))
    return Subroutine(target.name, target.axes, Body((read, *rest)), target.result)


def _stored_as_codes(body: Body) -> Body:
    """``body`` with every value decoded from codes the kernel computes read through the subroutine of the codes: a
    cut stores the codes, the exact element the kernel's own quantize produced at its storage width, and each reader
    decodes them, so a contraction reads its operand as a stored tensor of that dtype."""
    decoding: dict[Subroutine, Subroutine] = {}

    def over(target: Subroutine) -> Subroutine:
        made = canonical_subroutine(target.with_body(target.body.map(call)))
        if (found := _codes(made)) is not None:
            decoding[made] = found
        return made

    def call(stmt: Statement):
        read = decoding.get(stmt.target) if isinstance(stmt, Call) else None
        if read is None:
            return stmt
        # The decode is computed where its value is read, from a call of the codes.
        rename = {name: f"{stmt.name}_{name}" for name in read.body.definitions}
        given = Sigma(dict(zip(read.params, stmt.args, strict=True)))
        return (*(inner.rename(rename).substitute(given) for inner in read.body), Assign(stmt.name, Var(rename[read.result])))

    return body.map_reached(over).map(call)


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
    return {target for target in written - read if reduction(target) is None}


def _only_copied(body: Body, target: Subroutine) -> bool:
    """Whether cutting ``target`` alone leaves a kernel that only copies its workspace out: ``target`` is every value
    ``body`` stores, each store at the coordinates it is computed at, in whatever order the subroutine's parameters
    stand and however many of them are the digits of one coordinate, converted at most by the store itself. The piece
    is then the kernel itself, so the cut is no decision: its price is the kernel's own plus a copy, and a stored
    decision whose piece is its parent prices itself without end."""
    _, rest = cut_subroutines(body, {target: "_"})
    read: tuple | None = None
    for stmt in rest.iter():
        if isinstance(stmt, Load) and stmt.input == "_" and read in (None, stmt.index if target.axes else ()):
            read = stmt.index if target.axes else ()
        elif isinstance(stmt, Write):
            # An entry names one loop, or the loops whose digits spell its coordinate (``128 * a0 + a2``).
            if read is None or sorted(name for at in stmt.index for name in at.free_vars()) != sorted(map(str, read)):
                return False
        elif not isinstance(stmt, Loop):
            return False
    return read is not None


def cuttable_seams(tile: TileOp) -> tuple[Seam, ...]:
    """The seams of ``tile``'s kernel a cut takes (:func:`kernel_seams`): each value a piece can compute ahead of its
    readers, and the kernel's output regions where it has several."""
    if tile.loop is None:
        return ()
    return (*(seam for seam in _value_seams(tile) if "cut" in seam.values), *region_seams(tile))


def _stores_its_own(tile: TileOp) -> bool:
    """Whether ``tile``'s Loop body stores a buffer of the kernel's own, as the body of a kept kernel does and one that
    spells its states as buffers. Such a kernel has no seam, a value or an output region: what it stores for itself
    it loads again, and a piece of it would load a buffer that another piece stores and no other kernel reads."""
    return any(write.output in tile.own_buffers for write in tile.loop.body.iter_of_type(Write))


def _value_seams(tile: TileOp) -> list[Seam]:
    """Each value of ``tile``'s kernel that is a seam, with the values its key takes, by one rule: ``cut`` where a
    piece can compute the value ahead of its readers, ``keep`` where none can and the kernel can store it once for
    them (:func:`_can_keep`).

    A piece computes ahead what the kernel keeps and the reductions it folds, at any depth. A subroutine with no
    parameter that folds nothing is a scalar the kernel computes in passing, and one that only loads copies global
    memory: storing either removes no work. One the kernel only copies to its outputs is the kernel itself
    (:func:`_only_copied`). A recurrence is a seam where the kernel is not the kernel of its steps already
    (``own_steps``). Uncut, its steps are a loop of the kernel's term and its state a buffer of the kernel's own. Cut,
    it is the kernel of its own steps, which stores every one, or the last where nothing reads another, and what read
    it reads that workspace. Its seed is a seam like any subroutine: a seed the kernel computes, cut, is a buffer the
    state starts from.

    A value that calls a recurrence is a seam like any other: its piece is a launch of its own that runs what it
    reads, the recurrence included. No piece computes ahead a value of a step, which reads its recurrence a step back.
    In a kernel that runs its recurrences itself a value of a step, and a value that calls a recurrence, is kept where
    one block owns it: the kernel computes it once into a buffer of its own and every reader loads it
    (:func:`kept_kernel`). A value a piece can compute and the kernel can keep takes both. A kernel that stores its
    own buffers in its body has none (:func:`_stores_its_own`)."""
    if _stores_its_own(tile):
        return []
    body = outlined(tile)
    carried = recurrences(body)
    stored = _stored_whole(body)
    ahead = [
        target
        for target in definitions(body)
        if target not in stored
        and (target.axes or _folds(target))
        and target not in carried
        and not all(isinstance(stmt, Load) for stmt in target.body.iter())
        and not _only_copied(body, target)
    ]
    # A seed the kernel computes is a value ahead of the first step: no call names it, its recurrence starts from it.
    ahead.extend(target.seed for target in carried if not read_whole(target.seed) and target.seed not in ahead)
    # Read as the lift reads the kernel, where every call of a recurrence stands in the kernel's own statements. The
    # outlined kernel holds the same recurrences in the same order, each over the subroutines it keeps.
    written = steps_written_out(_kernel(tile))
    own = own_steps(written)
    ahead.extend(target for read, target in zip(recurrences(written), carried, strict=True) if read not in own)
    keeping: dict[Subroutine, None] = {}
    if tile.own_buffers:
        raw = _kernel(tile)
        steps = recurrences(raw)
        stepped = [stmt.target for stmt in raw.iter() if isinstance(stmt, Call) and stmt.recur is not None]
        reading = [target for target in definitions(raw) if target not in steps and target.seed is None and recurrences(target.body)]
        keeping = dict.fromkeys((*stepped, *reading))
    seams = _spelled(tile, body, [*ahead, *(target for target in keeping if target not in ahead)])
    known: dict = {}
    kept = {target for target in keeping if _can_keep(tile, target, known)}
    both = [replace(seam, values=("fuse", "cut", "keep")) if seam.target in kept else seam for seam in seams[: len(ahead)]]
    return [*both, *(replace(seam, values=("fuse", "keep")) for seam in seams[len(ahead) :] if seam.target in kept)]


def steps_apart(tile: TileOp) -> tuple[Seam, ...]:
    """The seams that make each recurrence ``tile``'s kernel runs itself the kernel of its own steps: every recurrence
    seam, and the seam of every seed the kernel computes for one, so the kernel of the steps starts from a buffer.
    Cut together, they are the policy's decision where none of the kernel's arms is measured (``greedy.recurrence_unmeasured``)."""
    seams = [seam for seam in cuttable_seams(tile) if seam.target is not None]
    seeds = {seam.target.seed for seam in seams if seam.target.seed is not None}
    return tuple(seam for seam in seams if seam.target.seed is not None or seam.target in seeds)


def _spelled(tile: TileOp, body: Body, offered: list[Subroutine]) -> list[Seam]:
    """A seam for each subroutine of ``offered``, spelled by the key of its value (``value_name``), so by what it
    computes and not by its text. A value with no key, as one of a step, is spelled by its subroutine's name,
    ``s_<12 hex>``, which is its text's. Where two of one name read different buffers a number tells them apart, by
    the labels of the buffers in the kernel's key."""
    read = Buffers.of(tile)
    last = _kept_last(body, offered)
    named = {target: value_name(target, read, target in last) for target in offered}
    names = {target: found.name if (found := named[target]) is not None else target.name for target in offered}
    alike: dict[str, list[Subroutine]] = {}
    for target in offered:
        alike.setdefault(names[target], []).append(target)
    if any(len(targets) > 1 for targets in alike.values()):
        labels = buffer_labels(tile) or _roles(tile)

        def place(target: Subroutine) -> tuple:
            read = named[target].buffers if named[target] is not None else target.buffers
            at = tuple(labels.get(name, len(labels) + 1) for name in read)
            # Buffers of one value that nothing tells apart stand in either order, so which they are goes first.
            return sorted(at), at, target.name

        for targets in alike.values():
            targets.sort(key=place)
    return [
        Seam(
            f"PLACE@{names[target]}" + (f".{alike[names[target]].index(target) + 1}" if len(alike[names[target]]) > 1 else ""),
            target,
            named=named[target],
        )
        for target in offered
    ]


def kept_kernel(tile: TileOp, kept: dict[Subroutine, str]) -> tuple[LoopOp, tuple[Tensor, ...]]:
    """The Loop kernel of ``tile`` with each value of ``kept`` kept in its buffer, and those buffers. A value of a
    step is stored once a step, at the head of the loop that is the step of its recurrence; any other value is
    stored once over its cells ahead of what reads it, in the order the values call each other. Every call of a kept
    value, one in a recurrence's step too, loads its buffer (``cut_subroutines``); the rest of the kernel is written
    out. A buffer is laid out as the kernel walks it. The kernel stores and loads it: an output no other kernel
    reads."""
    body, tensors = _keeping(tile, kept)
    outputs = {**tile.loop.outputs, **{tensor.name: tensor for tensor in tensors}}
    return replace(tile.loop, body=written_out(body), outputs=outputs), tensors


def _keeping(tile: TileOp, kept: dict[Subroutine, str]) -> tuple[Body, tuple[Tensor, ...]]:
    """:func:`kept_kernel`'s body before it is written out: every other subroutine of the kernel stays called, the
    same subroutine where it reads no kept value, so a cut of the same decision finds it."""
    body = _kernel(tile)
    orders = walk_orders(body, tuple(kept))
    known: dict = {}
    tensors = []
    for target, workspace in kept.items():
        states = {stmt.recur for stmt in body.iter() if isinstance(stmt, Call) and stmt.target is target and stmt.recur is not None}
        state = value_dtype(next(iter(states)), tile.inputs, known) if len(states) == 1 else None
        dtype = workspace_dtype(target, tile.inputs, known, state)
        if dtype is None:
            raise ValueError(f"no type says what the kept value {target.name!r} holds")
        tensors.append(Tensor(name=workspace, shape=tuple(target.axes[place].extent for place in orders[target]), dtype=dtype))
    pieces, rest = cut_subroutines(body, kept, orders)
    ahead = (stmt for target in definitions(body) if kept.get(target) in pieces for stmt in pieces[kept[target]])
    stored = clamped(Body((*ahead, *rest)), _shapes({**tile.inputs, **{tensor.name: tensor for tensor in tensors}}), kept.values())
    return typed(stored, {tensor.name: tensor.dtype for tensor in tensors}), tuple(tensors)


def _shapes(buffers: dict[str, Tensor]) -> dict[str, tuple[Expression, ...]]:
    """The extents of each of ``buffers``: what a value stored over its box loads inside (``clamped``)."""
    return {name: tuple(dim.expression for dim in tensor.shape) for name, tensor in buffers.items()}


def _can_keep(tile: TileOp, target: Subroutine, known: dict) -> bool:
    """Whether ``tile``'s kernel can keep the value ``target`` (:func:`kernel_seams`), read off its body: a type says what
    the buffer holds, a value of a step has one loop of the kernel to be stored in (``stepped_at``), and one block owns
    each cell of the buffer with every reader of it (:func:`_owned`)."""
    body = _kernel(tile)
    states = {stmt.recur for stmt in body.iter() if isinstance(stmt, Call) and stmt.target is target and stmt.recur is not None}
    state = value_dtype(next(iter(states)), tile.inputs, known) if len(states) == 1 else None
    if workspace_dtype(target, tile.inputs, known, state) is None:
        return False
    return (not target.open or stepped_at(body, target) is not None) and _owned(tile, target)


def _owned(tile: TileOp, target: Subroutine) -> bool:
    """Whether one block of ``tile``'s kernel owns each cell of ``target``'s value with every reader of it, once the
    value is kept: each loop of the grid (:func:`_grid`) that a call of it reads, every call takes bare at one same
    parameter. The buffer is stored over the parameters, so its store names that loop there too. A loop of the grid
    no call reads leaves the kept kernel's grid. A cell another block read would need a launch of its own ahead of
    the readers."""
    if (grid := _grid(tile)) is None:
        return False
    reading = [args for called, args in _rooted_calls(_kernel(tile)) if called is target]
    for loop in grid:
        places = {frozenset(at for at, arg in enumerate(args) if arg == loop) for args in reading}
        if any(loop in _read(args) for args in reading) and (len(places) != 1 or len(next(iter(places))) != 1):
            return False
    return True


def _grid(tile: TileOp) -> set[str] | None:
    """The loops of ``tile``'s Loop body that its grid is: keeping a value adds a store and its loads and no loop, so
    the kept kernel's grid is the kernel's own. The lift reads the kernel written out, under names of its own, so a
    grid axis is found where a store's coordinate reads it, as the loops the body's store of that buffer reads at the
    same place (``3 - i`` reads ``i``; a flat ``4 * t + i`` reads both). Where a place reads more than the axis, every
    loop it reads counts: a loop too many only asks more of the readers. ``None`` where a grid axis is read by no
    store."""
    loops = {loop.axis.name for loop in _kernel(tile).iter_of_type(Loop)}
    stores: dict[str, set] = {}
    for write in _kernel(tile).iter_of_type(Write):
        stores.setdefault(write.output, set()).add(write.index)
    axes = {axis.name for axis in tile.place.free if axis.extent != 1}
    reached: set[str] = set()
    grid: set[str] = set()
    for spec in tile.output_specs:
        for at, index in enumerate(spec.write.index):
            if read := index.free_vars() & axes:
                reached |= read
                grid |= {name for written in stores.get(spec.write.output, ()) for name in written[at].free_vars() & loops}
    return grid if reached == axes else None


def _rooted_calls(body: Body) -> list[tuple[Subroutine, tuple]]:
    """Every call ``body`` reaches, with its arguments as the loops of ``body`` they read: a loop by its name where the
    argument is that loop bare, the set of names an expression of ``body`` reads, and ``None`` for anything else. A
    parameter of a subroutine is the loop every call of it binds it to bare, and a recurrence's parameter the loop
    every step of it binds it to (a ``recur`` of the value of a step that names it). Read to a fixpoint, since a
    recurrence and the value of its step reach each other: a parameter no call has bound yet binds nothing."""
    owners = (None, *reversed(definitions(body)))
    steps: dict[Subroutine, dict[Subroutine, None]] = {}
    for owner in owners:
        for call in (body if owner is None else owner.body).iter_of_type(Call):
            if call.recur is not None:
                steps.setdefault(call.target, {})[call.recur] = None
    seen: dict[Subroutine, list[set]] = {}
    while True:
        out: list[tuple[Subroutine, tuple]] = []
        before = {target: [set(each) for each in found] for target, found in seen.items()}
        for owner in owners:
            if owner is None:
                stmts, names = body, None
            else:
                found = seen.get(owner, [set() for _ in owner.axes])
                stmts = owner.body
                names = {axis.name: _bare(each) for axis, each in zip(owner.axes, found, strict=True)}
            for stmt in stmts.iter():
                if not isinstance(stmt, Call | Recur):
                    continue
                if names is None:
                    args = tuple(arg.name if isinstance(arg, Var) else frozenset(arg.free_vars()) for arg in stmt.args)
                else:
                    args = tuple(names.get(arg.name) if isinstance(arg, Var) else None for arg in stmt.args)
                for called in (stmt.target,) if isinstance(stmt, Call) else steps.get(owner, ()):
                    if isinstance(stmt, Call):
                        out.append((called, tuple(None if arg is _UNBOUND else arg for arg in args)))
                    for each, arg in zip(seen.setdefault(called, [set() for _ in called.axes]), args, strict=True):
                        if arg is not _UNBOUND:
                            each.add(arg if isinstance(arg, str) else None)
        if seen == before:
            return out


#: A parameter no call has bound yet, while :func:`_rooted_calls` reads to its fixpoint.
_UNBOUND = object()


def _bare(found: set) -> object:
    """What a parameter is that its calls bind to each loop of ``found``: that loop where it is one, ``None`` where it
    is more or no loop, and unbound where no call has bound it yet."""
    if not found:
        return _UNBOUND
    return next(iter(found)) if len(found) == 1 else None


def _read(args: tuple) -> set[str]:
    """The loops a call's rooted arguments (:func:`_rooted_calls`) read, bare or through an expression."""
    return {name for arg in args if arg is not None for name in ((arg,) if isinstance(arg, str) else arg)}


def _folds(target: Subroutine) -> bool:
    """Whether ``target`` is a reduction or calls one, at any depth: a one-row kernel's statistic has no parameter."""
    bodies = (target.body, *(called.body for called in definitions(target.body)))
    return any(isinstance(stmt, Accum) for stmts in bodies for stmt in stmts.iter())


def _roles(tile: TileOp) -> dict[str, int]:
    """The role each buffer fills in the kernel's exact identity (:meth:`Op.canonical_buffers`): what tells buffers
    apart in a kernel that has no key."""
    return {name: at for at, name in enumerate(tile.canonical_buffers())}


def region_name(outputs, labels: dict[str, int]) -> str | None:
    """The name of the output region that stores ``outputs``: ``store.b<n>``, ``b<n>`` being its first output in the
    kernel's key (``buffer_labels``). It follows no buffer's name and no order of the body. ``None`` where the key
    does not say."""
    at = [labels.get(name) for name in outputs]
    return None if not at or None in at else f"{REGION}{min(at)}"


def region_seams(tile: TileOp, cut: tuple = ()) -> tuple[Seam, ...]:
    """The output regions of ``tile``'s kernel once the subroutines ``cut`` are stored, or none where it has one: the
    outputs whose stores compute nothing in common with the other stores, each group a seam, named by
    :func:`region_name`. In a kernel with no key ``store.<n>`` is the region of its ``n``-th output by role
    (:func:`_roles`), a name no kernel with a key offers. A value two stores call keeps them in one region until a cut of the same
    decision stores it; then each reads the workspace and they part. None where the kernel stores its own buffers in its
    body (:func:`_stores_its_own`)."""
    if _stores_its_own(tile):
        return ()
    body = outlined(tile)
    if cut:
        _, body = cut_subroutines(body, {target: f"_{at}" for at, target in enumerate(cut)})
    regions = _regions(body)
    if len(regions) < 2:
        return ()
    labels = buffer_labels(tile)
    if (names := [region_name(region, labels) for region in regions]) and None not in names:
        return tuple(
            Seam(f"PLACE@{name}", outputs=region)
            for _, name, region in sorted(
                (min(labels[output] for output in region), name, region) for name, region in zip(names, regions, strict=True)
            )
        )
    listed = _roles(tile)
    order = sorted({write.output for write in body.iter_of_type(Write)}, key=lambda name: listed.get(name, len(listed)))
    return tuple(
        Seam(f"PLACE@store.{at + 1}", outputs=region)
        for at, region in sorted((min(map(order.index, region)), region) for region in regions)
    )


def _ahead_of_a_sweep(body: Body) -> set[Subroutine]:
    """The subroutines of ``body`` some statement calls more often than its arguments take values: a value computed
    once ahead of a sweep that does not move it, like a row's statistic. The call itself stands where placement holds
    it, ahead of the sweep; its reader is what stands inside. A call proved to repeat is one :func:`_repeats` finds. What
    a repeated value computes is repeated with it, a row's maximum behind the scale taken from it; a repeated reduction
    is asked no further, since a kernel of its own folds what stands in it once."""
    found: set[Subroutine] = set()
    for stmts, bound in ((body, ()), *((target.body, target.axes) for target in definitions(body))):
        called = {call.name: call for call in stmts.iter_of_type(Call)}

        def walk(scope: Body, around: dict[str, Dim], called=called) -> None:
            for stmt in scope:
                inner = {**around, stmt.axis.name: stmt.axis.extent} if isinstance(stmt, Loop) else around
                for nested in stmt.nested():
                    walk(nested, inner)
                if stmt.nested():
                    continue
                for name in Body((stmt,)).ssa_uses:
                    if (call := called.get(name)) is not None and _repeats(call.args, around):
                        found.add(call.target)

        walk(stmts, {axis.name: axis.extent for axis in bound})
    pending = [target for target in found if reduction(target) is None and target.seed is None]
    while pending:
        for call in pending.pop().body.iter_of_type(Call):
            if call.target not in found:
                found.add(call.target)
                if reduction(call.target) is None and call.target.seed is None:
                    pending.append(call.target)
    return found


def _repeats(args: tuple[Expression, ...], loops: dict[str, Dim]) -> bool:
    """Whether ``args`` take fewer values over ``loops`` than the loops take positions, so a call of them computes
    one value more than once. The values are bounded from above, never guessed: the loops an argument names take
    every position, and an argument takes no more values than its integer range holds over static loops. So the
    proved cases are a loop no argument names, and an argument whose range is smaller than the loops it names: a
    quotient or a remainder by a number, or any affine sum of them. What is not proved stays where it is: a quotient
    by a coordinate, two arguments that together take fewer values than each bound allows, an argument through a
    choice the range cannot narrow. A loop whose extent is known only at run time counts as more than one position
    where no argument names it, and is compared by name alone where one does."""
    named = {name for arg in args for name in arg.free_vars()} & set(loops)
    if any(not loops[name].is_static or loops[name].as_static() != 1 for name in set(loops) - named):
        return True
    if not all(extent.is_static for extent in loops.values()):
        return False
    static = {name: extent.as_static() for name, extent in loops.items()}
    ranges = SimplifyCtx({name: Interval(0, extent - 1) for name, extent in static.items()})
    values = 1
    for arg in args:
        spread = arg.range(ranges)
        values *= min(math.prod(static[name] for name in arg.free_vars() & named), spread.hi - spread.lo + 1 if spread else math.inf)
    return values < math.prod(static.values())


def _sums_products(target: Subroutine) -> bool:
    """Whether ``target`` is a sum of products: the reduction a kernel of its own runs on tensor cores."""
    folded = reduction(target)
    if folded is None or folded.op.name != "add" or not isinstance(folded.value, Var):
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
        if seam.target is not None and reduction(seam.target) is not None and (seam.target in ahead or _sums_products(seam.target))
    )
    chosen = (*reductions, *region_seams(tile, tuple(seam.target for seam in reductions)))
    return chosen if len(chosen) > 1 else ()


def kernel_seams(tile: TileOp) -> tuple[Seam, ...]:
    """Every seam of ``tile``'s kernel with the values its ``PLACE`` key takes, the one list of them: each value that is
    a seam, ``cut`` where a piece can compute it ahead of its readers and ``keep`` where the kernel can store it once
    for them, beside ``fuse`` (:func:`_value_seams`); each output region, where the kernel has several, and each
    subroutine and output region a cut may join (:func:`join_pairs`), ``fuse`` or ``cut``. A decision of several seams
    is a set of these keys, no key of its own."""
    if tile.loop is None:
        return ()
    values = _value_seams(tile)
    cuts = (*(seam for seam in values if "cut" in seam.values), *region_seams(tile))
    return (
        *cuts,
        *(seam for seam in values if "cut" not in seam.values),
        *(Seam(joined_spelling(producer, region), producer.target, region.outputs) for producer, region in join_pairs(tile, cuts)),
    )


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
    share the correction the state update subtracts. Where the kernel's other stores only copy the subroutine out
    (:func:`_only_copied`), the joined piece is the kernel itself and the pair is no decision."""
    body = outlined(tile)
    offered = {seam.target for seam in seams if seam.target is not None}
    outputs = tuple(dict.fromkeys(write.output for write in body.iter_of_type(Write)))
    pairs = []
    for producer in (seam for seam in seams if seam.target is not None):
        inside = set(definitions(producer.target.body))
        for region in region_seams(tile, (producer.target,)):
            within = set(definitions(storing(body, region.outputs)))
            if producer.target in within or not within & inside & offered:
                continue
            others = storing(body, tuple(name for name in outputs if name not in region.outputs))
            if not _only_copied(others, producer.target):
                pairs.append((producer, region))
    return tuple(pairs)


def value_dtype(target: Subroutine, inputs, known: dict, state=None):
    """The dtype of the value ``target`` returns: a load at its buffer's element type, an operation at the promotion
    of its operands (:func:`~emmy.compiler.ir.tile.ops.assign_dtype`, as the lift types a term's results), a
    reduction at the type of what it folds, and a select at the type of its branches, which it passes on as it is. Branches
    of several types, which the lift refuses, have their promotion as an addition's operands
    (:func:`~emmy.compiler.ir.expression.promoted_dtype`): a zero-padded read selects between a 16-bit load and an f32
    zero. A recurrence's state is a select of its seed and what its step
    returns, so it has the promotion of the two, the step reading the state at that type: an integer count from an
    integer zero is an integer, and a 16-bit step from an f32 zero is f32. A value of a step reads the state of the
    recurrence that calls it, at the type ``state``. ``None`` where a value it reads is untyped, or where no one type
    is both."""
    if target.open:
        if (target, state) not in known:
            known[target, state] = _returned(target, inputs, known, state)
        return known[target, state]
    if target in known:
        return known[target]
    if target.seed is None:
        known[target] = _returned(target, inputs, known, None)
        return known[target]
    number = isinstance(target.seed, Literal)
    seeded = get_dtype(promoted_dtype(target.seed, lambda _: None)) if number else value_dtype(target.seed, inputs, known)
    state = _promoted(seeded, _returned(target, inputs, known, seeded))
    if state != seeded and _promoted(seeded, _returned(target, inputs, known, state)) != state:
        state = None
    known[target] = state
    return state


def _promoted(*found):
    return get_dtype(dtype_promote("add", [dtype.name for dtype in found])) if found and None not in found else None


def _returned(target: Subroutine, inputs, known: dict, state):
    """The dtype of what ``target``'s body returns where it reads its recurrence's state at the type ``state``."""
    env: dict[str, object] = {}

    def walk(stmts) -> None:
        for stmt in stmts:
            if isinstance(stmt, Load):
                tensor = inputs.get(stmt.input)
                env.update((name, stmt.dtype or (tensor.dtype if tensor is not None else None)) for name in stmt.names)
            elif isinstance(stmt, Recur):
                env[stmt.name] = state
            elif isinstance(stmt, Call):
                read = state if stmt.recur is None else value_dtype(stmt.recur, inputs, known)
                env[stmt.name] = value_dtype(stmt.target, inputs, known, read)
            elif isinstance(stmt, Assign):
                env[stmt.name] = assign_dtype(stmt, env)
            elif isinstance(stmt, Accum):
                folded = [env.get(name) for name in stmt.deps() if name != stmt.name]
                env[stmt.name] = stmt.dtype or (None if None in folded else max(folded, key=lambda dtype: dtype.nbytes, default=F32))
            elif isinstance(stmt, (Init, Let)):
                env[stmt.name] = stmt.dtype
            elif isinstance(stmt, Select):
                first, *others = (env.get(branch.value) for branch in stmt.branches)
                env[stmt.name] = first if all(other == first for other in others) else _promoted(first, *others)
            for nested in stmt.nested():
                walk(nested)

    walk(target.body)
    return env.get(target.result)


def workspace_dtype(target: Subroutine, inputs, known: dict, state=None):
    """The dtype a workspace holds ``target``'s value at. A reduction's carrier holds what a sum of its values' kind
    holds (:func:`~emmy.compiler.ir.types.folded_dtype`), whatever it folds: f32 for floats until lowering decides it,
    i64 for integers, which an f32 holds exactly only below 2**24. Any other value is stored at the type it is computed
    at (:func:`value_dtype`): a reduction its reader rounds is the rounded value, so the conversion happens once in the
    piece, and a 16-bit workspace is one a warp atom's copy transports can stage."""
    value = value_dtype(target, inputs, known, state)
    if isinstance(target.body.definitions[target.result], Accum):
        return F32 if value is None else folded_dtype(ElementwiseImpl("add"), value)
    return value


def stored_as(tile: TileOp, seams) -> dict[Seam, tuple[str, tuple]]:
    """What the workspace a cut of each subroutine among ``seams`` stores holds: its dtype, and the extents it is stored
    over, a recurrence kept at its last step alone (:func:`_kept_last`) over the extents of a step."""
    known: dict[Subroutine, object] = {}
    targets = [seam.target for seam in seams if seam.target is not None]
    last = _kept_last(outlined(tile), targets)
    extents = {target: tuple(axis.extent for axis in target.axes[target in last :]) for target in targets}
    dtypes = {target: str(workspace_dtype(target, tile.inputs, known)) for target in targets}
    return {seam: (dtypes[seam.target], extents[seam.target]) for seam in seams if seam.target is not None}


def output_map(root: Node) -> dict[str, str]:
    """Stable temporary output names used by every sibling of a cut of ``root``: one per buffer of the kernel a piece
    of the cut writes. A port of the kernel's own buffers is none: no other kernel reads it, and each piece that
    holds such a buffer takes a port of its own (:func:`_lift_pieces`)."""
    ports = set(node_ports(root.op))
    return {name: f"{name}{_PLACED}" for name in root.buffer_names() if name not in ports}


def _reads(kernel: LoopOp, buffers) -> list[str]:
    """The names of ``buffers`` that ``kernel`` reads, in their order."""
    read = set(kernel.inputs)
    return [name for name in buffers if name in read]


def _kernels_of(body: Body, workspaces: dict[Subroutine, str], regions, joins, pieces: dict[str, Body], rest: Body):
    """The kernels a cut of ``body`` into ``pieces`` and ``rest`` leaves, each the values it stores and the outputs: one
    per output region, and one per set of values that read the same workspaces, which one kernel computes together.
    A pair of ``joins``, a value and the first output of a region, puts the two in one kernel. A value nothing reads
    is stored by none: a chosen seam goes unread where another chosen seam's piece reads none of it, and a buffer no
    launch reads is dead scratch the backend refuses."""
    names = set(workspaces.values())
    reads = {workspace: _buffers(piece) & names for workspace, piece in pieces.items()}
    pending, live = list(_buffers(rest) & names), set()
    while pending:
        if (workspace := pending.pop()) not in live:
            live.add(workspace)
            pending.extend(reads[workspace])
    together: dict[frozenset[str], list[Subroutine]] = {}
    for target, workspace in workspaces.items():
        if workspace in live:
            together.setdefault(frozenset(reads[workspace]), []).append(target)
    kernels = [(tuple(targets), ()) for targets in together.values()] + [((), outputs) for outputs in regions if outputs]
    for target, output in joins:
        value = next((kernel for kernel in kernels if target in kernel[0]), None)
        region = next(kernel for kernel in kernels if output in kernel[1])
        if value is not None and value is not region:
            kernels = [kernel for kernel in kernels if kernel is not value and kernel is not region]
            kernels.append((value[0] + region[0], value[1] + region[1]))
    return kernels


def _buffers(body: Body) -> set[str]:
    """Every buffer ``body`` reads, the ones its subroutines read among them."""
    return {load.input for load in body.loads} | {name for target in definitions(body) for name in target.buffers}


def arm(root: Node, decision, seams: tuple[Seam, ...] | None = None) -> DeferredFork | None:
    """The one arm that takes ``decision`` on ``root``'s kernel: each key one of its seams (:func:`kernel_seams`,
    ``seams`` where the caller read them already), with a value the seam takes. Every seam it cuts is cut in one
    realization, a joined pair in one piece, and every value it keeps is kept by the kernel the cut leaves holding it.
    A decision that cuts and keeps nothing fuses: the kernel stays as it is. ``None`` where a key names no seam of
    this kernel, or a value its seam does not take: the decision is another kernel's."""
    tile: TileOp = root.op
    taken = {str(key): str(value) for key, value in decision.items() if value != "fuse"}
    if not taken:
        return DeferredFork(lambda: replace(tile, placement_decided=True), dict(decision) or {"PLACE": "fuse"})
    resolved = _resolved(tile, kernel_seams(tile) if seams is None else seams, taken)
    if resolved is None:
        return None
    cut, joins, kept = resolved
    if cut and kept and reads_kept(tile, cut, kept):
        return None
    if cut:
        values = [seam.target for seam in cut if seam.target is not None]
        known = None if kept or len(values) > 1 else lambda: _shapes_left(root, cut, joins)
        return DeferredFork(
            lambda: realize(root, cut, joins=joins, keeps=kept), taken, structural=True, output=output_map(root), leaves_kernels=known
        )
    return DeferredFork(lambda: realize_kept(root, kept), taken, structural=True, output=output_map(root))


def _shapes_left(root: Node, cut: tuple[Seam, ...], joins: tuple) -> tuple[tuple[tuple, tuple], ...]:
    """The kernels the cut of ``root`` at ``cut`` leaves, which stores one value at most, as the shapes of the buffers each
    writes and of the workspace where it reads that: one for each output region, one for the outputs left and one for the
    value, which a region of ``joins`` stores with its own outputs. Of several kernels that store outputs nothing here
    says which reads the workspace, only that one does."""
    shape = {name: tuple(tensor.shape) for name, tensor in zip(root.buffer_names(), root.outputs, strict=True) if name in output_map(root)}
    regions = [seam.outputs for seam in cut if seam.outputs]
    taken = {name for outputs in regions for name in outputs}
    writes = [[shape[name] for name in outputs] for outputs in (*regions, tuple(name for name in shape if name not in taken)) if outputs]
    values = [seam.target for seam in cut if seam.target is not None]
    if not values:
        return tuple((tuple(each), ()) for each in writes)
    stored = _workspace_shape(values[0], None, values[0] in _kept_last(outlined(root.op), values))
    if joins:
        writes[regions.index(joins[0][1].outputs)].append(stored)
        return (*((tuple(each), ()) for each in writes), ((), (stored,)))
    if len(writes) == 1:
        return ((tuple(writes[0]), (stored,)), ((stored,), ()))
    return (*((tuple(each), ()) for each in writes), ((stored,), ()), ((), (stored,)))


def _workspace_shape(target: Subroutine, order: tuple[int | None, ...] | None, last: bool) -> tuple[Dim, ...]:
    """The shape of the workspace that holds ``target``'s value, as ``cut_subroutines`` reads one."""
    cell = workspace_cell(tuple(axis.extent for axis in target.axes), order, last)
    return tuple(Dim(1) if isinstance(extent, Literal) else extent for extent in cell)


def _resolved(tile: TileOp, seams: tuple[Seam, ...], decision: dict[str, str]):
    """The seams ``decision`` cuts, the pairs it joins and the seams of the values it keeps, or ``None`` where a
    key is no seam of ``seams`` taking its value. An output region is read with the subroutines the decision cuts
    already stored, as one decision cuts them: a value two stores call keeps them in one region until it is cut."""
    named = {seam.spelling: seam for seam in seams}
    targets = tuple(
        dict.fromkeys(
            named[half].target
            for key, value in decision.items()
            if value == "cut"
            for half in joined_halves(key)
            if half in named and named[half].outputs == ()
        )
    )
    regions = {seam.spelling: seam for seam in region_seams(tile, targets)} if targets else {}
    # A decision is a set of its keys: the pieces follow the kernel's order of its seams, whatever order the keys came in.
    order = {key: at for at, key in enumerate((*named, *(key for key in regions if key not in named)))}
    cut: list[Seam] = []
    joins: list[tuple[Seam, Seam]] = []
    kept: list[Seam] = []
    for key, value in sorted(decision.items(), key=lambda item: order.get(item[0], len(order))):
        seam = regions.get(key, named.get(key))
        if seam is None or value not in seam.values:
            return None
        if value == "keep":
            kept.append(seam)
            continue
        found = [seam]
        if seam.target is not None and seam.outputs:
            producer, region = joined_halves(key)
            found = [named[producer], Seam(region, outputs=seam.outputs)]
            joins.append((found[0], found[1]))
        cut.extend(each for each in found if each.spelling not in {chosen.spelling for chosen in cut})
    return tuple(cut), tuple(joins), tuple(kept)


def reads_kept(tile: TileOp, cut: tuple[Seam, ...], kept: tuple[Seam, ...]) -> list[str]:
    """The seams among ``cut`` whose value reads a value of ``kept``: what a cut value may read is nothing kept. A
    kept buffer is the kernel's own, which no other kernel reads, so a decision that keeps a value and cuts one that
    reads it is no decision. A value reads a kept one where keeping changes it: it loads the buffer then."""
    reading, _ = _keeping(tile, {seam.target: f"_kept{at}" for at, seam in enumerate(kept)})
    reached = _outlined_body(reading).reached()
    return [seam.spelling for seam in cut if seam.target is not None and seam.target not in reached]


def realize(root: Node, seams, *, joins: tuple = (), keeps: tuple[Seam, ...] = ()) -> Graph:
    """The fragment that replaces ``root``'s kernel cut at ``seams``: one piece per subroutine, storing its
    workspace, one per output region, storing the kernel's own outputs, and the piece that keeps the rest. Several
    seams are one composed decision. ``joins`` pairs a subroutine with an output region, both among ``seams``: one
    kernel stores both. ``keeps`` are the values of the same decision the kernel keeps. It keeps them first
    (:func:`kept_kernel`) and is cut after: a value a piece stores reads no kept value, which the decision is refused
    for (:func:`reads_kept`), so each seam is the same on the kernel that keeps them. Each kept buffer goes with
    the rest of the kernel, which loads it, and that piece's placement is decided, as a kernel that keeps a value's is.

    Every piece leaves its placement open, so it can decide the seams it still holds. A cut never erases an earlier
    cross-CTA decision: every piece inherits the parent's split receipt. Every kernel the cut leaves is a new kernel
    and carries the :data:`PIECE` hint."""
    tile: TileOp = root.op
    kept: tuple[Tensor, ...] = ()
    if keeps:
        reading, kept = _keeping(tile, {seam.target: f"{root.id}__kept_{seam_token(tile, seam.spelling)}" for seam in keeps})
        body = _outlined_body(reading)
    else:
        body = outlined(tile)
    stored = [seam for seam in seams if seam.target is not None]
    owning = [seam for seam in seams if seam.outputs]
    # A value that is some of the cells of another one of the decision is read from that one's workspace, and so is one no
    # seam names: neither is computed again.
    parts = parts_of(body, [seam.target for seam in stored])
    workspaces = {seam.target: f"{root.id}__place_{seam_token(tile, seam.spelling)}_0" for seam in stored if seam.target not in parts}
    held = (*tile.place.serial, *tile.place.free)
    units = tuple(sum(other.extent != 1 for other in held[:at]) for at, axis in enumerate(held) if axis.extent == 1)
    known: dict[Subroutine, object] = {}
    # A state is stored at its own type, never at f32 for being a state: an integer count in a float workspace is
    # wrong past what the float holds exactly.
    stored = {target: (workspace_dtype if target.seed is None else value_dtype)(target, tile.inputs, known) for target in workspaces}
    # A value that reads a number bound at no type has the type the crate gives it, by the number's own.
    stored.update({target: get_dtype(target.dtype) for target, dtype in stored.items() if dtype is None and target.dtype is not None})
    last = _kept_last(body, workspaces)
    if untyped := [target.name for target, dtype in stored.items() if dtype is None]:
        raise ValueError(
            f"the kernel {root.id!r} holds {untyped}, cut into kernels of their own, and no type says what their workspaces hold"
        )
    # A workspace is laid out as the kernel that reads it walks it, whatever the order of the subroutine's own
    # parameters.
    orders = workspace_orders(body, tuple(workspaces), units)
    tensors = {}
    for target, workspace in workspaces.items():
        tensors[workspace] = Tensor(workspace, _workspace_shape(target, orders.get(target), target in last), stored[target])

    # A port of the kernel's own buffers is no piece's to inherit: a piece that holds such a buffer takes a port of
    # its own below, once it is lifted.
    renamed = output_map(root)
    taken = [name for seam in owning for name in seam.outputs]
    regions = (*(seam.outputs for seam in owning), (*(name for name in renamed if name not in taken), *(tensor.name for tensor in kept)))
    joined = [(producer.target, region.outputs[0]) for producer, region in joins]
    kernels = _kernels_of(body, workspaces, regions, joined, *cut_subroutines(body, workspaces, orders, last=last, parts=parts))

    # Each kernel is written as one body from the one the cut is of: the outputs it stores and the values it stores,
    # cut at every value another kernel stores. It forms a kernel like any other, which says for itself what stays a
    # subroutine in it, and is formed once: forming a kernel normalizes its body, the cost of a cut of a large kernel.
    # A load of a workspace says its type, as every load of a kernel does.
    types = {name: tensor.dtype for name, tensor in tensors.items()}
    # A piece stores its values over their boxes, each load of them inside its buffer.
    shapes = _shapes({**tile.inputs, **tensors})
    pending = []
    for targets, outputs in kernels:
        stored_at = ((target, workspaces[target], orders.get(target), target in last) for target in targets)
        values = (storing_value(*each) for each in stored_at)
        whole = Body((*(stmt for value in values for stmt in value), *storing(body, outputs)))
        others = {target: workspace for target, workspace in workspaces.items() if target not in targets}
        _, piece = cut_subroutines(whole, others, orders, last=last, parts=parts)
        own = tuple(workspaces[target] for target in targets)
        pending.append((LoopOp(body=typed(clamped(piece, shapes, own), types)), own, outputs))
    fragment = input_fragment(root, tile.inputs.__getitem__)
    placed: set[str] = set()
    while pending:
        unwritten = {workspace for _, own, _ in pending for workspace in own}
        ready = [kernel for kernel in pending if not unwritten.difference(kernel[1]).intersection(kernel[0].inputs)]
        if not ready:
            raise ValueError(f"the pieces of the kernel {root.id!r} read each other's workspaces in a cycle")
        for piece, own, outputs in ready:
            keeping = tuple(tensor for tensor in kept if tensor.name in outputs)
            _add_kernel(fragment, root, piece, outputs, renamed, tuple(tensors), own=(*(tensors[name] for name in own), *keeping))
            placed.update(tensor.name for tensor in keeping)
        pending = [kernel for kernel in pending if not any(kernel is each for each in ready)]
    if lost := [tensor.name for tensor in kept if tensor.name not in placed]:
        raise ValueError(f"no kernel the cut of {tile.name!r} leaves holds the values {lost} to keep")

    _lift_pieces(fragment, tile, kept=frozenset(tensor.name for tensor in kept))
    for node in [node for node in fragment.nodes.values() if isinstance(node.op, TileOp)]:
        node.op = node.op.with_io(fragment, node)
    return fragment


def _lift_pieces(fragment: Graph, tile: TileOp, kept: frozenset[str] = frozenset(), **decided) -> None:
    """Lift every Loop kernel of ``fragment``, the pieces that replace ``tile``'s kernel: each a new kernel, with the
    parent's split receipt and ``decided`` of its own decisions taken. A piece that stores one of the buffers ``kept``
    holds the values the decision kept: its placement is decided, as the kernel that keeps a value's is."""
    for node in fragment.nodes.values():
        if isinstance(node.op, LoopOp):
            lifted = lift_kernel(node.op.with_io(fragment, node))
            taken = {**decided, "placement_decided": True} if kept & {tensor.name for tensor in node.outputs} else dict(decided)
            node.op = replace(
                lifted,
                op=rewrite_twisted(lifted.op, lifted.axes, lifted.output_specs),
                split_consumed=tile.split_taken,
                knobs=consume_kernel_row(lifted.knobs),
                **taken,
            )
            node.hints.set(PIECE, True)
            # A piece with buffers of its own owns their ports, laid out as the piece stores them.
            node.outputs = (*node.outputs, *state_ports(lifted, node.id, [tensor.name for tensor in node.outputs]))


def _add_kernel(fragment: Graph, root: Node, piece: LoopOp, outputs, renamed: dict[str, str], workspaces=(), own=()) -> None:
    """Add to ``fragment`` the kernel ``piece`` that stores ``outputs`` of ``root``'s buffers, under their temporary
    names ``renamed``, and the buffers ``own`` beside them. It reads the ``workspaces`` and the inputs of ``root`` its
    body loads."""
    by_name = dict(zip(root.buffer_names(), root.outputs, strict=True))
    ordered = tuple(name for name in root.buffer_names() if name in outputs)
    ports = tuple(replace(by_name[name], name=name if index == 0 else renamed[name]) for index, name in enumerate(ordered))
    # A buffer an output is stored over is an edge the body never loads; it stays an input.
    inputs = [*_reads(piece, [name for name in workspaces if name not in piece.outputs]), *_reads(piece, root.inputs)]
    inputs += [port.alias for port in ports if port.alias in root.inputs and port.alias not in inputs]
    op = piece.rename_buffers({name: renamed[name] for name in ordered})
    node_id = renamed[ordered[0]] if ordered else own[0].name
    fragment.add_node(op=op, inputs=inputs, outputs=(*ports, *own), node_id=node_id)
    fragment.outputs.extend(renamed[name] for name in ordered)


def realize_kept(root: Node, keeps: tuple[Seam, ...]) -> Graph:
    """The fragment that replaces ``root``'s kernel with the one kernel that keeps the values of the seams ``keeps``
    (:func:`kept_kernel`). It is a new kernel, like a piece of a cut. Its placement is decided: a further cut of a
    kernel that loads what it stores is not offered."""
    tile: TileOp = root.op
    loop, tensors = kept_kernel(tile, {seam.target: f"{root.id}__kept_{seam_token(tile, seam.spelling)}" for seam in keeps})
    renamed = output_map(root)
    fragment = input_fragment(root, tile.inputs.__getitem__)
    # A state's port is its kernel's own buffer: the kept kernel takes its own, once it is lifted.
    _add_kernel(fragment, root, LoopOp(body=loop.body), tuple(tile.loop.outputs), renamed, own=tensors)
    _lift_pieces(fragment, tile, placement_decided=True)
    return fragment


def _kept_last(body: Body, targets) -> frozenset[Subroutine]:
    """The recurrences among ``targets`` every reader in ``body`` reads at its last step: a cut keeps that step alone,
    each step storing over the one before."""
    steps = _steps_read(body)
    return frozenset(
        target
        for target in targets
        if target.seed is not None
        and (extent := target.axes[0].extent).is_static
        and steps.get(target) == {Literal(int(extent.as_static()) - 1, "int")}
    )


def _steps_read(body: Body) -> dict[Subroutine, set]:
    """The steps each recurrence ``body`` reaches is read at: by ``body`` and by every subroutine it reaches, the
    steps and the seeds of the recurrences among them. A read a recurrence makes of itself, a step back, is none."""
    steps: dict[Subroutine, set] = {}
    for stmts in (body, *(target.body for target in body.reached())):
        for stmt in stmts.iter():
            if isinstance(stmt, Call) and stmt.target.seed is not None:
                steps.setdefault(stmt.target, set()).add(stmt.args[0])
    return steps
