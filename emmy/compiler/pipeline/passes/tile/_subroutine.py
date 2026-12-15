"""The cut as a rewrite of a kernel's body.

A Loop kernel keeps a subroutine where it names repeated work, and each is a seam. A reduction the kernel reads once
is a seam too, the boundary between two kernels: the cut makes it a subroutine where it reads the kernel
(:func:`outlined`). Cutting a subroutine leaves a piece that stores the subroutine's value over its parameters into
a workspace, and turns every call of it into a load of that workspace at the call's arguments: in the root, in the
other subroutines, and in the other pieces. A kernel that stores outputs with nothing computed in common has a
second kind of seam: the outputs one piece takes, with what only they read. No buffer is added for that one.

Each body that comes back forms a kernel like any other, which keeps the subroutines the rule names: it is lifted
once, from its own body, and a further cut of it is the same rewrite of that body.

A cut is evidence's choice but for one case: a kernel that would run a recurrence in one block, with no grid
(:func:`one_block`). The lift parts it into its output regions, or cuts its recurrences out (:func:`gridded`). That
cut has no other arm, so it is no decision.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F32
from emmy.compiler.dtype import get as get_dtype
from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import Literal, Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import (
    NotSupported,
    cut_subroutines,
    definitions,
    in_steps,
    read_at_one_cell,
    recurrence_calls,
    recurrences,
    stepped_back,
    storing,
    walk_orders,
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
    outline_value,
    steps_written_out,
    written_out,
)
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.ir.tile.ir import loaded_buffers
from emmy.compiler.ir.tile.ops import assign_dtype, owns_outputs_it_cannot_bind
from emmy.compiler.pipeline.knob import consume_kernel_row
from emmy.compiler.pipeline.passes.loop.fusion._region import join
from emmy.compiler.pipeline.passes.tile._fromloop import node_ports, read_whole
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._split import input_fragment, piece_prefix, state_ports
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
    """One place a kernel can be cut: a subroutine whose value a piece stores (``target``), or the outputs a piece
    takes with what only they read (``outputs``). ``spelling`` is its ``PLACE`` key: the subroutine's name, which is
    its content's, or ``store.<n>`` for the region of the kernel's ``n``-th output, in the order of :func:`_listed`."""

    spelling: str
    target: Subroutine | None = None
    outputs: tuple[str, ...] = ()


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
    return digest(parent.identity_key(structural=False) or "", spelling)[:10]


def reduction(target: Subroutine) -> Accum | None:
    """The reduction ``target``'s value is, or ``None``: what it folds, or what it folds rounded as its reader takes it
    (``_folded``)."""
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


def outlined(tile: TileOp) -> Body:
    """The body of ``tile``'s kernel a cut rewrites: every seam a call of its subroutine. The subroutines are the
    kernel's own, and each reduction it reads once, which the kernel keeps written out, is made one here, as its
    reader takes it (``_folded``)."""
    # A value of a step is no seam: the cut reads the kernel with each computed where it is read.
    body = steps_written_out(tile.loop.body)
    return _outlined(body.exact_hash, body)


@lru_cache(maxsize=256)
def _outlined(exact: int, body: Body) -> Body:
    # ``exact`` keys the memo beside the body: two bodies that differ in a size hint alone are equal, and each
    # keeps its own hint in the body outlined from it.
    formed: dict[Subroutine, Subroutine] = {}

    def place(stmts: Body, around: tuple, roots: tuple[str, ...]) -> Body:
        """One place of the kernel: the subroutines it calls first, then each reduction it folds itself."""
        stmts = stmts.map(lambda stmt: stmt.replace(target=over(stmt.target)) if isinstance(stmt, Call) else stmt)
        for name in _folded(stmts):
            if name not in roots and (found := outline_value(stmts, name, around, list(roots))) is not None:
                stmts = found[0]
        return stmts

    def over(target: Subroutine) -> Subroutine:
        if target not in formed:
            inner = place(target.body, target.axes, (target.result,))
            seed = None if target.seed is None else over(target.seed)
            same = inner == target.body and seed is target.seed
            formed[target] = target if same else canonical_subroutine(Subroutine(target.name, target.axes, inner, target.result, seed))
        return formed[target]

    return _stored_as_codes(place(body, (), ()))


def _folded(body: Body) -> list[str]:
    """The value of each reduction ``body`` folds, at any depth, each after the ones its loop holds: the accumulator,
    or its rounding where that is its one reader. A reduction's carrier is f32, and the rounding its source program
    performed is part of the value its reader takes, so the two are one seam."""
    found: list[str] = []
    readers: dict[str, list[Statement]] = {}
    for stmt in body.iter():
        if not stmt.nested():
            for name in Body((stmt,)).ssa_uses:
                readers.setdefault(name, []).append(stmt)

    def walk(stmts: Body) -> None:
        for stmt in stmts:
            for nested in stmt.nested():
                walk(nested)
            if isinstance(stmt, Accum) and stmt.name not in found:
                found.append(stmt.name)

    def taken(name: str) -> str:
        read = [stmt for stmt in readers.get(name, ()) if not (isinstance(stmt, Accum) and stmt.name == name)]
        rounds = len(read) == 1 and isinstance(read[0], Assign) and read[0].value == Var(name) and read[0].dtype is not None
        return read[0].name if rounds and read[0].dtype.nbytes < 4 else name

    walk(body)
    return [taken(name) for name in found]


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
    decoding = {target: found for target in definitions(body) if (found := _codes(target)) is not None}
    if not decoding:
        return body
    rewritten: dict[Subroutine, Subroutine] = {}

    def over(target: Subroutine) -> Subroutine:
        found = rewritten.get(target)
        if found is None:
            inner = target.body.map(call)
            seed = None if target.seed is None else over(target.seed)
            same = inner == target.body and seed is target.seed
            found = rewritten[target] = (
                target if same else canonical_subroutine(Subroutine(target.name, target.axes, inner, target.result, seed))
            )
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

    return body.map(call)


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
    stand, converted at most by the store itself. The piece is then the kernel itself, so the cut is no decision: its
    price is the kernel's own plus a copy, and a stored decision whose piece is its parent prices itself without
    end."""
    _, rest = cut_subroutines(body, {target: "_"})
    read: tuple | None = None
    for stmt in rest.iter():
        if isinstance(stmt, Load) and stmt.input == "_" and read in (None, stmt.index if target.axes else ()):
            read = stmt.index if target.axes else ()
        elif isinstance(stmt, Write):
            if read is None or sorted(str(at) for at in stmt.index if not isinstance(at, Literal)) != sorted(map(str, read)):
                return False
        elif not isinstance(stmt, Loop):
            return False
    return read is not None


def cuttable_seams(tile: TileOp) -> tuple[Seam, ...]:
    """Every seam of ``tile``'s kernel: the subroutines it keeps and the reductions it folds, at any depth, and its
    output regions where it has several. A subroutine with no parameter that folds nothing is a scalar the kernel
    computes in passing, and one that only loads copies global memory: storing either removes no work. A subroutine
    that calls a recurrence runs inside the step, after the step before it, so its own kernel would run every step
    ahead of the first. One the kernel only copies to its outputs is the kernel itself (:func:`_only_copied`).

    A recurrence is a seam where the kernel is not the kernel of its steps already: one it runs among its other
    statements, ahead of what reads it or in the loop that reads it back (``in_steps``). Uncut, its steps are a loop
    of the kernel's term and its state a buffer of the kernel's own. Cut, it is the kernel of its own steps, which
    stores every one, or the last where nothing reads another, and what read it reads that workspace. Its seed is a
    seam like any subroutine: a seed the kernel computes, cut, is a buffer the state starts from."""
    if tile.loop is None:
        return ()
    body = outlined(tile)
    carried = recurrences(body)
    stored = _stored_whole(body)
    offered = [
        target
        for target in definitions(body)
        if target not in stored
        and (target.axes or _folds(target))
        and target not in carried
        and not recurrences(target.body)
        and not all(isinstance(stmt, Load) for stmt in target.body.iter())
        and not _only_copied(body, target)
    ]
    # A seed the kernel computes is a value ahead of the first step: no call names it, its recurrence starts from it.
    offered.extend(target.seed for target in carried if not read_whole(target.seed) and target.seed not in offered)
    # Read as the lift reads the kernel, where every call of a recurrence stands in the kernel's own statements. The
    # outlined kernel holds the same recurrences in the same order, each over the subroutines it keeps.
    written = steps_written_out(tile.loop.body)
    calls = recurrence_calls(written)
    stepped = in_steps(written)
    for read, target in zip(recurrences(written), carried, strict=True):
        if read not in stepped or (read in calls and stepped_back(written, read, calls[read]) is not None):
            offered.append(target)
    return (*_spelled(tile, offered), *region_seams(tile))


def steps_apart(tile: TileOp) -> tuple[Seam, ...]:
    """The seams that make each recurrence ``tile``'s kernel runs itself the kernel of its own steps: every recurrence
    seam, and the seam of every seed the kernel computes for one, so the kernel of the steps starts from a buffer.
    Cut together, they are the lift's one arm for a kernel with no grid (:func:`gridded`), and the pick of a kernel
    with one where none of its arms is measured (``greedy.recurrence_unmeasured``)."""
    seams = [seam for seam in cuttable_seams(tile) if seam.target is not None]
    seeds = {seam.target.seed for seam in seams if seam.target.seed is not None}
    return tuple(seam for seam in seams if seam.target.seed is not None or seam.target in seeds)


def gridded(root: Node) -> Graph | None:
    """The fragment that gives a grid to every recurrence of ``root``'s kernel, which would run them in one block
    (:func:`one_block`): the kernel parted into its output regions, or, where it has one, cut into the kernels of its
    steps (:func:`steps_apart`). A region that still runs one in one block is cut the same way, as every piece of a
    cut is (:func:`realize`). An output that reads none of the steps, like a padded input beside them, shares no batch
    with them, and kept beside them leaves the kernel no grid. ``None`` where neither parts the kernel: one region,
    whose recurrences it runs step by step already, so none is a seam; it stays one block."""
    seams = region_seams(root.op) or steps_apart(root.op)
    return realize(root, seams) if seams else None


def one_block(tile: TileOp) -> bool:
    """Whether ``tile``'s kernel runs a recurrence itself with no grid axis: every cell of every step in one block.
    The lowering lacks a grid for such a kernel, so the lift cuts its recurrences out (``steps_apart``), each into the
    kernel of its own steps with a grid over its cells, as it cut them before a kernel ran its own steps. That cut has
    one arm. A kernel whose nests share a batch has that batch for a grid (``_fromloop._batched``), and keeps both.

    Two rules keep a recurrence out of a kernel, each for its own reason: this one is the lowering's, a kernel with no
    grid has no arm that runs it in more than one block; ``greedy.recurrence_unmeasured`` is the evidence's, a
    kernel with a grid keeps its recurrences on a measurement or a pin alone."""
    return bool(tile.own_buffers) and not tile.carries and all(axis.extent == 1 for axis in tile.place.free)


def _spelled(tile: TileOp, offered: list[Subroutine]) -> list[Seam]:
    """A seam for each subroutine of ``offered``, spelled by its content, and by its buffers' roles where two of one
    content read different buffers (:func:`_listed`)."""
    listed = _listed(tile)
    alike: dict[str, list[Subroutine]] = {}
    for target in offered:
        alike.setdefault(target.name, []).append(target)
    for targets in alike.values():
        targets.sort(key=lambda target: tuple(listed.get(name, len(listed)) for name in target.buffers))
    return [
        Seam(f"PLACE@{target.name}" + (f".{alike[target.name].index(target) + 1}" if len(alike[target.name]) > 1 else ""), target)
        for target in offered
    ]


def kept_seams(tile: TileOp) -> tuple[Seam, ...]:
    """The values ``tile``'s kernel can keep, each a seam spelled ``keep``: a value of a step, and a value that
    reads a recurrence the kernel runs itself. Neither is a seam of a cut: a value of a step reads its recurrence a
    step back, so no kernel of its own can compute it ahead of the steps, and a value that reads a recurrence runs
    after its steps. Kept, the kernel computes the value once into a buffer of its own and every reader loads it
    (:func:`kept_kernel`). Offered where that kernel is one the lift holds, with a type for the buffer, and one block
    owns each cell of the buffer with every reader of it."""
    if tile.loop is None or not tile.own_buffers:
        return ()
    body = tile.loop.body
    carried = recurrences(body)
    stepped = [stmt.target for stmt in body.iter() if isinstance(stmt, Call) and stmt.recur is not None]
    reading = [target for target in definitions(body) if target not in carried and target.seed is None and recurrences(target.body)]
    targets = list(dict.fromkeys((*stepped, *reading)))
    return tuple(seam for seam in _spelled(tile, targets) if _keeps(tile, seam.target))


def kept_kernel(tile: TileOp, kept: dict[Subroutine, str]) -> tuple[LoopOp, tuple[Tensor, ...]]:
    """The Loop kernel of ``tile`` with each value of ``kept`` kept in its buffer, and those buffers. A value of a
    step is stored once a step, at the head of the loop that is the step of its recurrence; any other value is
    stored once over its cells ahead of what reads it, in the order the values call each other. Every call of a kept
    value, one in a recurrence's step too, loads its buffer (``cut_subroutines``); the rest of the kernel is written
    out. A buffer is laid out as the kernel walks it. The kernel stores and loads it: an output no other kernel
    reads."""
    body = tile.loop.body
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
    reading = written_out(Body((*ahead, *rest)))
    calls = recurrence_calls(reading)
    if stepped := [found.name for found in calls if set(kept.values()) & set(found.buffers) and read_at_one_cell(found, calls[found])]:
        # Its step would run where a kept value reads it, inside the store of the buffer the step loads.
        raise ValueError(f"the recurrence {stepped[0]!r} runs its step where a kept value is stored")
    outputs = {**tile.loop.outputs, **{tensor.name: tensor for tensor in tensors}}
    return replace(tile.loop, body=reading, outputs=outputs), tuple(tensors)


def _keeps(tile: TileOp, target: Subroutine) -> bool:
    """Whether ``tile``'s kernel can keep the value ``target`` (:func:`kept_seams`): the kept kernel runs its steps
    as ``tile``'s does, with a grid, and one block owns every cell of the kept buffer with its readers."""
    try:
        loop, (tensor,) = kept_kernel(tile, {target: f"{tile.name}__kept"})
        kept = lift_kernel(loop)
    except (ValueError, NotSupported):
        return False
    return kept.carries == tile.carries and not one_block(kept) and owned_by_a_block(kept, tensor.name)


def owned_by_a_block(tile: TileOp, buffer: str) -> bool:
    """Whether one block of ``tile`` owns each cell of ``buffer``, which it stores, and every reader of that cell:
    the store names every grid axis of more than one cell as a coordinate of its own, and every load reads those
    coordinates at the same axes. A cell another block read would need a launch of its own ahead of the readers."""
    grid = {axis.name for axis in tile.place.free if axis.extent != 1}
    stores = [spec.write for spec in tile.output_specs if spec.write.output == buffer]
    loads = [load for load in loaded_buffers(tile.op) if load.input == buffer]
    for store in stores:
        places = {index.name: at for at, index in enumerate(store.index) if isinstance(index, Var) and index.name in grid}
        if set(places) != grid or any(load.index[at] != Var(name) for load in loads for name, at in places.items()):
            return False
    return bool(stores)


def _folds(target: Subroutine) -> bool:
    """Whether ``target`` is a reduction or calls one, at any depth: a one-row kernel's statistic has no parameter."""
    bodies = (target.body, *(called.body for called in definitions(target.body)))
    return any(isinstance(stmt, Accum) for stmts in bodies for stmt in stmts.iter())


def _listed(tile: TileOp) -> dict[str, int]:
    """The role each buffer fills in the kernel's exact identity (:meth:`Op.canonical_buffers`). Two subroutines of
    one content differ by the buffers they read, and two output regions by the buffers they store: each is numbered
    by this, so one seam name means one cut on every kernel of that identity, whatever its buffers are called and
    whatever order the body stores them in."""
    return {name: at for at, name in enumerate(tile.canonical_buffers())}


def region_seams(tile: TileOp, cut: tuple = ()) -> tuple[Seam, ...]:
    """The output regions of ``tile``'s kernel once the subroutines ``cut`` are stored, or none where it has one: the
    outputs whose stores compute nothing in common with the other stores, each group a seam. ``store.<n>`` is the
    region of the kernel's ``n``-th output. A value two stores call keeps them in one region until a cut of the same
    decision stores it; then each reads the workspace and they part."""
    body = outlined(tile)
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
    dependency order: the seam a bare ``PLACE=cut`` names. A recurrence's seed is as far as its recurrence: no call
    names it, and the recurrence starts from it."""
    depth: dict[Subroutine, int] = {}
    frontier, level = [outlined(tile)], 1
    while frontier:
        called = [call.target for stmts in frontier for call in stmts.iter_of_type(Call)]
        found = [target for target in (*called, *(target.seed for target in called if target.seed is not None)) if target not in depth]
        depth.update((target, level) for target in found)
        frontier, level = [target.body for target in dict.fromkeys(found)], level + 1
    stored = [seam for seam in seams if seam.target is not None]
    return min(stored, key=lambda seam: depth[seam.target], default=None)


def _ahead_of_a_sweep(body: Body) -> set[Subroutine]:
    """The subroutines of ``body`` some statement reads under more loops than the call names coordinates: a value
    computed once ahead of a sweep that does not move it, like a row's statistic. The call itself stands where
    placement holds it, ahead of the sweep; its reader is what stands inside."""
    found: set[Subroutine] = set()
    for stmts, bound in ((body, ()), *((target.body, target.axes) for target in definitions(body))):
        called = {call.name: call for call in stmts.iter_of_type(Call)}

        def walk(scope: Body, around: tuple[str, ...], called=called) -> None:
            for stmt in scope:
                inner = (*around, stmt.axis.name) if isinstance(stmt, Loop) else around
                for nested in stmt.nested():
                    walk(nested, inner)
                if stmt.nested():
                    continue
                for name in Body((stmt,)).ssa_uses:
                    if (call := called.get(name)) is not None:
                        named = {name for arg in call.args for name in arg.free_vars()}
                        if len(set(around)) > len(named):
                            found.add(call.target)

        walk(stmts, tuple(axis.name for axis in bound))
    return found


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


def kernel_seams(tile: TileOp) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Every seam of ``tile``'s kernel with the values its ``PLACE`` key takes, the one list of them: each seam a cut
    takes (:func:`cuttable_seams`, an output region among them), ``fuse`` or ``cut``; each value the kernel can keep
    (:func:`kept_seams`), ``fuse`` or ``keep``; each subroutine and output region a cut may join
    (:func:`join_pairs`), ``fuse`` or ``cut``. A decision of several seams is a set of these keys, no key of its own."""
    seams = cuttable_seams(tile)
    return (
        *((seam.spelling, ("fuse", "cut")) for seam in seams),
        *((seam.spelling, ("fuse", "keep")) for seam in kept_seams(tile)),
        *((joined_spelling(producer, region), ("fuse", "cut")) for producer, region in join_pairs(tile, seams)),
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
    reduction at the type of what it folds, and a select at the promotion of its branches, as an addition's operands
    (:func:`~emmy.compiler.ir.expression.promoted_dtype`), where the lift requires them to agree: a zero-padded read
    selects between a 16-bit load and an f32 zero. A recurrence's state is a select of its seed and what its step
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
    seeded = value_dtype(target.seed, inputs, known)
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
                env[stmt.name] = _promoted(*(env.get(branch.value) for branch in stmt.branches))
            for nested in stmt.nested():
                walk(nested)

    walk(target.body)
    return env.get(target.result)


def workspace_dtype(target: Subroutine, inputs, known: dict, state=None):
    """The dtype a workspace holds ``target``'s value at. A reduction's carrier is f32 until lowering decides it,
    whatever it folds. Any other value is stored at the type it is computed at (:func:`value_dtype`): a reduction its
    reader rounds is the rounded value, so the conversion happens once in the piece, and a 16-bit workspace is one a
    warp atom's copy transports can stage."""
    if isinstance(target.body.definitions[target.result], Accum):
        return F32
    return value_dtype(target, inputs, known, state)


def stored_as(tile: TileOp, seams) -> dict[Seam, tuple[str, tuple]]:
    """What the workspace of each subroutine among ``seams`` holds: its dtype, and the extents it is stored over."""
    known: dict[Subroutine, object] = {}
    return {
        seam: (str(workspace_dtype(seam.target, tile.inputs, known)), tuple(axis.extent for axis in seam.target.axes))
        for seam in seams
        if seam.target is not None
    }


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


def _splice_pieces(fragment: Graph, members: set[str], workspaces: tuple[str, ...], parent: TileOp) -> None:
    """Replace the piece nodes ``members`` with one piece: fusion's join of them (``_region.join``). The pieces of a
    cut are joined, not written as one body: the join lays two members over one range into one nest, where their
    statements side by side are two nests and a kernel built around one of them."""
    # Re-cut pieces retain the parent's input ABI, independent of sibling traversal order.
    joined = join(fragment, members, inputs=(*workspaces, *parent.inputs))
    if joined is None:
        raise ValueError(f"fusion cannot splice cut pieces: {sorted(members)}")
    replacement, renamed = joined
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


def _stored_pieces(root: Node, body: Body, workspaces: dict[Subroutine, str], stored: dict, buffer, *, units=(), last=frozenset()):
    """The start of every cut of ``root``'s kernel ``body``: a fragment with the kernel's inputs (``buffer`` gives
    each its tensor) and one piece per subroutine of ``workspaces``, storing its value at the type ``stored`` gives
    it; beside the rest of ``body``, which reads the workspaces, and the workspaces' tensors.

    A workspace is laid out as the kernel that reads it walks it (:func:`workspace_orders`), whatever the order of the
    subroutine's own parameters. A recurrence of ``last`` keeps its last step alone, so its workspace has no step.
    A piece that reads another's workspace follows the node that writes it."""
    if untyped := [target.name for target, dtype in stored.items() if dtype is None]:
        raise ValueError(
            f"the kernel {root.id!r} holds {untyped}, cut into kernels of their own, and no type says what their workspaces hold"
        )
    orders = workspace_orders(body, tuple(workspaces), units)
    pieces, rest = cut_subroutines(body, workspaces, orders, last=last)
    tensors = {}
    for target, workspace in workspaces.items():
        layout = (position for position in orders.get(target, range(len(target.axes))) if position != 0 or target not in last)
        shape = tuple(Dim(1) if position is None else target.axes[position].extent for position in layout)
        tensors[workspace] = Tensor(name=workspace, shape=shape or (Dim(1),), dtype=stored[target])
    fragment = input_fragment(root, buffer)
    # Each piece forms a kernel like any other, which says for itself what stays a subroutine in it. Each is formed
    # once: forming a kernel normalizes its body, the cost of a cut of a large kernel.
    pending = {workspace: LoopOp(body=piece) for workspace, piece in pieces.items()}
    while pending:
        ready = {workspace: piece for workspace, piece in pending.items() if not set(_reads(piece, pending)) - {workspace}}
        assert ready, "cut pieces read each other's workspaces in a cycle"
        for workspace, piece in ready.items():
            inputs = [*_reads(piece, tensors), *_reads(piece, root.inputs)]
            fragment.add_node(op=piece, inputs=inputs, outputs=(tensors[workspace],), node_id=workspace)
            del pending[workspace]
    return fragment, rest, tensors


def realize(root: Node, seams, *, joins: tuple = ()) -> Graph:
    """The fragment that replaces ``root``'s kernel cut at ``seams``: one piece per subroutine, storing its
    workspace, one per output region, storing the kernel's own outputs, and the piece that keeps the rest. Several
    seams are one composed decision. ``joins`` pairs a subroutine with an output region, both among ``seams``: their
    two pieces are spliced into one.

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
    known: dict[Subroutine, object] = {}
    # A state is stored at its own type, never at f32 for being a state: an integer count in a float workspace is
    # wrong past what the float holds exactly.
    stored = {target: (workspace_dtype if target.seed is None else value_dtype)(target, tile.inputs, known) for target in workspaces}
    # A recurrence every reader reads at its last step keeps that step alone: each step stores over the one before.
    steps = _steps_read(body)
    last = frozenset(
        target
        for target in workspaces
        if target.seed is not None
        and (extent := target.axes[0].extent).is_static
        and steps.get(target) == {Literal(int(extent.as_static()) - 1, "int")}
    )
    fragment, rest, tensors = _stored_pieces(root, body, workspaces, stored, tile.inputs.__getitem__, units=units, last=last)

    # A port of the kernel's own buffers is no piece's to inherit: a piece that holds such a buffer takes a port of
    # its own below, once it is lifted.
    renamed = output_map(root)
    taken = [name for seam in owning for name in seam.outputs]
    kept = tuple(name for name in renamed if name not in taken)
    for outputs in (*(seam.outputs for seam in owning), kept):
        if not outputs:
            continue  # a composed decision may hand every output away: no piece keeps the rest
        _add_kernel(fragment, root, LoopOp(body=storing(rest, outputs) if owning else rest), outputs, renamed, tuple(tensors))

    _fuse_sibling_producers(fragment, tuple(tensors), tile)
    for producer, region in joins:
        if (node := fragment.producer(workspaces[producer.target])) is None:
            continue  # nothing read the workspace and its piece was dropped: the region's piece stands alone
        _splice_pieces(fragment, {node.id, fragment.producer(renamed[region.outputs[0]]).id}, tuple(tensors), tile)

    _lift_pieces(fragment, tile)
    # A piece that would run a recurrence in one block gets a grid as the lift gives one to any kernel.
    for node in [node for node in fragment.nodes.values() if isinstance(node.op, TileOp)]:
        node.op = node.op.with_io(fragment, node)
        if one_block(node.op) and (parted := gridded(node)) is not None:
            fragment.splice(parted, consumed={node.id}, output=output_map(node))
    return fragment


def _lift_pieces(fragment: Graph, tile: TileOp, **decided) -> None:
    """Lift every Loop kernel of ``fragment``, the pieces that replace ``tile``'s kernel: each a new kernel, with the
    parent's split receipt and ``decided`` of its own decisions taken."""
    for node in fragment.nodes.values():
        if isinstance(node.op, LoopOp):
            loop = node.op.with_io(fragment, node)
            lifted = lift_kernel(loop)
            node.op = replace(
                lifted,
                op=rewrite_twisted(lifted.op, lifted.axes),
                loop=loop,
                split_consumed=tile.split_taken,
                knobs=consume_kernel_row(lifted.knobs),
                **decided,
            )
            node.hints.set(PIECE, True)
            # A piece that keeps a state owns the state's port, laid out as the piece stores the state.
            node.outputs = (*node.outputs, *state_ports(lifted, piece_prefix(node.id, tile), [tensor.name for tensor in node.outputs]))


def _add_kernel(fragment: Graph, root: Node, piece: LoopOp, outputs, renamed: dict[str, str], workspaces=(), own=()) -> None:
    """Add to ``fragment`` the kernel ``piece`` that stores ``outputs`` of ``root``'s buffers, under their temporary
    names ``renamed``, with the buffers ``own`` it alone stores and loads. It reads the ``workspaces`` and the inputs
    of ``root`` its body loads."""
    by_name = dict(zip(root.buffer_names(), root.outputs, strict=True))
    ordered = tuple(name for name in root.buffer_names() if name in outputs)
    ports = tuple(replace(by_name[name], name=name if index == 0 else renamed[name]) for index, name in enumerate(ordered))
    # A buffer an output is stored over is an edge the body never loads; it stays an input.
    inputs = [*_reads(piece, workspaces), *_reads(piece, root.inputs)]
    inputs += [port.alias for port in ports if port.alias in root.inputs and port.alias not in inputs]
    op = piece.rename_buffers({name: renamed[name] for name in ordered})
    fragment.add_node(op=op, inputs=inputs, outputs=(*ports, *own), node_id=renamed[ordered[0]])
    fragment.outputs.extend(renamed[name] for name in ordered)


def realize_kept(root: Node, seams) -> Graph:
    """The fragment that replaces ``root``'s kernel with the one kernel that keeps the values at ``seams``
    (:func:`kept_kernel`). It is a new kernel, like a piece of a cut. Its placement is decided: a further cut of a
    kernel that loads what it stores is not offered."""
    tile: TileOp = root.op
    loop, tensors = kept_kernel(tile, {seam.target: f"{root.id}__kept_{seam_token(tile, seam.spelling)}" for seam in seams})
    renamed = output_map(root)
    fragment = input_fragment(root, tile.inputs.__getitem__)
    # A state's port is its kernel's own buffer: the kept kernel takes its own, once it is lifted.
    _add_kernel(fragment, root, LoopOp(body=loop.body), tuple(tile.loop.outputs), renamed, own=tensors)
    _lift_pieces(fragment, tile, placement_decided=True)
    return fragment


def _steps_read(body: Body) -> dict[Subroutine, set]:
    """The steps each recurrence ``body`` reaches is read at: by ``body`` and by every subroutine it reaches, the
    steps and the seeds of the recurrences among them. A read a recurrence makes of itself, a step back, is none."""
    steps: dict[Subroutine, set] = {}
    seeds = (target.seed for target in recurrences(body))
    for stmts in (body, *(target.body for target in (*definitions(body), *seeds))):
        for stmt in stmts.iter():
            if isinstance(stmt, Call) and stmt.target.seed is not None:
                steps.setdefault(stmt.target, set()).add(stmt.args[0])
    return steps
