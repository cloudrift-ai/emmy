"""Cut the recurrences a kernel cannot run step by step: each into the kernel of its own steps.

A Tile kernel's term is one step: it runs under one outermost loop over the steps of its states, and reads each
state's seed, a buffer or a number. A Loop kernel may hold more than that. A recurrence inside the step of another
(the roll writes one where a recurrence's step holds a recurrence, with the outer step among the inner one's cells),
one a reader calls at a step of its choice, a seed a producer computes: fusion merges every kernel a stored edge
joins, recurrences among them. What the kernel does not run step by step is cut out here, the way ``030_cut`` cuts
any subroutine (``cut_subroutines``):

- a recurrence the kernel does not call at one step of its own (``in_steps``) is cut into the kernel of its steps,
  which stores every one, or the last alone where nothing reads another; the rest reads them back, and reads the
  seed before the first step. A running sum the kernel calls only at its steps is no such recurrence: it is an
  ordered reduction (``running_sums``). One the kernel cannot read so, a step storing a value of it that reads a
  buffer, is cut like any other, into the kernel that keeps the sum alone;
- a seed that is neither a buffer nor a number is cut into a kernel that stores it over its cells, which the
  recurrence's kernel starts from;
- a kernel left with recurrences that run under no single outermost loop has every one of them cut.

A piece's step holds what it reads of the kernel's other values in place, as fusion wrote it. Which of those are
stored, and which kernels the pieces are cut into further, is the cut's choice (``030_cut``).

The rule runs until it cuts nothing. A kernel it leaves is formed again, and a chain that started from the state of
the recurrence just cut starts from a buffer there: the normal form rolls it, and the kernel holds a recurrence it
did not hold before.
"""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Graph, Node
from emmy.compiler.ir.expression import Literal
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import cut_subroutines, fed, in_steps, recurrences
from emmy.compiler.ir.stmt import Assign, Body, Call, Let, Load, Subroutine, written_out
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.tile._fromloop import NotOneSerialAxis, peeled_steps, running_sum, running_sums
from emmy.compiler.pipeline.passes.tile._split import input_fragment
from emmy.compiler.pipeline.passes.tile._subroutine import value_dtype
from emmy.compiler.tensor import Tensor

PATTERN = [Pattern("root", LoopOp)]
FIXPOINT = True

#: The temporary the outer kernel's buffers travel under while the fragment is spliced in.
_OUTER = "__outer"


def rewrite(match: Match, root: Node) -> Graph:
    op: LoopOp = root.op
    if not recurrences(op.body):
        raise RuleSkipped("the kernel holds no recurrence")
    # Read as the lift reads it, every other subroutine computed where it is read: a reduction over a state is
    # then a loop of the kernel that calls the recurrence, and how the kernel reads each one is in its statements.
    body = written_out(op.body)
    found = recurrences(body)
    # What the kernel runs itself: a recurrence it runs step by step, and a running sum no other recurrence reads,
    # where the kernel reads it as an ordered reduction.
    kept = {target for target in in_steps(body) if not running_sum(target)} | (running_sums(body)[1] - fed(found))
    cut = [target for target in found if target not in kept]
    seeds = {target.seed for target in found if not _read(target.seed)}
    if not cut and not seeds:
        try:
            peeled_steps(body)
        except NotOneSerialAxis:
            cut = list(found)
        else:
            raise RuleSkipped("the kernel runs its recurrences step by step") from None
    workspaces: dict[Subroutine, str] = {}
    for target in found:
        if target.seed in seeds:
            workspaces.setdefault(target.seed, f"{root.id}__{target.name}__seed")
        if target in cut:
            workspaces[target] = f"{root.id}__{target.name}"
    # A recurrence every reader reads at its last step keeps that step alone: each step stores over the one before.
    steps = _steps_read(body, found)
    last = frozenset(
        target
        for target in cut
        if (extent := target.axes[0].extent).is_static and steps[target] == {Literal(int(extent.as_static()) - 1, "int")}
    )
    stored = _stored_types(root, match.graph.buffer, tuple(workspaces))
    pieces, rest = cut_subroutines(body, workspaces, last=last)
    fragment = input_fragment(root, match.graph.buffer)
    for target, workspace in workspaces.items():
        piece = LoopOp(body=pieces[workspace])
        if piece.body == body.rename_buffers({root.outputs[0].name: workspace}):
            raise ValueError(f"the kernel of the recurrence {target.name!r} does not run its steps under one outermost loop")
        tensor = Tensor(workspace, tuple(axis.extent for axis in target.axes[target in last :]) or (1,), stored[target])
        reads = [name for name in (*root.inputs, *workspaces.values()) if name in piece.inputs]
        fragment.add_node(replace(piece, outputs={workspace: tensor}), reads, outputs=(tensor,), node_id=workspace)
    names = {tensor.name: f"{tensor.name}{_OUTER}" for tensor in root.outputs}
    outer = LoopOp(body=rest)
    reads = [name for name in (*root.inputs, *workspaces.values()) if name in outer.inputs]
    kept = (root.outputs[0], *(replace(tensor, name=names[tensor.name]) for tensor in root.outputs[1:]))
    fragment.add_node(replace(outer, body=outer.body.rename_buffers(names), outputs={}), reads, outputs=kept, node_id=names[kept[0].name])
    fragment.outputs = list(names.values())
    match.output = names
    return fragment


def _stored_types(root: Node, buffer, cut: tuple[Subroutine, ...]) -> dict[Subroutine, object]:
    """The type the workspace of each of ``cut`` holds: the type its value is computed at (``value_dtype``), a
    state's the promotion of its seed and its step. A state is stored at its own type, never at f32 for being a
    state: an integer count in a float workspace is wrong past what the float holds exactly. One with no type to
    read has no workspace to be stored in, and the kernel is refused by name."""
    inputs = {name: buffer(name) for name in root.inputs}
    known: dict[Subroutine, object] = {}
    stored = {target: value_dtype(target, inputs, known) for target in cut}
    untyped = [target.name for target, dtype in stored.items() if dtype is None]
    if untyped:
        raise ValueError(
            f"the kernel {root.id!r} holds {untyped}, cut into kernels of their own, and no type says what their workspaces hold"
        )
    return stored


def _steps_read(body: Body, found: tuple[Subroutine, ...]) -> dict[Subroutine, set]:
    """The steps each recurrence of ``found`` is read at: by ``body``, and by the steps and seeds of the others."""
    steps: dict[Subroutine, set] = {target: set() for target in found}
    for stmts in (body, *(each for target in found for each in (target.body, target.seed.body))):
        for stmt in stmts.iter():
            if isinstance(stmt, Call) and stmt.target in steps:
                steps[stmt.target].add(stmt.args[0])
    return steps


def _read(seed: Subroutine) -> bool:
    """Whether ``seed`` is a buffer or a number: one load or one constant."""
    return len(seed.body) == 1 and isinstance(seed.body[0], (Load, Let, Assign))
