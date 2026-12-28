"""What a kernel's step does with each cell of a state it carries.

A carried state is stored at the step and its cells, and the step reads it one step back. Every reader that keeps a
state somewhere (register fragments, shared memory) needs to know which of its cells one block can own, which the
step folds over, and which is the row of the matrix a product reads the state as. That is read here, off the step,
and never off where a cell stands in the state's store: the order of a store's coordinates is a layout, and a layout
follows the kernel that reads the value.
"""

from __future__ import annotations

from collections.abc import Collection
from functools import reduce
from typing import NamedTuple

from emmy.compiler.ir.expression import BinaryExpression, IntegerPolyhedron, Literal, TernaryExpression, Var
from emmy.compiler.ir.stmt import Accum, Assign, Body, Load, Loop, Select, Write
from emmy.compiler.ir.tile.path import sites


class Cells(NamedTuple):
    """The cells of a carried state, each by what the step does with it, in the order of the state's store."""

    #: The cells the step repeats over: it reads the state at each one's own coordinate, and so does every operand
    #: of a product of the state. One block can own one position of each.
    batch: tuple[str, ...]
    #: The cells the step mixes: it reads the state at another coordinate there (a product folds over the cell, a
    #: walk reads another row).
    mixed: tuple[str, ...]
    #: The cells a product takes from the state alone: its other operand does not read them, so the product is the
    #: state's matrix against that operand's, with these its rows.
    rows: tuple[str, ...]


def conjuncts(expression) -> frozenset:
    return (
        conjuncts(expression.left) | conjuncts(expression.right)
        if isinstance(expression, BinaryExpression) and expression.op == "&&"
        else frozenset((expression,))
    )


def _says(path, axes):
    """What the tests of ``path`` say of a condition: that it holds wherever they do, that it fails there, or ``None``.
    It holds where each conjunct of it stands in the path, or is implied by the integer polyhedron of the path's tests
    over ``axes``, however either is spelled, and fails where the path or the polyhedron says one conjunct does."""
    tests = sorted(path, key=str)
    held = IntegerPolyhedron.of(reduce(lambda joined, test: BinaryExpression("&&", joined, test), tests), axes)[0] if tests else None

    def says(condition):
        parts = conjuncts(condition)
        if all(part in path or (held is not None and held.implies(part)) for part in parts):
            return True
        fails = _failed(condition) in path or (held is not None and any(held.refutes(part) for part in parts))
        return False if fails else None

    return says


def _failed(condition):
    """That ``condition`` does not hold, as a test of a path."""
    return BinaryExpression("==", condition, Literal(0, "int"))


def own_cells(body: Body, store: Write, states: Collection[str]) -> tuple[str, ...]:
    """The cells of the state stored at ``store`` that every live read of it in ``body`` addresses at the cell's own
    coordinate, in the order of the store: the positions of the state that never read one another.

    Coordinate selects can clamp a discarded branch to another position. Each use contributes its predicate
    separately; a cell is the state's own only when every consuming path proves it. A body that reads another state
    of ``states`` has none."""
    demand: dict[str, set] = {}

    def need(name, predicates):
        demand.setdefault(name, set()).update(predicates)

    for stmt in reversed(tuple(body.iter())):
        wanted = demand.get(getattr(stmt, "name", ""), {frozenset()})
        if isinstance(stmt, Select):
            remaining = wanted
            for i, branch in enumerate(stmt.branches):
                if i == len(stmt.branches) - 1:
                    need(branch.value, remaining)
                else:
                    need(branch.value, {path | conjuncts(branch.select) for path in remaining})
                    remaining = {path | {_failed(branch.select)} for path in remaining}
        elif isinstance(stmt, (Assign, Accum)):
            for name in stmt.deps():
                if name != stmt.name:
                    need(name, wanted)
        elif isinstance(stmt, Write):
            need(stmt.value, {frozenset()})
    axes = {stmt.axis.name for stmt in body.iter() if isinstance(stmt, Loop)}
    reads = tuple(stmt for stmt in body.iter() if isinstance(stmt, Load) and stmt.input in states)
    if any(read.input != store.output for read in reads):
        return ()
    owned = []
    for dim, cell in enumerate(store.index[1:]):
        if not isinstance(cell, Var):
            continue

        def at_its_own(read, cell=cell, dim=dim) -> bool:
            for path in demand.get(read.name, {frozenset()}):
                says = _says(path, axes)
                value = read.index[1 + dim]
                while isinstance(value, TernaryExpression) and (said := says(value.cond)) is not None:
                    value = value.if_true if said else value.if_false
                # Another spelling of the cell is the cell where the path says so: a load of row ``t`` under ``row == t``.
                if value != cell and says(BinaryExpression("==", value, cell)) is not True:
                    return False
            return True

        if all(at_its_own(read) for read in reads):
            owned.append(cell.name)
    return tuple(owned)


def state_cells(term, body: Body, store: Write, states: Collection[str]) -> Cells:
    """The cells of the state stored at ``store`` by what the step does with each: ``body`` is the step's statements
    (the kernel's storing body, or the loop of its steps), ``term`` the same step as a Fold tree."""
    named = tuple(cell.name for cell in store.index[1:] if isinstance(cell, Var))
    own = set(own_cells(body, store, states))

    def reads_state(edge) -> bool:
        return any(load.input == store.output for load in _loads(edge))

    rows: set[str] = set()
    for site in sites(term):
        node = site.node
        if node.axis is None or len(node.operands) != 2:
            continue
        for side, other in (node.operands, node.operands[::-1]):
            if reads_state(side) and not reads_state(other):
                rows |= own & set(side.free_axes) - set(other.free_axes)
    return Cells(
        batch=tuple(name for name in named if name in own and name not in rows),
        mixed=tuple(name for name in named if name not in own),
        rows=tuple(name for name in named if name in rows),
    )


def _loads(term):
    """Every ``Load`` the stored tree reads: each lift body's loads, through the operand edges."""
    yield from term.lift.body.loads
    for edge in term.operands:
        yield from _loads(edge)
