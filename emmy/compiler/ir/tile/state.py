"""What a kernel's step does with each cell of a state it carries.

A carried state is stored at the step and its cells, and the step reads it one step back. Every reader that keeps a
state somewhere (register fragments, shared memory) needs to know which of its cells one block can own, which the
step folds over, and which is the row of the matrix a product reads the state as. That is read here, off the step,
and never off where a cell stands in the state's store: the order of a store's coordinates is a layout, and a layout
follows the kernel that reads the value.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import NamedTuple

from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.stmt import Body, Write, read_where_used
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


def own_cells(body: Body, store: Write, states: Collection[str]) -> tuple[str, ...]:
    """The cells of the state stored at ``store`` that every live read of it in ``body`` addresses at the cell's own
    coordinate, in the order of the store: the positions of the state that never read one another.

    A coordinate select can clamp a discarded branch to another position, so each read is taken where a use of it takes
    it (``read_where_used``). A body that reads another state of ``states`` has none."""
    reads = [load for load in read_where_used(body).loads if load.input in states]
    if any(read.input != store.output for read in reads):
        return ()
    cells = enumerate(store.index[1:], start=1)
    return tuple(cell.name for at, cell in cells if isinstance(cell, Var) and all(read.index[at] == cell for read in reads))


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
