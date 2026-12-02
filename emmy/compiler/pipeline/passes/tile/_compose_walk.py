"""PROTOTYPE: the steps of a walk composed as maps on the rows they write.

A kernel that carries a matrix and defines one row of it a step from the rows above is a chain of affine maps, one a
step: ``row r <- start[r] + matrix[r] . state``. Maps compose, so the chain need not run in order: the rows split
into parts, every part's map is found by walking the part alone, and neighbour parts are then composed pairwise.
The serial chain shrinks from the rows of the matrix to the rows of a part.

What makes this cheaper than the composition of dense maps is read from the step itself, and nothing else is:

- **Where a map is not the identity.** A step writes one row, so a part's map differs from the identity on the rows
  the part wrote: its matrix is kept as those rows over the rows before the part, and composing two parts is one
  product of a part's rows with the part above.
- **Which cells a step writes.** A step that writes the cells left of its row's diagonal leaves the others at the
  seed, so the product of a level walks only the columns that hold a value.
- **Which values are one value.** Where a step starts a row from the very coefficients it multiplies the rows above
  by, a part's matrix and what its rows start from are the same numbers, and one buffer holds both.

:func:`walks` is the reading and :func:`composed` writes the kernels: one that walks every part at once, then one a
level. The one decision is ``leaf``, the rows a part walks; it is the ``g<parts>k<levels>`` of the carried state's
split, with every level taken.

The walk is read in the form a traced row loop takes in the normal form: one select, and the coefficients read
from the seed, since the row a step is about to define still holds it. Its state is seeded from a buffer, and it
leaves its first and last rows to the kernels beside it: the composition starts from the seed wherever no step
writes.

What the prototype does not do: it is no arm of the split fork yet (``leaf`` is an argument), and it composes every
level, so it never carries a state across the parts that are left. A state seeded from a buffer composes at one row
a part alone.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.expression import BinaryExpression, Expression, Literal, Var
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Accum, Assign, Body, Carry, Load, Loop, Select, SelectBranch, Statement, Write, parse_body


def walk_body(batch: int, rows: int, source: str = "a", out: str = "out", start: str | None = None, whole: bool = False) -> Body:
    """A forward substitution over ``rows`` rows as one kernel that carries its state: the form a traced row loop
    should roll into, with the coefficients read from the input and the sum over the rows that hold a value. A row
    starts from its own coefficients, or from ``start`` where that names another buffer. A step writes the cells
    left of its row's diagonal, or (``whole``) its whole row."""
    summed, written = ("0..s + 1", "i == s + 1") if whole else ("j + 1..s + 1", "i == s + 1 && j < s + 1")
    return parse_body(f"""
for s in 0..{rows - 1}:
  for b in 0..{batch}:
    for i in 0..{rows}:
      for j in 0..{rows}:
        for k in {summed} of {rows}:
          c = load {source}[b, s + 1, k]
          x = load state[s - 1, b, k, j]
          p = c * x
          acc <- add(acc, p) over k
        own = load {start or source}[b, s + 1, j]
        new = acc + own
        old = load state[s - 1, b, i, j]
        v = select:
          new when {written}
          old when true
        state[s, b, i, j] <- v seed 0.0
        {out}[b, i, j] = v
""")


def walk_graph(batch: int, rows: int, start: str | None = None, whole: bool = False) -> Graph:
    """The graph of :func:`walk_body`: its inputs and the one kernel."""
    graph = Graph()
    names = ["a", *([start] if start else [])]
    for name in names:
        graph.add_node(InputOp(), [], Tensor(name, (batch, rows, rows), F32), node_id=name)
    op = LoopOp(body=walk_body(batch, rows, start=start, whole=whole))
    out = Tensor("out", (batch, rows, rows), F32)
    graph.add_node(replace(op, outputs={"out": out}), list(op.inputs), outputs=(out,), node_id="out")
    graph.inputs, graph.outputs = names, ["out"]
    return graph


# --- reading a walk ---------------------------------------------------------------------------------------------


def _int(value: int) -> Literal:
    return Literal(value, "int")


def _chain(expression: Expression, op: str) -> list[Expression]:
    if isinstance(expression, BinaryExpression) and expression.op == op:
        return [*_chain(expression.left, op), *_chain(expression.right, op)]
    return [expression]


def _past(expression: Expression, name: str) -> int | None:
    """How far ``expression`` is past the coordinate ``name``: ``c`` of ``name + c``."""
    if expression == Var(name):
        return 0
    if isinstance(expression, BinaryExpression) and expression.op in "+-":
        left, right = expression.left, expression.right
        if left == Var(name) and isinstance(right, Literal):
            return int(right.value) if expression.op == "+" else -int(right.value)
        if expression.op == "+" and right == Var(name) and isinstance(left, Literal):
            return int(left.value)
    return None


def _defines(stmt: Statement) -> tuple[str, ...]:
    """The names ``stmt`` gives its scope: a reduce loop gives what it folds."""
    if isinstance(stmt, Loop):
        return tuple(inner.name for inner in stmt.body if isinstance(inner, Accum))
    return tuple(stmt.defines())


def _reads(stmt: Statement) -> tuple[str, ...]:
    if isinstance(stmt, Loop):
        return tuple(name for inner in stmt.body for name in _reads(inner))
    return (*stmt.deps(), *(stmt.values if isinstance(stmt, Carry | Write) else ()))


def _cone(scope, names) -> list[Statement]:
    """The statements of ``scope`` that ``names`` are computed from, in the scope's order."""
    by_name = {name: stmt for stmt in scope for name in _defines(stmt)}
    wanted: list[Statement] = []
    pending = list(names)
    while pending:
        stmt = by_name.get(pending.pop())
        if stmt is not None and not any(stmt is seen for seen in wanted):
            wanted.append(stmt)
            pending.extend(_reads(stmt))
    return [stmt for stmt in scope if any(stmt is seen for seen in wanted)]


@dataclass(frozen=True)
class Sum:
    """The part of a step that is linear in the state: ``coefficient * state[row]`` summed over the rows above."""

    loop: Loop
    state: Load
    coefficient: Load
    accum: Accum


@dataclass(frozen=True)
class Walk:
    """A carried state read as a chain of affine maps: step ``s`` defines row ``s + first`` of it as what the row
    starts from (``offset``) plus ``total`` over the rows above, at the cells ``conditions`` say, and keeps the
    rest of the state as it stands."""

    loop: Loop
    nest: tuple[Loop, ...]
    scope: tuple[Statement, ...]
    carry: Carry
    row: str
    first: int
    conditions: tuple[Expression, ...]
    total: Sum
    offset: tuple[str, ...]
    writes: tuple[Write, ...]

    @property
    def step(self) -> str:
        return self.loop.axis.name

    def extent(self, name: str) -> int:
        return next(loop.axis.extent.as_static() for loop in self.nest if loop.axis.name == name)


def _sum(loop: Loop, state: str, step: str) -> Sum | None:
    stmts = list(loop.body)
    loads = [stmt for stmt in stmts if isinstance(stmt, Load)]
    read = [load for load in loads if load.input == state]
    rest = [load for load in loads if load.input != state]
    accums = [stmt for stmt in stmts if isinstance(stmt, Accum)]
    products = [stmt for stmt in stmts if isinstance(stmt, Assign)]
    if not (len(read) == len(rest) == len(accums) == len(products) == 1 and len(stmts) == 4 and loop.is_reduce):
        return None
    (accum,), (product,) = accums, products
    value = product.value
    if accum.op.name != "add" or accum.value != Var(product.name) or not isinstance(value, BinaryExpression) or value.op != "*":
        return None
    if {value.left.name, value.right.name} != {read[0].name, rest[0].name} or _past(read[0].index[0], step) != -1:
        return None
    return Sum(loop, read[0], rest[0], accum)


def walks(loop: Statement) -> list[Walk]:
    """The states ``loop`` carries whose step is an affine map on one row: the next value is a choice between the
    row's new cells and the state as it stands, and a new cell is a sum of terms, one of them linear in the rows
    above."""
    if not isinstance(loop, Loop) or not loop.carries:
        return []
    step, nest, body = loop.axis.name, [], list(loop.body)
    while len(body) == 1 and isinstance(body[0], Loop) and not body[0].is_reduce:
        nest.append(body[0])
        body = list(body[0].body)
    scope = tuple(body)
    by_name = {name: stmt for stmt in scope for name in _defines(stmt)}
    states = set(loop.carries)
    found = []
    for carry in scope:
        if not isinstance(carry, Carry) or carry.index[0] != Var(step) or not all(isinstance(cell, Var) for cell in carry.cell):
            continue
        select = by_name.get(carry.value)
        if not isinstance(select, Select) or len(select.branches) != 2 or select.branches[1].select != Literal(True, "bool"):
            continue
        old, new = by_name.get(select.branches[1].value), by_name.get(select.branches[0].value)
        kept = isinstance(old, Load) and old.input == carry.name and _past(old.index[0], step) == -1 and old.index[1:] == carry.cell
        if not kept or not isinstance(new, Assign):
            continue
        row, first, conditions = None, 0, []
        for condition in _chain(select.branches[0].select, "&&"):
            sides = (condition.left, condition.right) if isinstance(condition, BinaryExpression) and condition.op == "==" else ()
            cell = next((side for side in sides if side in carry.cell), None)
            past = None if cell is None else _past(sides[1 - sides.index(cell)], step)
            if row is None and past is not None:
                row, first = cell.name, past
            else:
                conditions.append(condition)
        terms = _chain(new.value, "+")
        if row is None or not all(isinstance(term, Var) for term in terms):
            continue
        sums, offset = [], []
        for term in terms:
            source = by_name.get(term.name)
            total = _sum(source, carry.name, step) if isinstance(source, Loop) else None
            at = None if total is None else tuple(Var(total.loop.axis.name) if cell == Var(row) else cell for cell in carry.cell)
            if total is not None and total.state.index[1:] == at and total.coefficient.input not in states:
                sums.append(total)
            else:
                offset.append(term.name)
        started = Body(_cone(scope, offset))
        if len(sums) != 1 or any(load.input == carry.name for load in started.iter_of_type(Load)):
            continue  # a step that reads its state anywhere but in one sum over the rows above is no such map
        writes = tuple(stmt for stmt in scope if isinstance(stmt, Write) and stmt.values == (carry.value,))
        found.append(Walk(loop, tuple(nest), scope, carry, row, first, tuple(conditions), sums[0], tuple(offset), writes))
    return found


# --- writing statements -----------------------------------------------------------------------------------------


def _copy(stmts, sigma: dict[str, Expression], suffix: str) -> list[Statement]:
    """``stmts`` under ``sigma``, with every name they define spelled with ``suffix`` and every loop of theirs over
    an axis of its own, so a copy stands beside the statements it was taken from."""
    names: dict[str, str] = {}

    def name(stmt: Statement) -> None:
        if isinstance(stmt, Loop):
            for inner in stmt.body:
                name(inner)
        else:
            names.update((defined, defined + suffix) for defined in (*stmt.defines(), *((stmt.name,) if isinstance(stmt, Accum) else ())))

    for stmt in stmts:
        name(stmt)

    def one(stmt: Statement, sigma: dict[str, Expression]) -> Statement:
        if not isinstance(stmt, Loop):
            return stmt.substitute(sigma).rename(names)
        axis = Axis(stmt.axis.name + suffix, stmt.axis.extent)
        body = Body(one(inner, {**sigma, stmt.axis.name: Var(axis.name)}) for inner in stmt.body)
        if stmt.range is None:
            return Loop(axis=axis, body=body)
        return Loop(axis=axis, body=body, range=tuple(bound.substitute(sigma) for bound in stmt.range))

    return [one(stmt, sigma) for stmt in stmts]


def _nested(axes, stmts) -> Loop:
    body = Body(stmts)
    for axis in reversed(list(axes)):
        body = Body((Loop(axis=axis, body=body),))
    return body[0]


def _all(conditions: list[Expression]) -> Expression:
    found = conditions[0]
    for condition in conditions[1:]:
        found = BinaryExpression("&&", found, condition)
    return found


# --- the composition ------------------------------------------------------------------------------------------


def _left_of_diagonal(walk: Walk) -> str | None:
    """The coordinate ``walk`` writes only left of its row (``column < row``), or ``None`` where a step writes its
    whole row. A step that writes other cells is not read."""
    if not walk.conditions:
        return None
    (condition,) = walk.conditions
    below = isinstance(condition, BinaryExpression) and condition.op == "<" and _past(condition.right, walk.step) == walk.first
    if not below or condition.left not in walk.carry.cell or condition.left == Var(walk.row):
        raise ValueError(f"a step that writes the cells where {condition} is not read")
    return condition.left.name


def _one_value(walk: Walk, column: str) -> bool:
    """Whether a row starts from the coefficients the step multiplies the rows above by: the same read, at the
    column in place of the row summed over. A part's matrix and what its rows start from are then one value."""
    started = _cone(walk.scope, walk.offset)
    read, summed = walk.total.coefficient, walk.total.loop.axis.name
    at = tuple(index.substitute({summed: Var(column)}) for index in read.index)
    return len(started) == 1 and isinstance(started[0], Load) and (started[0].input, started[0].index) == (read.input, at)


def walk_of(body: Body) -> Walk | None:
    """The reading of a kernel ``body`` that is one loop walking a matrix a row a step, or ``None``."""
    stmts = list(body)
    read = walks(stmts[0]) if len(stmts) == 1 else []
    return read[0] if len(read) == 1 else None


def _the_walk(graph: Graph) -> tuple[object, Walk]:
    """The one kernel of ``graph`` that walks a matrix a row a step, and its reading."""
    found = [
        (node, walk)
        for node in graph.nodes.values()
        if isinstance(node.op, LoopOp) and node.op.body.carries and (walk := walk_of(node.op.body)) is not None
    ]
    if len(found) != 1:
        raise ValueError(f"{len(found)} kernels of the graph walk a matrix a row a step")
    return found[0]


def _reads_the_rows_above(walk: Walk, triangular: bool, column: str) -> bool:
    """Whether the step's sum is over every row above its own that holds anything: from the first row, or from past
    the column where a step writes left of its diagonal over a state of zeros, since the cells it skips hold zero."""
    if walk.total.loop.range is None:
        return False
    start, end = walk.total.loop.range
    whole = start == _int(0) or (triangular and walk.carry.seed == 0.0 and _past(start, column) == 1)
    return whole and _past(end, walk.step) == walk.first


def composed(graph: Graph, leaf: int, merge: bool | None = None) -> Graph:
    """``graph`` with its kernel that walks a matrix a row a step replaced by the kernels of the composition of its
    steps (:func:`composition`), each buffer of theirs shaped as the walk's output."""
    node, walk = _the_walk(graph)
    tensor = node.outputs[0]
    result = Graph()
    for node_id in graph.topological_order():
        other = graph.nodes[node_id]
        if other is not node:
            result.add_node(other.op, list(other.inputs), outputs=tuple(other.outputs), node_id=node_id)
            continue
        for body, stores in composition(walk, leaf, merge):
            op = LoopOp(body=body)
            tensors = tuple(replace(tensor, name=name) for name in stores)
            result.add_node(replace(op, outputs={t.name: t for t in tensors}), list(op.inputs), outputs=tensors, node_id=stores[0])
    result.inputs, result.outputs = list(graph.inputs), list(graph.outputs)
    return result


def composition(walk: Walk, leaf: int, merge: bool | None = None) -> list[tuple[Body, tuple[str, ...]]]:
    """The kernels of the composition of ``walk``'s steps, each as its body and the buffers it stores, in order: one
    that walks every part of ``leaf`` rows at once and stores each part's map, then one a level that composes
    neighbour parts, the last storing what the walk stored. Every buffer has the shape of the walk's output.
    ``merge`` keeps a part's matrix and what its rows start from in one buffer; it is taken where the two are one
    value (:func:`_one_value`) unless said otherwise.

    A cell no step writes holds the seed, and the composition starts from it there. A state seeded from a buffer
    composes at one row a part: a walk of parts would carry the seed by a part coordinate the buffer does not have."""
    (write,) = walk.writes
    step, row, first, total = walk.step, walk.row, walk.first, walk.total
    rows, summed, steps = walk.extent(row), total.loop.axis.name, walk.loop.axis.extent.as_static()
    column = _left_of_diagonal(walk) or next(cell.name for cell in reversed(walk.carry.cell) if cell.name != row)
    triangular = bool(walk.conditions)
    parts = rows // leaf
    if rows % leaf or parts & (parts - 1) or leaf < 1 or walk.extent(column) != rows or first + steps > rows:
        raise ValueError(f"{rows} rows do not split into a power of two of parts of {leaf} rows")
    if not _reads_the_rows_above(walk, triangular, column) or any(walk.step in index.free_vars() for index in write.index):
        raise ValueError("the step does not sum over every row above its own, or the kernel stores every step")
    seed = walk.carry.seed
    if isinstance(seed, str) and leaf != 1:
        raise ValueError("a state seeded from a buffer composes at one row a part")
    merge = _one_value(walk, column) if merge is None else merge
    out = write.output

    # One kernel walks every part alone: the same step, on the rows of its part, from the seed. A part of one row
    # walks nothing, and its kernel carries no state.
    part = Axis("part", parts)
    row_of = _int(leaf) * Var(part.name) + Var(step)  # the row of the matrix a step of a part defines
    moved = {step: row_of - _int(first)} if first else {step: row_of}
    cells = tuple(cell for found in walk.carry.cell for cell in ((Var(part.name), found) if found == Var(row) else (found,)))
    axes = [axis for loop in walk.nest for axis in ((part, Axis(row, leaf)) if loop.axis.name == row else (loop.axis,))]
    # The rows a step of the walk defines: the kernel walks every row of every part, and keeps the others.
    here = [BinaryExpression("==", Var(row), Var(step))]
    here += [BinaryExpression(">=", row_of, _int(first))] if first else []
    here += [BinaryExpression("<", row_of, _int(first + steps))] if first + steps < rows else []
    stored = tuple(index.substitute({row: _int(leaf) * Var(part.name) + Var(row)}) for index in write.index)

    def walked(state: str, started: list[Statement], terms: list[str], where: list[Expression], suffix: str, name: str) -> list[Statement]:
        """One state of the kernel: a row starts from ``terms`` and adds the step's sum over the part's own rows."""
        read = total.coefficient.substitute({**moved, summed: _int(leaf) * Var(part.name) + Var(summed)}).rename(
            {total.coefficient.name: f"read{suffix}"}
        )
        above = Load(
            names=(f"above{suffix}",),
            input=state,
            index=(Var(step) - _int(1), *(Var(summed) if cell == Var(row) else cell for cell in cells)),
        )
        term = Assign(name=f"term{suffix}", value=Var(f"read{suffix}") * Var(f"above{suffix}"))
        accum = total.accum.replace(name=f"walked{suffix}", value=Var(f"term{suffix}"), axes=(summed,))
        over = Loop(axis=Axis(summed, leaf), body=Body((read, above, term, accum)), range=(_int(0), Var(step)))
        value: Expression = Var(f"walked{suffix}")
        for found in terms:
            value = value + Var(found)
        new = Assign(name=f"new{suffix}", value=value)
        old = Load(names=(f"old{suffix}",), input=state, index=(Var(step) - _int(1), *cells))
        branches = (
            SelectBranch(value=f"new{suffix}", select=_all([*here, *where])),
            SelectBranch(value=f"old{suffix}", select=Literal(True, "bool")),
        )
        chosen = Select(name=f"value{suffix}", branches=branches)
        carried = Carry(name=state, value=f"value{suffix}", index=(Var(step), *cells), seed=seed)
        return [*started, over, new, old, chosen, carried, Write(output=name, index=stored, values=(f"value{suffix}",))]

    def alone(started: list[Statement], terms: list[str], where: list[Expression], held: bool, suffix: str, name: str) -> list[Statement]:
        """One buffer of the kernel where a part is one row: the row walks nothing, so it is what it starts from at
        the cells its step writes. Elsewhere what the rows start from is the seed (``held``), and a matrix is zero."""
        value: Expression = Var(terms[0])
        for found in terms[1:]:
            value = value + Var(found)
        new = [] if len(terms) == 1 else [Assign(name=f"new{suffix}", value=value)]
        branches = (
            SelectBranch(value=terms[0] if len(terms) == 1 else f"new{suffix}", select=_all([*here, *where])),
            SelectBranch(value=f"else{suffix}", select=Literal(True, "bool")),
        )
        if held and isinstance(seed, str):
            kept: Statement = Load(names=(f"else{suffix}",), input=seed, index=stored)
        else:
            kept = Assign(name=f"else{suffix}", value=Literal(float(seed) if held else 0.0, "float"))
        stmts = [
            *started,
            *new,
            kept,
            Select(name=f"value{suffix}", branches=branches),
            Write(output=name, index=stored, values=(f"value{suffix}",)),
        ]
        return [stmt.substitute({step: _int(0), row: _int(0)}) for stmt in stmts]

    levels = parts.bit_length() - 1
    names = [(f"{out}_m{level}", f"{out}_s{level}") for level in range(levels)] + [(f"{out}_m{levels}", out)]
    matrix, start = names[0]
    # What a row starts from, at the cells the step writes.
    started = _copy(_cone(walk.scope, walk.offset), moved, "_start")
    terms = [f"{name}_start" for name in walk.offset]
    where = [c.substitute(moved) for c in walk.conditions]
    stmts = walked("starts", started, terms, where, "_s", start) if leaf > 1 else alone(started, terms, where, True, "_s", start)
    if not merge:
        # A part's matrix over the rows before the part: the step's own coefficient there, then the same sum.
        before = total.coefficient.substitute({**moved, summed: Var(column)}).rename({total.coefficient.name: "before"})
        ahead = [BinaryExpression("<", Var(column), _int(leaf) * Var(part.name))]
        stmts += (
            walked("matrix", [before], ["before"], ahead, "_m", matrix)
            if leaf > 1
            else alone([before], ["before"], ahead, False, "_m", matrix)
        )

    stores = (start,) if merge else (start, matrix)
    if leaf > 1:
        made = [(Body((Loop(axis=Axis(step, leaf), body=Body((_nested(axes, stmts),))),)), stores)]
    else:
        made = [(Body((_nested((axis for axis in axes if axis.name != row), stmts),)), stores)]
    # One kernel a level: the lower part of each pair takes the upper part's map through its own matrix.
    batch = [loop.axis for loop in walk.nest if loop.axis.name not in (row, column)]
    size = leaf
    for level in range(levels):
        (matrix, start), (next_matrix, next_start) = names[level], names[level + 1]
        # The last level's matrix is over the rows before the first part: there are none.
        kept = None if merge or level == levels - 1 else next_matrix
        body = _level(walk, batch, column, rows, size, triangular, (first, first + steps), start if merge else matrix, start, kept, next_start)
        made.append((body, (next_start,) if kept is None else (next_start, kept)))
        size *= 2
    return made


def _level(
    walk: Walk,
    batch: list[Axis],
    column: str,
    rows: int,
    size: int,
    triangular: bool,
    written: tuple[int, int],
    matrix: str,
    start: str,
    next_matrix: str | None,
    next_start: str,
) -> Body:
    """The kernel that composes the pairs of neighbour parts of ``size`` rows: the lower part's rows take what the
    upper part's rows hold, through the lower part's matrix over those rows. A sum is over no row for the upper
    part's own rows, for a row no step of the walk writes (``written``), and for the columns no row of the upper
    part writes."""
    pair, row = "pair", walk.row
    low = f"{2 * size} * {pair}"
    first, past = written

    def at(row_at: str, column_at: str) -> str:
        spelled = {row: row_at, column: column_at}
        return ", ".join(spelled.get(cell.name, cell.name) for cell in walk.carry.cell)

    def least(bounds: list[str]) -> str:
        return bounds[0] if len(bounds) == 1 else f"minimum({bounds[0]}, {least(bounds[1:])})"

    # No trip for a row of the upper part, nor for a row the walk does not write.
    taking = [str(size), f"{size} * ({row} - {size} + 1)"]
    taking += [f"{size} * ({low} + {row} - {first} + 1)"] if first else []
    taking += [f"{size} * ({past} - {low} - {row})"] if past < rows else []
    held = [f"{size} * ({low} + {size} - {column})"] if triangular else []
    lines = [
        f"for k in 0..{least([*taking, *held])} of {size}:",
        f"  through = load {matrix}[{at(f'{low} + {row}', f'{low} + k')}]",
        f"  upper = load {start}[{at(f'{low} + k', column)}]",
        "  term = through * upper",
        "  taken <- add(taken, term) over k",
        f"own = load {start}[{at(f'{low} + {row}', column)}]",
        "composed = taken + own",
        f"{next_start}[{at(f'{low} + {row}', column)}] = composed",
    ]
    if next_matrix is not None:
        lines += [
            f"for n in 0..{least([*taking, f'{size} * ({low} - {column})'])} of {size}:",
            f"  through_m = load {matrix}[{at(f'{low} + {row}', f'{low} + n')}]",
            f"  upper_m = load {matrix}[{at(f'{low} + n', column)}]",
            "  term_m = through_m * upper_m",
            "  taken_m <- add(taken_m, term_m) over n",
            f"own_m = load {matrix}[{at(f'{low} + {row}', column)}]",
            "composed_m = taken_m + own_m",
            f"{next_matrix}[{at(f'{low} + {row}', column)}] = composed_m",
        ]
    loops = [*((axis.name, axis.extent.as_static()) for axis in batch), (pair, rows // (2 * size)), (row, 2 * size), (column, rows)]
    text = "".join(f"{'  ' * depth}for {name} in 0..{extent}:\n" for depth, (name, extent) in enumerate(loops))
    return parse_body(text + "".join(f"{'  ' * len(loops)}{line}\n" for line in lines))
