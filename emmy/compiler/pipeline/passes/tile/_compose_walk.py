"""The steps of a walk composed as maps on the rows they write: the split of a carried state whose step defines one
row of it (``_split.realize_walk_split``).

A kernel that carries a matrix and defines one row of it a step from the rows above is a chain of affine maps, one a
step: ``row r <- start[r] + matrix[r] . state``. Maps compose, so the chain need not run in order: the rows split
into parts, every part's map is found by walking the part alone, and neighbour parts are then composed pairwise.
The serial chain shrinks from the rows of the matrix to the rows of a part.

What makes this cheaper than the composition of dense maps is read from the step itself, and nothing else is:

- **Where a map is not the identity.** A step writes one row, so a part's map differs from the identity on the rows
  the part wrote: its matrix is kept as those rows over the rows before the part, and composing two parts is one
  product of a part's rows with the part above.
- **Which cells a step writes.** A step that writes the cells left of its row's diagonal leaves the others at the
  seed. What a row takes from those cells is no work of the chain: it is added to what the row starts from, and the
  product of a level walks only the columns left of the diagonal.
- **Which values are one value.** Where a step starts a row from the very coefficients it multiplies the rows above
  by, and the cells it leaves are zero by the kernel's own seed, a part's matrix and what its rows start from are the
  same numbers, and one buffer holds both.

:func:`walks` is the reading and :func:`composition` writes the kernels at one row a part, where a part walks nothing
and no kernel carries a state: one that holds what every row starts from, then one a level.

Which cells a step changes, and which loads of the state still find its seed, is asked of the step (``state_step``)
and not of how its choice is written: a traced row loop reads its coefficients from the row it is about to define,
which still holds the seed. Its state is seeded from a buffer, and it leaves its first and last rows to the kernels
beside it: the composition starts from the seed wherever no step writes. Every level is composed, so no state is
carried across the parts that are left.
"""

from __future__ import annotations

from dataclasses import dataclass

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Expression, FunctionCallExpression, IntegerPolyhedron, Literal, Var
from emmy.compiler.ir.loop.assembly import nest_of
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Let,
    Load,
    Loop,
    Select,
    SelectBranch,
    Statement,
    Write,
    parse_body,
    read_where_used,
    state_step,
)
from emmy.compiler.pipeline.passes.tile._fromloop import State, carries, seed_read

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
    return (*stmt.deps(), *(stmt.values if isinstance(stmt, Write) else ()))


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
    carry: State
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


def walks(loop: Statement, states: dict[str, State]) -> list[Walk]:
    """The ``states`` ``loop`` is the steps of whose step is an affine map on one row: it changes cells of that row
    alone (``state_step``, ``NotTold`` where the step does not say), and a new cell is a sum of terms, one of them
    linear in the rows above."""
    if not isinstance(loop, Loop) or not carries(loop, states):
        return []
    # The nest goes on through what placement holds between its loops; those values stand in the step's scope.
    chain, held = nest_of(loop)
    step, nest = loop.axis.name, chain[1:]
    written = (*(stmt for ahead in held for stmt in ahead), *chain[-1].body)
    found = []
    for carry in carries(loop, states):
        changed, seeded = state_step(Body((loop,)), carry.name)
        if len(changed) != 1:
            continue
        ((test, failed, value),) = changed

        def from_the_seed(stmt: Statement, carry=carry, seeded=seeded) -> Statement:
            return seed_read(carry, stmt.index[1:], stmt.name) if isinstance(stmt, Load) and stmt.name in seeded else stmt

        scope = tuple(Body(written).map(from_the_seed))
        by_name = {name: stmt for stmt in scope for name in _defines(stmt)}
        new = by_name.get(value)
        # The row a step defines is the cell coordinate its test pins a constant past the step; the rest of the test
        # says which cells of that row it writes.
        coordinates = {step, *carry.cells}
        pinned = [(name, past) for name, past in IntegerPolyhedron.of(test, coordinates)[0].pinned_to(step) if name in carry.cells]
        if failed or not pinned or not isinstance(new, Assign):
            continue
        (row, first), *_ = pinned
        on_the_row = IntegerPolyhedron.of(BinaryExpression("==", Var(row), Var(step) + _int(first)), coordinates)[0]
        conditions = [condition for condition in _chain(test, "&&") if not on_the_row.implies(condition)]
        terms = _chain(new.value, "+")
        if not all(isinstance(term, Var) for term in terms):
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
        writes = tuple(stmt for stmt in scope if isinstance(stmt, Write) and stmt.values == (carry.value,) and stmt.output not in states)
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
    # A column bounded by the row is bounded by the step: the row is the step's own.
    on_the_row = condition.substitute({walk.row: Var(walk.step) + _int(walk.first)})
    held, rest = IntegerPolyhedron.of(on_the_row, {walk.step, *walk.carry.cells})
    for cell in walk.carry.cells:
        low, high = held.range_of(cell, {walk.step})
        if not rest and cell != walk.row and low is None and high is not None and _past(high, walk.step) == walk.first:
            return cell
    raise ValueError(f"a step that writes the cells where {condition} is not read")


def _column(walk: Walk) -> str:
    """The column of the matrix ``walk``'s sum reads its state as, where a step writes its whole row: the one cell
    beside the row that the coefficient does not read, wherever it stands in the state's store. A coefficient that
    reads every other cell is a matrix of its own at each, and one that leaves two does not say which is the column:
    neither is read."""
    read = {name for index in walk.total.coefficient.index for name in index.free_vars()}
    found = [cell for cell in walk.carry.cells if cell != walk.row and cell not in read]
    if len(found) != 1:
        raise ValueError(f"the step's sum over the rows above names no one column of its state: {found or 'none'}")
    return found[0]


def _one_value(walk: Walk, column: str) -> bool:
    """Whether a row starts from the coefficients the step multiplies the rows above by: the same read, at the
    column in place of the row summed over. A part's matrix and what its rows start from are then one value."""
    started = _cone(walk.scope, walk.offset)
    read, summed = walk.total.coefficient, walk.total.loop.axis.name
    at = tuple(index.substitute({summed: Var(column)}) for index in read.index)
    return len(started) == 1 and isinstance(started[0], Load) and (started[0].input, started[0].index) == (read.input, at)


def walk_of(body: Body, states: dict[str, State]) -> Walk | None:
    """The reading of a storing kernel ``body`` (``stored_form``) of ``states`` that is one loop walking a matrix a
    row a step, or ``None``."""
    stmts = list(read_where_used(body))
    read = walks(stmts[0], states) if len(stmts) == 1 else []
    return read[0] if len(read) == 1 else None


def _reads_the_rows_above(walk: Walk, triangular: bool, column: str) -> bool:
    """Whether the step's sum is over every row above its own that holds anything: from the first row, or from past
    the column where a step writes left of its diagonal over a state of zeros, since the cells it skips hold zero."""
    if walk.total.loop.range is None:
        return False
    start, end = walk.total.loop.range
    whole = start == _int(0) or (triangular and _seed_number(walk.carry) == 0.0 and _past(start, column) == 1)
    return whole and _past(end, walk.step) == walk.first


def _seed_number(carry: State) -> float | None:
    """The number ``carry`` starts from, where its seed (``seed_read``) is one."""
    seed = seed_read(carry, carry.cell, "seed")
    return float(seed.value.value) if isinstance(seed, Let) and isinstance(seed.value, Literal) else None


def composition(walk: Walk) -> list[tuple[Body, tuple[str, ...]]]:
    """The kernels of the composition of ``walk``'s steps, one row a part, each as its body and the buffers it stores,
    in order: one that holds what every row starts from at the cells its step writes, then one a level that composes
    neighbour parts, the last storing what the walk stored. None carries a state: a part of one row walks nothing.
    Every buffer has the shape of the walk's output. Where a row starts from the coefficients it multiplies by
    (:func:`_one_value`) one buffer holds a part's matrix and its start; else the first kernel stores both.

    A cell no step writes holds the seed, and the composition starts from it there. On and above the diagonal of a
    walk that writes left of it, the rows below read that seed too: a level walks no such column, so the first kernel
    adds what a row takes from them (:func:`_from_the_cells_kept`) to what the row starts from and holds zero there,
    and the last level stores the seed. A seed of zero gives nothing to add. ``ValueError`` names what keeps a walk's
    steps from composing so."""
    (write,) = walk.writes
    step, row, first, total = walk.step, walk.row, walk.first, walk.total
    rows, summed, steps = walk.extent(row), total.loop.axis.name, walk.loop.axis.extent.as_static()
    column = _left_of_diagonal(walk) or _column(walk)
    triangular = bool(walk.conditions)
    if rows & (rows - 1) or walk.extent(column) != rows or first + steps > rows:
        raise ValueError(f"{rows} rows do not halve down to one row a part")
    axes = {Var(loop.axis.name) for loop in walk.nest}
    if not _reads_the_rows_above(walk, triangular, column) or not all(index in axes or isinstance(index, Literal) for index in write.index):
        raise ValueError("the step does not sum over every row above its own, or the kernel does not store its cells one for one")
    seed, out = _seed_number(walk.carry), write.output
    adds = triangular and seed != 0.0
    # A row no step defines has no matrix, and starts from the seed: two values. One buffer does where such rows are the
    # first two at most, since no level reads the matrix of a row of the first part.
    merge = _one_value(walk, column) and not adds and first <= 2
    # Row ``r`` is the step ``r - first``'s, and a row no step defines keeps the seed.
    moved = {step: Var(row) - _int(first)} if first else {step: Var(row)}
    here = [BinaryExpression(">=", Var(row), _int(first))] if first else []
    here += [BinaryExpression("<", Var(row), _int(first + steps))] if first + steps < rows else []

    def held(started: list[Statement], terms: list[str], where: list[Expression], seeded: bool, suffix: str, name: str) -> list[Statement]:
        """One buffer of the first kernel: ``terms`` at the cells a step writes; elsewhere the seed where the buffer
        is what the rows start from (``seeded``), and zero where it is a matrix. Where the rows below have the
        seed right of ``where`` added (``adds``), it is zero there too."""
        value: Expression = Var(terms[0])
        for found in terms[1:]:
            value = value + Var(found)
        new = [] if len(terms) == 1 else [Assign(name=f"new{suffix}", value=value)]
        written = terms[0] if len(terms) == 1 else f"new{suffix}"
        if not (here or where):
            return [*started, *new, Write(output=name, index=write.index, values=(written,))]
        if seeded and seed is None:
            kept: Statement = seed_read(walk.carry, walk.carry.cell, f"else{suffix}")
        else:
            kept = Assign(name=f"else{suffix}", value=Literal(seed if seeded else 0.0, "float"))
        branches = [SelectBranch(value=written, select=_all([*here, *where]))]
        otherwise: list[Statement] = [kept]
        if seeded and adds:
            branches.append(SelectBranch(value=f"else{suffix}", select=_all(where)))
            otherwise.append(Let(name=f"none{suffix}", value=0.0))
        branches.append(SelectBranch(value=f"none{suffix}" if seeded and adds else f"else{suffix}", select=Literal(True, "bool")))
        chosen = Select(name=f"value{suffix}", branches=tuple(branches))
        return [*started, *new, *otherwise, chosen, Write(output=name, index=write.index, values=(f"value{suffix}",))]

    levels = rows.bit_length() - 1
    names = [(f"{out}_m{level}", f"{out}_s{level}") for level in range(levels)] + [(f"{out}_m{levels}", out)]
    matrix, start = names[0]
    # What a row starts from, at the cells the step writes.
    started = _copy(_cone(walk.scope, walk.offset), moved, "_start")
    terms = [f"{name}_start" for name in walk.offset]
    if adds:
        started.append(_from_the_cells_kept(walk, column, moved, rows, (first, first + steps)))
        terms.append("kept")
    stmts = held(started, terms, [c.substitute(moved) for c in walk.conditions], True, "_s", start)
    if not merge:
        # A row's matrix over the rows before it: the step's own coefficient there.
        before = total.coefficient.substitute({**moved, summed: Var(column)}).rename({total.coefficient.name: "before"})
        stmts += held([before], ["before"], [BinaryExpression("<", Var(column), Var(row))], False, "_m", matrix)
    made = [(Body((_nested((loop.axis for loop in walk.nest), stmts),)), (start,) if merge else (start, matrix))]
    # One kernel a level: the lower part of each pair takes the upper part's map through its own matrix.
    batch = [loop.axis for loop in walk.nest if loop.axis.name not in (row, column)]
    for level in range(levels):
        (matrix, start), (next_matrix, next_start) = names[level], names[level + 1]
        # The last level's matrix is over the rows before the first part: there are none.
        kept = None if merge or level == levels - 1 else next_matrix
        through = start if merge else matrix
        body = _level(walk, batch, column, rows, 2**level, triangular, (first, first + steps), through, start, kept, next_start)
        if adds and level == levels - 1:
            body = _with_the_cells_kept(walk, column, body)
        made.append((body, (next_start,) if kept is None else (next_start, kept)))
    return made


def _from_the_cells_kept(walk: Walk, column: str, moved: dict[str, Expression], rows: int, written: tuple[int, int]) -> Loop:
    """``kept``: what the row ``walk.row`` takes from the rows above at ``column`` where their cell stands on or right
    of the diagonal, so that it holds the seed whatever the steps do. No trip for a cell no step writes."""
    above, row, at = Axis("above", rows), Var(walk.row), Var(column)
    first, past = written

    def trips(while_positive: Expression) -> Expression:
        return Literal(rows, "int") * while_positive

    end: Expression = at + _int(1)
    bounds = [trips(row - at)]
    bounds += [trips(row - _int(first) + _int(1))] if first else []
    bounds += [trips(_int(past) - row)] if past < rows else []
    for bound in bounds:
        end = FunctionCallExpression("minimum", (end, bound))
    total, here = walk.total, Var(above.name)
    factor = total.coefficient.substitute({**moved, total.loop.axis.name: here}).rename({total.coefficient.name: "factor"})
    cell = tuple(here if entry == row else entry for entry in walk.carry.cell)
    return Loop(
        axis=above,
        range=(_int(0), end),
        body=Body(
            (
                factor,
                seed_read(walk.carry, cell, "cell"),
                Assign(name="taken", value=Var("factor") * Var("cell")),
                Accum(name="kept", value=Var("taken")),
            )
        ),
    )


def _with_the_cells_kept(walk: Walk, column: str, body: Body) -> Body:
    """The last level ``body`` with the seed stored on and right of the diagonal. Its one pair of parts is the whole
    matrix, so its row is the walk's."""
    seed = seed_read(walk.carry, walk.carry.cell, "kept")
    left = BinaryExpression("<", Var(column), Var(walk.row))

    def stored(stmt: Statement) -> Statement | tuple[Statement, ...]:
        if not isinstance(stmt, Write):
            return stmt
        (value,) = stmt.values
        branches = (SelectBranch(value=value, select=left), SelectBranch(value="kept", select=Literal(True, "bool")))
        return seed, Select(name="value", branches=branches), Write(output=stmt.output, index=stmt.index, values=("value",))

    return body.map(stored)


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
    (stored,) = (write.index for write in walk.writes)
    low = f"{2 * size} * {pair}"
    first, past = written

    def at(row_at: str, column_at: str) -> str:
        # Every buffer of the composition is indexed as the walk's own store is, its size-one dimensions included.
        spelled = {row: row_at, column: column_at}
        return ", ".join(spelled.get(index.name, index.name) if isinstance(index, Var) else str(index.value) for index in stored)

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
