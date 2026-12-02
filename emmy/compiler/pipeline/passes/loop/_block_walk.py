"""PROTOTYPE: a row walk as a block inverse, by blocking the walk and one rewrite that decides nothing.

A forward substitution carries a matrix and defines one row of it a step from the rows above:
``T[i, j] = c[i, j] + sum(c[i, k] * T[k, j] for k in j + 1..i)``. Three steps turn it into the kernels of a block
inverse, and only the first decides anything:

- :func:`blocked` cuts the walk at half its rows, inside ONE body. The rows above the cut are the same walk,
  smaller. The rows below it carry two states over one loop: the block on the diagonal, the same walk again, and
  the corner, whose step multiplies by the same coefficients and starts from a product with the block above.
- :func:`walks_as_products` is the rewrite: where two states of one loop are walked by the same coefficients and one
  of them starts from those coefficients, the other is no state. It is the first one's result times what the other
  starts from. The rule reads no size and no knob; here it is a function a pass calls, standing in for a step of the
  crate's ``normalize_body``.
- :func:`kernels` gives every statement of the body that is left a kernel of its own.

:func:`block_inverse` applies the three until every walk is ``leaf`` rows.

What the prototype does not do: it reads the walk only in the form :func:`walk_body` writes (the coefficient one
load, the cut at half the rows), not in the form a traced model's row loop rolls into, and it leaves the walks of
one level as separate kernels where a block inverse runs them as one batch.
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


def walk_body(batch: int, rows: int, source: str = "a", out: str = "out") -> Body:
    """A forward substitution over ``rows`` rows as one kernel that carries its state: the form a traced row loop
    should roll into, with the coefficients read from the input and the sum over the rows that hold a value."""
    return parse_body(f"""
for s in 0..{rows - 1}:
  for b in 0..{batch}:
    for i in 0..{rows}:
      for j in 0..{rows}:
        for k in j + 1..s + 1 of {rows}:
          c = load {source}[b, s + 1, k]
          x = load state[s - 1, b, k, j]
          p = c * x
          acc <- add(acc, p) over k
        own = load {source}[b, s + 1, j]
        new = acc + own
        old = load state[s - 1, b, i, j]
        v = select:
          new when i == s + 1 && j < s + 1
          old when true
        state[s, b, i, j] <- v seed 0.0
        {out}[b, i, j] = v
""")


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
    """One sum of a step over the rows above its own: ``coefficient * state[row]``, the coefficient one load."""

    loop: Loop
    state: Load
    coefficient: Load
    accum: Accum

    def at(self, name: str) -> tuple[Expression, ...]:
        """Where the coefficient is read, with the row of the sum spelled ``name``."""
        return tuple(index.substitute({self.loop.axis.name: Var(name)}) for index in self.coefficient.index)


@dataclass(frozen=True)
class Walk:
    """A carried state read as a row walk: step ``s`` defines row ``s + first`` of it, and keeps every other row."""

    loop: Loop
    nest: tuple[Loop, ...]
    scope: tuple[Statement, ...]
    carry: Carry
    row: str
    first: int
    conditions: tuple[Expression, ...]
    select: Select
    old: Load
    new: Assign
    sums: tuple[Sum, ...]
    offset: tuple[str, ...]
    writes: tuple[Write, ...]

    @property
    def step(self) -> str:
        return self.loop.axis.name

    @property
    def steps(self) -> int:
        return self.loop.axis.extent.as_static()

    def extent(self, name: str) -> int:
        return next(loop.axis.extent.as_static() for loop in self.nest if loop.axis.name == name)

    def column(self) -> str | None:
        """The coordinate a walk that starts from its own coefficients runs its columns over, or ``None`` where it
        is no such walk: ``T = c + c * T`` over the rows that hold a value, from a state of zeros."""
        if len(self.sums) != 1 or len(self.offset) != 1 or self.carry.seed != 0.0:
            return None
        (total,) = self.sums
        own = _cone(self.scope, self.offset)
        if len(own) != 1 or not isinstance(own[0], Load) or own[0].input != total.coefficient.input or total.loop.range is None:
            return None
        start, end = total.loop.range
        for cell in self.carry.cell:
            name = cell.name
            below = [c for c in self.conditions if isinstance(c, BinaryExpression) and c.op == "<" and c.left == Var(name)]
            if (
                name != self.row
                and own[0].index == total.at(name)
                and _past(start, name) == 1
                and _past(end, self.step) == self.first
                and len(below) == len(self.conditions) == 1
                and _past(below[0].right, self.step) == self.first
            ):
                return name
        return None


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
    """The states ``loop`` carries that read as row walks."""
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
        if any(load.input == carry.name for load in started.iter_of_type(Load)):
            continue  # a step that reads its state outside a sum over the rows above is not this walk
        writes = tuple(stmt for stmt in scope if isinstance(stmt, Write) and stmt.values == (carry.value,))
        parts = (tuple(conditions), select, old, new, tuple(sums), tuple(offset), writes)
        found.append(Walk(loop, tuple(nest), scope, carry, row, first, *parts))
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


def _restated(loop: Loop, state: str, name: str) -> Loop:
    """``loop`` with the state ``state`` it carries spelled ``name``."""

    def spell(stmt: Statement) -> Statement:
        if isinstance(stmt, Carry) and stmt.name == state:
            return stmt.replace(name=name)
        return stmt.replace(input=name) if isinstance(stmt, Load) and stmt.input == state else stmt

    return Body((loop,)).map(spell)[0]


def _sum_of(name: str, terms: list[str]) -> Assign:
    value: Expression = Var(terms[0])
    for term in terms[1:]:
        value = value + Var(term)
    return Assign(name=name, value=value)


def _reduce(like: Accum, axis: Axis, start: Expression, end: Expression, stmts, value: str, name: str) -> Loop:
    """``name``, the sum of ``value`` over ``start..end`` of ``axis``, folded as ``like`` folds."""
    accum = like.replace(name=name, value=Var(value), axes=(axis.name,))
    return Loop(axis=axis, body=Body((*stmts, accum)), range=(start, end))


# --- the rewrite that decides nothing ---------------------------------------------------------------------------


def _solved_by(walk: Walk, other: Walk, body: Body) -> str | None:
    """The column coordinate of ``other`` where its result gives ``walk``'s, or ``None``.

    ``other`` starts from its own coefficients (:meth:`Walk.column`), so its result ``D`` holds
    ``D = c + c * D``. ``walk`` is stepped by the same coefficients from anything, ``X = B + c * X``, so
    ``X = B + D * B``: put it into ``walk``'s own equation and ``other``'s closes it."""
    column = other.column()
    if column is None or walk.loop is not other.loop or (walk.row, walk.first) != (other.row, other.first):
        return None
    if len(walk.sums) != 1 or walk.conditions or walk.first != 0 or walk.steps != walk.extent(walk.row):
        return None  # every row of the state is one a step defined, so no cell is left holding the seed
    (mine,), (theirs,) = walk.sums, other.sums
    same = mine.coefficient.input == theirs.coefficient.input and mine.at("k") == theirs.at("k")
    whole = mine.loop.range is not None and mine.loop.range[0] == _int(0) and _past(mine.loop.range[1], walk.step) == 0
    shared = {cell.name for cell in other.carry.cell} - {column} <= {cell.name for cell in walk.carry.cell}
    mine_alone = all(load is walk.old or load is mine.state for load in body.loads if load.input == walk.carry.name)
    still = all(walk.step not in index.free_vars() for write in walk.writes for index in write.index)
    return column if same and whole and shared and mine_alone and still else None


def _product(walk: Walk, other: Walk, column: str) -> Loop:
    """``walk``'s state with no walk: what each row starts from, plus ``other``'s result times what the rows above
    start from. What a row starts from is read where the step that defined the row read it."""
    step, row = walk.step, walk.row
    started = _cone(walk.scope, walk.offset)
    here = _copy(started, {step: Var(row)}, "_here")
    above = Axis(f"{row}_above", walk.extent(row))
    there = _copy(started, {step: Var(above.name), row: Var(above.name)}, "_above")
    at = tuple(Var(above.name) if cell == Var(column) else cell for cell in other.carry.cell)
    solved = Load(names=("solved",), input=other.carry.name, index=(_int(other.steps - 1), *at))
    start = _sum_of("start_above", [f"{name}_above" for name in walk.offset])
    term = Assign(name="term", value=Var("solved") * Var("start_above"))
    carried = _reduce(walk.sums[0].accum, above, _int(0), Var(row), [*there, start, solved, term], "term", "carried")
    value = _sum_of("value", [*(f"{name}_here" for name in walk.offset), "carried"])
    writes = [write.replace(values=("value",)) for write in walk.writes]
    return _nested((loop.axis for loop in walk.nest), [*here, carried, value, *writes])


def _without(walk: Walk) -> Loop | None:
    """``walk``'s loop with nothing of ``walk`` in it, or ``None`` where that leaves no state to carry."""
    own = [walk.carry, walk.select, walk.old, walk.new, *walk.writes, *(total.loop for total in walk.sums)]
    kept = [stmt for stmt in walk.scope if not any(stmt is gone for gone in own)]
    while True:
        read = {name for stmt in kept for name in _reads(stmt)}
        live = [stmt for stmt in kept if isinstance(stmt, Carry | Write) or set(_defines(stmt)) & read]
        if len(live) == len(kept):
            break
        kept = live
    if not any(isinstance(stmt, Carry) for stmt in kept):
        return None
    return Loop(axis=walk.loop.axis, body=Body((_nested((loop.axis for loop in walk.nest), kept),)))


def walks_as_products(body: Body) -> Body:
    """``body`` with every state another state of its loop solves written as a product: to a fixed point, and the
    same on every body. This is the step that would run inside ``normalize_body``."""
    stmts = list(body)
    for index, stmt in enumerate(stmts):
        found = walks(stmt)
        for walk in found:
            for other in found:
                column = None if other is walk else _solved_by(walk, other, body)
                if column is None:
                    continue
                left = _without(walk)
                rewritten = [*stmts[:index], *([] if left is None else [left]), _product(walk, other, column), *stmts[index + 1 :]]
                return walks_as_products(LoopOp(body=Body(rewritten)).body)
    return body


# --- the pass: where to cut is a decision ----------------------------------------------------------------------


def blocked(body: Body, names: tuple[str, str, str]) -> Body | None:
    """``body``, one walk that starts from its own coefficients, cut at half its rows inside one body, or ``None``
    where it is no such walk. The three blocks are stored as ``names``: the rows above the cut, the corner, and the
    block on the diagonal below it."""
    stmts = list(body)
    found = walks(stmts[0]) if len(stmts) == 1 else []
    if len(found) != 1 or found[0].column() is None or len(found[0].writes) != 1:
        return None
    (walk,) = found
    step, row, column, first = walk.step, walk.row, walk.column(), walk.first
    rows, (total,), (write,) = walk.extent(row), walk.sums, walk.writes
    cut = rows // 2
    if rows % 2 or rows != walk.extent(column) or first + walk.steps != rows or cut - first < 1:
        return None
    upper, corner, lower = names
    state, summed = walk.carry.name, total.loop.axis.name
    axes = [Axis(loop.axis.name, cut) if loop.axis.name in (row, column) else loop.axis for loop in walk.nest]
    start, end = total.loop.range
    like = total.accum

    def walked(name: str, steps: int, read: dict[str, Expression], local: dict[str, Expression]) -> Loop:
        """The walk over one block, stored as ``name``. ``read`` moves what it reads of the inputs, and ``local``
        what it says of its own rows; what it reads of its state stays where it is."""
        summing = [stmt.substitute(read) if stmt is total.coefficient else stmt for stmt in total.loop.body]
        over = Loop(axis=Axis(summed, cut), body=Body(summing), range=(start.substitute(local), end.substitute(local)))
        inner = []
        for stmt in walk.scope:
            if stmt is write:
                inner.append(Write(output=name, index=walk.carry.cell, values=walk.carry.values))
            elif stmt is total.loop:
                inner.append(over)
            elif isinstance(stmt, Select):
                inner.append(stmt.substitute(local))
            elif isinstance(stmt, Load) and stmt.input != state:
                inner.append(stmt.substitute(read))
            else:
                inner.append(stmt)
        return _restated(Loop(axis=Axis(step, steps), body=Body((_nested(axes, inner),))), state, f"{name}_state")

    # The rows above the cut: the same walk, shorter.
    above = walked(upper, cut - first, {}, {})
    # The block on the diagonal below it: the same walk over the rows and columns ``cut`` further on, its first
    # step at the block's first row.
    below_row = Var(step) + _int(cut - first)
    moved = {step: below_row, row: Var(row) + _int(cut), column: Var(column) + _int(cut), summed: Var(summed) + _int(cut)}
    below = walked(lower, rows - cut, moved, {step: Var(step) - _int(first)} if first else {})

    # The corner: the rows below the cut over the columns above it. Its sum over the rows above splits at the cut.
    # The rows of the block above are finished, so their part reads no state of this loop.
    def coefficient(sigma: dict[str, Expression], suffix: str) -> Load:
        return _copy([total.coefficient], sigma, suffix)[0]

    cells = total.state.index[1:]
    finished = Load(names=("finished",), input=f"{upper}_state", index=(_int(cut - first - 1), *cells))
    part = Assign(name="part", value=Var(f"{total.coefficient.name}_above") * Var("finished"))
    read_above = coefficient({step: below_row}, "_above")
    from_above = _reduce(like, Axis(summed, cut), start, _int(cut), [read_above, finished, part], "part", "from_above")
    own = _copy(_cone(walk.scope, walk.offset), {step: below_row}, "_corner")
    later = f"{summed}_below"
    earlier = Load(names=("earlier",), input=f"{corner}_state", index=(Var(step) - _int(1), *cells)).substitute({summed: Var(later)})
    step_part = Assign(name="step_part", value=Var(f"{total.coefficient.name}_below") * Var("earlier"))
    read_below = coefficient({step: below_row, summed: Var(later) + _int(cut)}, "_below")
    from_below = _reduce(like, Axis(later, cut), _int(0), Var(step), [read_below, earlier, step_part], "step_part", "from_below")
    new = _sum_of("corner_new", [*(f"{name}_corner" for name in walk.offset), "from_above", "from_below"])
    old = Load(names=("corner_old",), input=f"{corner}_state", index=(Var(step) - _int(1), *walk.carry.cell))
    here = SelectBranch(value="corner_new", select=BinaryExpression("==", Var(row), Var(step)))
    value = Select(name="corner_value", branches=(here, SelectBranch(value="corner_old", select=Literal(True, "bool"))))
    carried = Carry(name=f"{corner}_state", value="corner_value", index=walk.carry.index, seed=0.0)
    stored = Write(output=corner, index=walk.carry.cell, values=("corner_value",))

    # One loop carries the corner and the block below it: their rows are the same rows.
    inner = below.body
    for _ in axes:
        inner = inner[0].body
    both = _nested(axes, [*inner, from_above, *own, from_below, new, old, value, carried, stored])
    return Body((above, Loop(axis=below.axis, body=Body((both,)))))


def kernels(body: Body) -> list[Body]:
    """A kernel for every statement of ``body``: a read of the state a loop finished with becomes a read of what the
    loop stored of it."""
    stored = {walk.carry.name: walk.writes[0].output for stmt in body for walk in walks(stmt)}

    def read(stmt: Statement) -> Statement:
        if isinstance(stmt, Load) and stmt.input in stored and isinstance(stmt.index[0], Literal):
            return stmt.replace(input=stored[stmt.input], index=stmt.index[1:])
        return stmt

    return [LoopOp(body=Body((stmt,)).map(read)).body for stmt in body]


def block_inverse(batch: int, rows: int, leaf: int, source: str = "a") -> Graph:
    """The graph of a forward substitution over ``rows`` rows cut down to walks of ``leaf`` rows: the walks, a
    kernel per corner, and the layout that joins three blocks into the matrix they are blocks of."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor(source, (batch, rows, rows), F32), node_id=source)

    def add(body: Body, name: str, size: int) -> None:
        op = LoopOp(body=body)
        tensor = Tensor(name, (batch, size, size), F32)
        graph.add_node(replace(op, outputs={name: tensor}), list(op.inputs), outputs=(tensor,), node_id=name)

    def build(body: Body, name: str, size: int) -> None:
        """The kernels that store ``name``, a block of ``size`` rows, from the walk ``body`` of it."""
        names = (f"{name}_u", f"{name}_c", f"{name}_l")
        cut = None if size <= leaf else blocked(body, names)
        if cut is None:
            add(body, name, size)
            return
        pieces = {next(iter(LoopOp(body=piece).outputs)): piece for piece in kernels(walks_as_products(LoopOp(body=cut).body))}
        build(pieces[names[0]], names[0], size // 2)
        build(pieces[names[2]], names[2], size // 2)
        add(pieces[names[1]], names[1], size // 2)
        add(_joined(batch, size // 2, names, name), name, size)

    build(LoopOp(body=walk_body(batch, rows, source)).body, "out", rows)
    graph.inputs, graph.outputs = [source], ["out"]
    return graph


def _joined(batch: int, half: int, names: tuple[str, str, str], out: str) -> Body:
    """The matrix whose blocks ``names`` are: the rows above the cut, the corner, the block below, and zeros."""
    upper, corner, lower = names
    return parse_body(f"""
let f32 zero = 0.0
for b in 0..{batch}:
  for i in 0..{2 * half}:
    for j in 0..{2 * half}:
      u = load {upper}[b, i < {half} ? i : 0, j < {half} ? j : 0]
      c = load {corner}[b, {half} <= i ? i - {half} : 0, j < {half} ? j : 0]
      l = load {lower}[b, {half} <= i ? i - {half} : 0, {half} <= j ? j - {half} : 0]
      v = select:
        u when i < {half} && j < {half}
        c when {half} <= i && j < {half}
        l when {half} <= i && {half} <= j
        zero when true
      {out}[b, i, j] = v
""")
