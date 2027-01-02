"""Respellers of expressions and statements: rewrites of a kernel that change how it is spelled and keep its table.

A respeller takes a body and a ``random.Random``, and gives the respelled body, or ``None`` where it applies nowhere in
the body. Where it applies at several places the generator picks one, so one seed number always gives one spelling.
Each one follows one law of ``unroll.py``, read both ways where both ways are a rewrite, and leaves everything else as it
was: a spelling that gets another form names the law it is about.

A rewrite of a value reads through names. ``n = y * r`` and ``z = n * w`` is a nested product, so the order of its
nesting changes as if ``z`` spelled it whole. The name it read through goes where nothing reads it any more.

:data:`RESPELLERS` holds every respeller that keeps the table as it is. :func:`rename_buffers` stands beside it: it keeps
the table up to the names of the buffers, so it returns those names too.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from random import Random
from string import ascii_lowercase

from emmy.compiler.ir.expression import Expression, Literal, Var, apply
from emmy.compiler.ir.stmt import Accum, Assign, Body, Let, Load, Loop, Statement, Write, free_names

Respeller = Callable[[Body, Random], Body | None]

#: The other spellings of an expression by one law.
Rule = Callable[[Expression], Iterable[Expression]]

#: The place of a statement or of a block: a position in each block on the way to it.
Place = tuple[int, ...]


# --- a kernel, taken apart and put together --------------------------------------------------------------------------


def _blocks(body: Body, path: Place = ()) -> Iterator[tuple[Place, Body]]:
    """The kernel and the body of every loop in it."""
    yield path, body
    for at, stmt in enumerate(body):
        if isinstance(stmt, Loop):
            yield from _blocks(stmt.body, (*path, at))


def _with_block(body: Body, path: Place, stmts: Iterable[Statement]) -> Body:
    """``body`` with ``stmts`` as its block at ``path``."""
    if not path:
        return Body(stmts)
    at, *rest = path
    return Body((*body[:at], body[at].with_bodies((_with_block(body[at].body, tuple(rest), stmts),)), *body[at + 1 :]))


def _each(stmts: Iterable[Statement], change: Callable[[Statement], Statement]) -> Body:
    """The statements with ``change`` applied to every one that is no loop."""
    return Body(stmt.with_bodies((_each(stmt.body, change),)) if isinstance(stmt, Loop) else change(stmt) for stmt in stmts)


def _value(stmt: Statement) -> Expression | None:
    """The value a statement computes, folds or stores."""
    if isinstance(stmt, (Assign, Accum)):
        return stmt.value
    return Var(stmt.values[0]) if isinstance(stmt, Write) else None


def _bound(stmts: Iterable[Statement]) -> frozenset[str]:
    """Every value and coordinate bound in the statements, at any depth."""
    body = Body(stmts)
    return body.defined | body.axis_names


def _results(stmt: Statement) -> frozenset[str]:
    """The values a reader behind ``stmt`` can read: of a loop, the reductions it runs."""
    if not isinstance(stmt, Loop):
        return frozenset(stmt.defines())
    running = (inner for inner in stmt.body if isinstance(inner, Accum) or (isinstance(inner, Loop) and not inner.seed))
    return frozenset().union(*map(_results, running))


def _is_computed(stmt: Statement) -> bool:
    """Whether ``stmt`` is the whole of what its results are: a value, or a loop that only reduces."""
    if isinstance(stmt, Loop):
        return stmt.seed and not any(isinstance(inner, Write) for inner in stmt.body.iter())
    return isinstance(stmt, (Load, Assign, Let))


def _fresh(body: Body, rng: Random, count: int = 1, letters: str = ascii_lowercase) -> list[str]:
    """Names nothing in ``body`` has. They are random, since the order of names is part of a spelling."""
    taken = _bound(body) | {name for names in body.buffers for name in names}
    return rng.sample([name for letter in letters for n in range(100) if (name := f"{letter}{n}") not in taken], count)


# --- a rewrite of one value ------------------------------------------------------------------------------------------


def _parts(e: Expression, path: Place = ()) -> Iterator[tuple[Place, Expression]]:
    """``e`` and every expression in it, each with its place."""
    yield path, e
    for at, operand in enumerate(e.operands):
        yield from _parts(operand, (*path, at))


def _with_part(e: Expression, path: Place, part: Expression) -> Expression:
    if not path:
        return part
    at, *rest = path
    return e.with_children([_with_part(operand, tuple(rest), part) if n == at else operand for n, operand in enumerate(e.operands)])


def _valued(body: Body) -> Iterator[tuple[Place, int, Expression, dict[str, Expression]]]:
    """Each value of the kernel: its block, its statement's position there, and the named values it can read."""

    def walk(block: Body, path: Place, named: dict[str, Expression]) -> Iterator:
        for at, stmt in enumerate(block):
            if isinstance(stmt, Loop):
                yield from walk(stmt.body, (*path, at), named)
            elif (value := _value(stmt)) is not None:
                yield path, at, value, named
            if isinstance(stmt, (Assign, Let)):
                named = {**named, stmt.name: stmt.value}

    return walk(body, (), {})


def _block_at(body: Body, path: Place) -> Body:
    for at in path:
        body = body[at].body
    return body


def _with_value(body: Body, path: Place, at: int, value: Expression, rng: Random) -> Body:
    """``body`` with another value at a statement. A store takes a name, so what it stores is named ahead of it."""
    block = _block_at(body, path)
    stmt = block[at]
    if not isinstance(stmt, Write):
        stmts = (stmt.replace(value=value),)
    elif isinstance(value, Var):
        stmts = (stmt.replace(values=(value.name,)),)
    else:
        (name,) = _fresh(body, rng)
        stmts = (Assign(name, value), stmt.replace(values=(name,)))
    return _with_block(body, path, (*block[:at], *stmts, *block[at + 1 :]))


def _without_unread(body: Body, name: str | None) -> Body:
    """``body`` without the value ``name``, where nothing reads it."""
    if name is None or name in body.ssa_uses:
        return body
    for path, block in _blocks(body):
        kept = [stmt for stmt in block if not (isinstance(stmt, (Assign, Let)) and stmt.name == name)]
        if len(kept) < len(block):
            return _with_block(body, path, kept)
    return body


def _respelled(body: Body, rng: Random, rule: Rule) -> Body | None:
    """``body`` with one expression of a value in another spelling of ``rule``. The rule reads an operation as it stands,
    and with one named operand written in where that gives another spelling. An infinity stays as it is: a sum may hold it,
    and nothing may scale it."""
    found = []
    for path, at, value, named in _valued(body):
        for place, part in _parts(value):
            if not part.free_vars() and not all(_is_number(number) for number in part.subterms() if isinstance(number, Literal)):
                continue
            plain = [other for other in rule(part) if other != part]
            found += [(path, at, _with_part(value, place, other), None) for other in plain]
            for name in sorted({operand.name for operand in part.operands if isinstance(operand, Var)} & named.keys()):
                written = {name: named[name]}
                known = [part.substitute(written), *(other.substitute(written) for other in plain)]
                opened = (other for other in rule(known[0]) if other not in known)
                found += [(path, at, _with_part(value, place, other), name) for other in opened]
    if not found:
        return None
    path, at, value, name = rng.choice(found)
    return _without_unread(_with_value(body, path, at, value, rng), name)


def _is(e: Expression, *operations: str) -> bool:
    return e.operation is not None and e.operation.name in operations


def _is_number(e: Expression) -> bool:
    """Whether ``e`` is a finite literal."""
    return isinstance(e, Literal) and math.isfinite(e.value)


def _negated(e: Expression) -> Expression:
    if _is(e, "negative"):
        return e.operands[0]
    return Literal(-e.value, e.dtype) if isinstance(e, Literal) else apply("negative", e)


def _scaled(scale: float, e: Expression) -> Expression:
    """``scale * e``, as one literal with the one ``e`` has where their product is exact."""
    literal, rest = Literal(1.0), (e,)
    if _is_number(e):
        literal, rest = e, ()
    elif _is(e, "multiply") and any(map(_is_number, e.operands)):
        literal, *rest = sorted(e.operands, key=lambda operand: not _is_number(operand))
    product = float(scale * literal.value)
    if not math.isfinite(product) or Fraction(product) != Fraction(scale) * Fraction(literal.value):
        return Literal(scale) * e
    if not rest:
        return Literal(product)
    return rest[0] if product == 1 else Literal(product) * rest[0]


# --- the order and the nesting of an operation -----------------------------------------------------------------------


def swap_two_operands(body: Body, rng: Random) -> Body | None:
    """``x + y`` is ``y + x``, and so for a product and a maximum."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "add", "multiply", "maximum"):
            yield apply(e.operation, *reversed(e.operands))

    return _respelled(body, rng, rule)


def nest_an_operation_the_other_way(body: Body, rng: Random) -> Body | None:
    """``(x + y) + z`` is ``x + (y + z)``, and so for a product and a maximum."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "add", "multiply", "maximum"):
            op, (left, right) = e.operation, e.operands
            if _is(left, op.name):
                yield apply(op, left.operands[0], apply(op, left.operands[1], right))
            if _is(right, op.name):
                yield apply(op, apply(op, left, right.operands[0]), right.operands[1])

    return _respelled(body, rng, rule)


# --- scales and signs ------------------------------------------------------------------------------------------------


def move_a_scale_between_a_sum_and_its_terms(body: Body, rng: Random) -> Body | None:
    """``2 * (x + y)`` is ``2 * x + 2 * y``. So any sum is twice the sum of the halves of its terms."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "add", "subtract"):
            for scale in (2.0, 0.5):
                yield Literal(scale) * apply(e.operation, *(_scaled(1 / scale, term) for term in e.operands))
            if all(_is(term, "multiply") and _is_number(term.operands[0]) for term in e.operands):
                (one, x), (other, y) = (term.operands for term in e.operands)
                if one == other:
                    yield one * apply(e.operation, x, y)
        if _is(e, "multiply"):
            for scale, total in (e.operands, e.operands[::-1]):
                if _is_number(scale) and _is(total, "add", "subtract"):
                    yield apply(total.operation, *(scale * term for term in total.operands))

    return _respelled(body, rng, rule)


def move_a_sign_between_a_sum_and_its_terms(body: Body, rng: Random) -> Body | None:
    """``-(x - y)`` is ``y - x``, and ``-(x + y)`` is ``-x - y``."""

    def rule(e: Expression) -> Iterator[Expression]:
        total = e.operands[0] if _is(e, "negative") else e
        if _is(total, "add", "subtract"):
            x, y = total.operands
            other = y - x if _is(total, "subtract") else _negated(x) - y
            yield other if total is not e else apply("negative", other)

    return _respelled(body, rng, rule)


def move_a_scale_in_a_product(body: Body, rng: Random) -> Body | None:
    """``2 * (x * y)`` is ``(2 * x) * y`` and ``x * (2 * y)``. So one factor may be doubled where another is halved."""

    def rule(e: Expression) -> Iterator[Expression]:
        if not _is(e, "multiply"):
            return
        x, y = e.operands
        for scale in (2.0, 0.5):
            yield _scaled(scale, x) * _scaled(1 / scale, y)
        for scale, product in ((x, y), (y, x)):
            if _is_number(scale) and _is(product, "multiply"):
                a, b = product.operands
                yield (scale * a) * b
                yield a * (scale * b)
            if _is(scale, "multiply") and _is_number(scale.operands[0]) and not _is_number(product):
                literal, rest = scale.operands
                yield literal * (rest * product)
                yield rest * (literal * product)

    return _respelled(body, rng, rule)


def move_a_sign_in_a_product(body: Body, rng: Random) -> Body | None:
    """``-(x * y)`` is ``-x * y``, and ``x * y`` is ``-x * -y``."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "negative") and _is(e.operands[0], "multiply"):
            x, y = e.operands[0].operands
            yield _negated(x) * y
            yield x * _negated(y)
        if _is(e, "multiply"):
            x, y = e.operands
            yield _negated(x) * _negated(y)
            if _is(x, "negative") or _is(y, "negative"):
                unsigned = (operand.operands[0] if _is(operand, "negative") else operand for operand in e.operands)
                product = apply("multiply", *unsigned)
                yield product if _is(x, "negative") and _is(y, "negative") else apply("negative", product)

    return _respelled(body, rng, rule)


def write_a_difference_as_a_sum(body: Body, rng: Random) -> Body | None:
    """``x - y`` is ``x + -y``."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "subtract"):
            yield e.operands[0] + _negated(e.operands[1])
        if _is(e, "add"):
            for x, y in (e.operands, e.operands[::-1]):
                if _is(y, "negative") or (_is_number(y) and y.value < 0):
                    yield x - _negated(y)

    return _respelled(body, rng, rule)


def write_a_sign_as_a_scale(body: Body, rng: Random) -> Body | None:
    """``-x`` is ``-1.0 * x``."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "negative"):
            yield Literal(-1.0) * e.operands[0]
        if _is(e, "multiply"):
            yield from (_negated(x) for one, x in (e.operands, e.operands[::-1]) if _is_number(one) and one.value == -1)

    return _respelled(body, rng, rule)


# --- numbers ---------------------------------------------------------------------------------------------------------


def write_a_whole_number_with_or_without_a_point(body: Body, rng: Random) -> Body | None:
    """``2 * x`` is ``2.0 * x``. A sign is a whole number too: ``-x`` is ``-1 * x``. The number stands beside a value, so
    no operation is left with whole numbers alone."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "negative"):
            yield Literal(-1, "int") * e.operands[0]
        if _is(e, "add", "subtract", "multiply", "maximum") and e.free_vars():
            for at, operand in enumerate(e.operands):
                if _is_number(operand) and operand.value == int(operand.value) and abs(operand.value) < 2**20:
                    whole = Literal(int(operand.value), "int")
                    yield _with_part(e, (at,), Literal(float(operand.value)) if operand.dtype == "int" else whole)

    return _respelled(body, rng, rule)


def compute_a_number_from_two(body: Body, rng: Random) -> Body | None:
    """``0.5`` is ``0.25 + 0.25``, ``2.0 * 0.25`` and ``1.0 / 2.0``: an operation on literals is its value."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is_number(e) and e.dtype == "float" and Fraction(e.value / 2) * 2 == Fraction(e.value):
            half, twice = Literal(e.value / 2), Literal(e.value * 2)
            yield from (half + half, Literal(2.0) * half, twice / Literal(2.0))

    return _respelled(body, rng, rule)


def split_a_value_into_like_terms(body: Body, rng: Random) -> Body | None:
    """``x`` is ``0.5 * x + 0.5 * x`` and ``2.0 * x - x``, and ``x + x`` is ``2.0 * x``."""

    def rule(e: Expression) -> Iterator[Expression]:
        yield Literal(0.5) * e + Literal(0.5) * e
        yield Literal(2.0) * e - e
        if _is(e, "add") and e.operands[0] == e.operands[1]:
            yield Literal(2.0) * e.operands[0]

    return _respelled(body, rng, rule)


def add_zero(body: Body, rng: Random) -> Body | None:
    """``x`` is ``x + 0.0``."""
    return _respelled(body, rng, lambda e: (e + Literal(0.0),))


def multiply_by_one(body: Body, rng: Random) -> Body | None:
    """``x`` is ``1.0 * x``."""
    return _respelled(body, rng, lambda e: (Literal(1.0) * e,))


def take_the_maximum_with_minus_infinity(body: Body, rng: Random) -> Body | None:
    """``x`` is ``maximum(x, -inf)``."""
    return _respelled(body, rng, lambda e: (apply("maximum", e, Literal(-math.inf)),))


# --- names -----------------------------------------------------------------------------------------------------------


def name_a_part(body: Body, rng: Random) -> Body | None:
    """An operation or a number in a value is a value of its own, computed ahead of the statement that reads it."""
    found = [
        (path, at, value, place, part)
        for path, at, value, _ in _valued(body)
        for place, part in _parts(value)
        if part.free_vars() and part.operands or (_is_number(part) and part.dtype == "float")
    ]
    if not found:
        return None
    path, at, value, place, part = rng.choice(found)
    (name,) = _fresh(body, rng)
    block = _block_at(body, path)
    named = block[at].replace(value=_with_part(value, place, Var(name)))
    return _with_block(body, path, (*block[:at], Assign(name, part), named, *block[at + 1 :]))


def bind_a_number_by_a_let(body: Body, rng: Random) -> Body | None:
    """A number in a value is bound by a ``let`` at the head of the kernel."""
    (name,) = _fresh(body, rng)
    found = [
        (path, at, _with_part(value, place, Var(name)), part)
        for path, at, value, _ in _valued(body)
        for place, part in _parts(value)
        if _is_number(part) and part.dtype == "float"
    ]
    if not found:
        return None
    path, at, value, number = rng.choice(found)
    return Body((Let(name, number, "f32"), *_with_value(body, path, at, value, rng)))


def write_a_name_into_its_readers(body: Body, rng: Random) -> Body | None:
    """A named value is written into every expression that reads it, and is named no more where no store reads it."""
    found = [
        (path, at)
        for path, block in _blocks(body)
        for at, stmt in enumerate(block)
        if isinstance(stmt, (Assign, Let))
        and any(stmt.name in reader.value.free_vars() for reader in Body(block[at + 1 :]).iter() if isinstance(reader, (Assign, Accum)))
    ]
    if not found:
        return None
    path, at = rng.choice(found)
    block = _block_at(body, path)
    named = block[at]

    def written(stmt: Statement) -> Statement:
        return stmt.replace(value=stmt.value.substitute({named.name: named.value})) if isinstance(stmt, (Assign, Accum)) else stmt

    return _without_unread(_with_block(body, path, (*block[: at + 1], *_each(block[at + 1 :], written))), named.name)


def _reads(stmts: Iterable[Statement], name: str) -> int:
    """How many times the statements read the value ``name``."""
    values = filter(None, map(_value, Body(stmts).iter()))
    return sum(part == Var(name) for value in values for part in value.subterms())


def _followed(
    body: Body, rng: Random, statements: tuple[type, ...], second: Callable[[Statement, dict[str, str]], Statement], staying: int
) -> Body | None:
    """``body`` with a second statement behind one of ``statements``, which gives the same results other names:
    ``second`` of the first one and the new name of each result. Some reads of one result take the new name, and at least
    ``staying`` keep the first."""
    found = [
        (path, at, name, reads)
        for path, block in _blocks(body)
        for at, stmt in enumerate(block)
        if isinstance(stmt, statements) and _is_computed(stmt)
        for name in sorted(_results(stmt))
        if (reads := _reads(block[at + 1 :], name)) > staying
    ]
    if not found:
        return None
    path, at, name, reads = rng.choice(found)
    block = _block_at(body, path)
    results = sorted(_results(block[at]))
    names = dict(zip(results, _fresh(body, rng, len(results)), strict=True))
    moved = set(rng.sample(range(reads), rng.randint(1, reads - staying)))
    picks = iter([n in moved for n in range(reads)])

    def renamed(e: Expression) -> Expression:
        if e == Var(name):
            return Var(names[name]) if next(picks) else e
        return e.with_children([renamed(operand) for operand in e.operands]) if e.operands else e

    def reader(stmt: Statement) -> Statement:
        if (value := _value(stmt)) is None:
            return stmt
        return stmt.replace(values=(renamed(value).name,)) if isinstance(stmt, Write) else stmt.replace(value=renamed(value))

    return _with_block(body, path, (*block[: at + 1], second(block[at], names), *_each(block[at + 1 :], reader)))


def give_a_value_a_second_name(body: Body, rng: Random) -> Body | None:
    """``y = x`` stands behind ``x``, and some reads of ``x`` are of ``y``."""

    def second(_: Statement, names: dict[str, str]) -> Statement:
        ((name, other),) = names.items()
        return Assign(other, Var(name))

    return _followed(body, rng, (Load, Assign, Let), second, staying=0)


def compute_a_value_twice(body: Body, rng: Random) -> Body | None:
    """A load, an assignment or a ``let`` stands twice under two names, and each is read."""
    return _followed(body, rng, (Load, Assign, Let), Statement.rename, staying=1)


def compute_a_reduction_twice(body: Body, rng: Random) -> Body | None:
    """The loop of a reduction stands twice, and both totals are read."""
    return _followed(body, rng, (Loop,), Statement.rename, staying=1)


def compute_a_value_nothing_reads(body: Body, rng: Random) -> Body | None:
    """A load, an assignment or a ``let`` stands a second time under a name nothing reads."""
    found = [(path, at) for path, block in _blocks(body) for at, stmt in enumerate(block) if isinstance(stmt, (Load, Assign, Let))]
    if not found:
        return None
    path, at = rng.choice(found)
    block = _block_at(body, path)
    copy = block[at].rename(dict(zip(block[at].defines(), _fresh(body, rng), strict=True)))
    return _with_block(body, path, (*block[: at + 1], copy, *block[at + 1 :]))


# --- the place of a statement ----------------------------------------------------------------------------------------


def _wait(one: Statement, other: Statement) -> bool:
    """Whether the order of the two is told: one reads what the other gives, or binds a name of it. Two updates of one
    reduction have no order."""
    gives, takes = _results(one), _results(other)
    told = gives & (free_names(other) | _bound((other,))) | takes & (free_names(one) | _bound((one,)))
    return bool(told - (gives & takes))


def move_a_statement(body: Body, rng: Random) -> Body | None:
    """A statement moves to another place of its block, past statements that do not wait on it."""
    found = []
    for path, block in _blocks(body):
        for at, stmt in enumerate(block):
            for step in (-1, 1):
                to = at + step
                while 0 <= to < len(block) and not _wait(stmt, block[to]):
                    found.append((path, at, to))
                    to += step
    if not found:
        return None
    path, at, to = rng.choice(found)
    stmts = list(_block_at(body, path))
    stmts.insert(to, stmts.pop(at))
    return _with_block(body, path, stmts)


def move_a_statement_out_of_a_loop(body: Body, rng: Random) -> Body | None:
    """A value or a reduction that reads nothing of the loop around it is computed ahead of the loop."""
    found = []
    for path, block in _blocks(body):
        for at, loop in enumerate(block):
            for inner, stmt in enumerate(loop.body if isinstance(loop, Loop) else ()):
                others = (*loop.body[:inner], *loop.body[inner + 1 :])
                of_the_loop = {loop.axis.name}.union(*map(_results, others))
                rest = (*block[:at], *others, *block[at + 1 :])
                if others and _is_computed(stmt) and not free_names(stmt) & of_the_loop and not _results(stmt) & _bound(rest):
                    found.append((path, (*block[:at], stmt, loop.with_bodies((Body(others),)), *block[at + 1 :])))
    return _with_block(body, *rng.choice(found)) if found else None


def move_a_statement_into_a_loop(body: Body, rng: Random) -> Body | None:
    """A value or a reduction that only one loop reads is computed at each trip of it."""
    found = []
    for path, block in _blocks(body):
        for at, stmt in enumerate(block):
            readers = [to for to in range(at + 1, len(block)) if _results(stmt) & free_names(block[to])]
            if not _is_computed(stmt) or len(readers) != 1 or not isinstance(loop := block[readers[0]], Loop):
                continue
            if loop.axis.name not in _bound((stmt,)):
                inside = loop.with_bodies((Body((stmt, *loop.body)),))
                found.append((path, (*block[:at], *block[at + 1 : readers[0]], inside, *block[readers[0] + 1 :])))
    return _with_block(body, *rng.choice(found)) if found else None


# --- indices ---------------------------------------------------------------------------------------------------------


def _reindexed(body: Body, rng: Random, rule: Rule) -> Body | None:
    """``body`` with one expression of an index, or of the end of a range, in another spelling of ``rule``."""
    found = []
    for path, block in _blocks(body):
        for at, stmt in enumerate(block):
            for n, index in enumerate(stmt.expressions() if isinstance(stmt, (Load, Write, Loop)) else ()):
                found += [(path, at, n, _with_part(index, place, other)) for place, part in _parts(index) for other in rule(part)]
    if not found:
        return None
    path, at, n, index = rng.choice(found)
    block = _block_at(body, path)
    expressions = iter([index if m == n else e for m, e in enumerate(block[at].expressions())])
    return _with_block(body, path, (*block[:at], block[at].map_expressions(lambda _: next(expressions)), *block[at + 1 :]))


def swap_two_operands_of_an_index(body: Body, rng: Random) -> Body | None:
    """``4 * h + p`` is ``p + 4 * h`` and ``h * 4 + p``."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "add", "multiply"):
            yield apply(e.operation, *reversed(e.operands))

    return _reindexed(body, rng, rule)


def shift_an_index_and_back(body: Body, rng: Random) -> Body | None:
    """``i`` is ``i + 1 - 1``."""
    return _reindexed(body, rng, lambda e: (e + 1 - 1,) if e.free_vars() else ())


def write_a_remainder_by_its_quotient(body: Body, rng: Random) -> Body | None:
    """``i % 4`` is ``i - 4 * (i / 4)``."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "remainder"):
            of, by = e.operands
            yield of - by * (of / by)

    return _reindexed(body, rng, rule)


def write_a_quotient_by_twice_the_number(body: Body, rng: Random) -> Body | None:
    """``i / 4`` is ``(2 * i + 1) / 8``."""

    def rule(e: Expression) -> Iterator[Expression]:
        if _is(e, "divide"):
            of, by = e.operands
            yield (2 * of + 1) / (2 * by.value)

    return _reindexed(body, rng, rule)


# --- renaming --------------------------------------------------------------------------------------------------------


def _renamed(body: Body, rng: Random, names: Iterable[str]) -> Body | None:
    names = sorted(names)
    if not names:
        return None
    renames = dict(zip(names, _fresh(body, rng, len(names)), strict=True))
    return Body(stmt.rename(renames) for stmt in body)


def rename_values(body: Body, rng: Random) -> Body | None:
    """Every value has another name."""
    return _renamed(body, rng, body.defined)


def rename_loop_coordinates(body: Body, rng: Random) -> Body | None:
    """Every loop coordinate has another name."""
    return _renamed(body, rng, body.axis_names)


def rename_buffers(body: Body, rng: Random) -> tuple[Body, dict[str, str]]:
    """``body`` with another name for every buffer, and the new name of each given one.

    The table is the given one up to these names: it is equal once the respelled body has its first names back,
    ``respelled.rename_buffers({new: given for given, new in names.items()})``. The names stand in the text of a form as
    well, and the order of statements may follow them. So two forms are compared by the key of ``Body.identity``, which
    holds no buffer's name, and not as texts."""
    given = [name for names in body.buffers for name in names]
    names = dict(zip(given, _fresh(body, rng, len(given), letters=ascii_lowercase.upper()), strict=True))
    return body.rename_buffers(names), names


#: Every respeller here that keeps the table as it is.
RESPELLERS: list[Respeller] = [
    swap_two_operands,
    nest_an_operation_the_other_way,
    move_a_scale_between_a_sum_and_its_terms,
    move_a_sign_between_a_sum_and_its_terms,
    move_a_scale_in_a_product,
    move_a_sign_in_a_product,
    write_a_difference_as_a_sum,
    write_a_sign_as_a_scale,
    write_a_whole_number_with_or_without_a_point,
    compute_a_number_from_two,
    split_a_value_into_like_terms,
    add_zero,
    multiply_by_one,
    take_the_maximum_with_minus_infinity,
    name_a_part,
    bind_a_number_by_a_let,
    write_a_name_into_its_readers,
    give_a_value_a_second_name,
    compute_a_value_twice,
    compute_a_reduction_twice,
    compute_a_value_nothing_reads,
    move_a_statement,
    move_a_statement_out_of_a_loop,
    move_a_statement_into_a_loop,
    swap_two_operands_of_an_index,
    shift_an_index_and_back,
    write_a_remainder_by_its_quotient,
    write_a_quotient_by_twice_the_number,
    rename_values,
    rename_loop_coordinates,
]
