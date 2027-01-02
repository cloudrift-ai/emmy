"""Unroll loops of a kernel body: one copy of a loop's body per trip, the axis bound to the trip's value.

The one unroll of the kernel lowering. ``047_reuse_lane_loads`` calls it for the short lane loops whose loads it wants
in registers, ``117_unroll_loops`` for every loop a lowering site flagged. Copies of a loop inside the body that load a
cell in common are one loop (:func:`side_by_side`), here and wherever a tile or a reduce copies a body. The body's
optimization does the rest: it folds each copy's index and computes once what two copies share.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Sequence
from itertools import chain, count
from math import inf

from emmy.compiler.ir.expression import BinaryExpression, Expression, Interval, Literal, SimplifyCtx, Var, apply_binop
from emmy.compiler.ir.kernel.ir import Tile
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Accum, Assign, Body, Cond, Init, Let, Load, Loop, Select, Statement, Write, free_names
from emmy.compiler.target import FLAGGED_WHOLE

#: The target-neutral statements: they compute, load and store, and no thread waits on another at one.
NEUTRAL = (Load, Assign, Select, Accum, Write, Init, Let, Cond, Loop)


def trip_counts(loop: Statement, ctx: SimplifyCtx) -> tuple[int, int] | None:
    """The trips of ``loop`` that every thread runs and the most any thread runs, or ``None`` when no static number
    bounds them.

    A loop over a static extent with a static step and no early stop runs the trips its start leaves: the two
    counts are those of its largest and its smallest start under the ranges of ``ctx``. They are equal for a start of
    zero and for a lane index under a step the extent divides, and differ where the lanes share a row their count
    does not divide.
    """
    if not loop.axis.extent.is_static:
        return None
    extent = loop.axis.extent.as_static()
    start, step = _constant_walk(loop)
    at = start.range(ctx) if step is not None else None
    if at is None:
        return None
    every, most = (max(0, -(-(extent - first) // step)) for first in (at.hi, at.lo))
    return every, most


def _constant_walk(loop: Statement) -> tuple[Expression, int | None]:
    """``loop``'s start and its step, the step ``None`` unless it is a positive constant and the loop stops where
    its axis does."""
    start, end, step = loop.walk()
    constant = isinstance(step, Literal) and isinstance(step.value, int) and step.value >= 1 and end == loop.axis.extent_expression()
    return start, step.value if constant else None


def runtime_bound(loop: Statement) -> bool:
    """Whether only the launch knows how many trips ``loop`` runs: a symbolic extent, no early stop and a constant
    step. Such a loop takes its copies with a remainder (:func:`_runtime`)."""
    if loop.axis.extent.is_static:
        return False
    return _constant_walk(loop)[1] is not None


#: What ``copies`` reads and answers: a loop and its :func:`trip_counts` (``None`` for a :func:`runtime_bound` loop),
#: and the copies the loop takes, if any.
Copies = Callable[[Statement, tuple[int, int] | None], int | None]


def unroll_where(body: Body, copies: Copies) -> Body:
    """``body`` with every loop ``copies`` gives a number unrolled into that many copies of its body, innermost
    first. ``copies`` reads a loop and its :func:`trip_counts`, or ``None`` for a :func:`runtime_bound` loop; a number
    below the loop's trips keeps the loop, each of its trips running that many copies, and a runtime-bound loop keeps
    it with a remainder after it (:func:`_runtime`)."""
    return _walk(body, copies, SimplifyCtx.empty(), frozenset())


def side_by_side(copies: Sequence[Sequence[Statement]]) -> list[Statement]:
    """The ``copies`` of one body as one body, each copy with names of its own. The copies of a loop are one loop where
    each walks the same range and they load a cell in common: the thread walks the range once and loads the cell once.
    Loops with no such cell stay one for each copy, since one loop would remove no work. The statements between two
    loops that are joined stand copy by copy. A loop that runs at most ``FLAGGED_WHOLE`` trips, those of the loops
    inside it counted, stays one for each copy too: written out in full it walks nothing. The copies stand one after
    the other where one may read what another stores: the body holds more than :data:`NEUTRAL` statements, loads a
    buffer it stores, or stores one at two places."""
    stmts = tuple(Body(tuple(copies[0])).iter())
    stored = [stmt.output for stmt in stmts if isinstance(stmt, Write)]
    apart = len(set(stored)) == len(stored) and not any(isinstance(stmt, Load) and stmt.input in stored for stmt in stmts)
    if len({len(copy) for copy in copies}) == 1 and apart and all(isinstance(stmt, NEUTRAL) for stmt in stmts):
        return _joined(copies)
    return [stmt for copy in copies for stmt in copy]


def _joined(copies: Sequence[Sequence[Statement]], first: Sequence[dict[str, str]] = ()) -> list[Statement]:
    """:func:`side_by_side` where no copy reads what another stores, scope by scope. The loop says how many loops it
    stands for: copies that load the same cells throughout are one value, which the optimizer computes once. ``first``
    holds, for each copy, the names of its values that the first copy has too, and the first copy's name of each: loops
    that end at a position each copy loads walk one range."""
    first = [dict(names) for names in first] or [{} for _ in copies]
    out: list[Statement] = []
    since = 0
    for at, given in enumerate(zip(*copies, strict=True)):
        each = [stmt.rename(names) if names else stmt for stmt, names in zip(given, first, strict=True)]
        if isinstance(given[0], (Load, Assign, Let)):
            for names, stmt in zip(first, each, strict=True):
                own = dict(zip(stmt.defines(), given[0].defines(), strict=True))
                if stmt.rename(own) == given[0]:
                    names.update(own)
            continue
        if len(each) == 1 or not all(isinstance(stmt, Loop) and stmt.with_bodies((each[0].body,)) == each[0] for stmt in each):
            continue
        if _trips(each[0]) <= FLAGGED_WHOLE:
            continue
        loaded = [_cells(stmt) for stmt in each]
        if not frozenset.intersection(*loaded):
            continue
        out.extend(stmt for copy in copies for stmt in copy[since:at])
        body = Body(_joined([tuple(stmt.body) for stmt in given], first))
        out.append(each[0].replace(body=body, loops=each[0].loops * len(set(loaded))))
        since = at + 1
    out.extend(stmt for copy in copies for stmt in copy[since:])
    return out


def _trips(loop: Statement) -> float:
    """The trips ``loop`` and the loops inside it run in all, infinite where only the launch knows."""
    inner = sum(_trips(stmt) for stmt in _loops(loop.body))
    return loop.axis.extent.as_static() * max(1, inner) if loop.axis.extent.is_static else inf


def _loops(body: Body) -> Iterator[Statement]:
    """The loops of ``body`` that stand in no other loop of it."""
    for stmt in body:
        if isinstance(stmt, Loop):
            yield stmt
        else:
            for nested in stmt.nested():
                yield from _loops(nested)


def _cells(loop: Statement) -> frozenset:
    """The cells ``loop`` loads that move with it or with a loop inside it."""
    axes = {loop.axis.name} | loop.body.axis_names
    loads = (stmt for stmt in loop.body.iter() if isinstance(stmt, Load))
    return frozenset((load.input, load.index) for load in loads if any(axes & coord.free_vars() for coord in load.index))


def _walk(body: Body, copies: Copies, ctx: SimplifyCtx, outer: frozenset[str]) -> Body:
    outer = outer | {name for stmt in body for name in stmt.defines()}
    out: list[Statement] = []
    for stmt in body:
        looping = isinstance(stmt, Loop)
        inner = ctx
        if isinstance(stmt, Tile):
            for axis in stmt.axes:
                if axis.extent.is_static:
                    inner = inner.extend(axis.name, Interval(0, axis.extent.as_static() - 1))
        elif looping and stmt.axis.extent.is_static:
            start = stmt.walk()[0].range(ctx)
            if start is not None:
                inner = inner.extend(stmt.axis.name, Interval(start.lo, stmt.axis.extent.as_static() - 1))
        nested = stmt.nested()
        if nested:
            walked = stmt.with_bodies(tuple(_walk(b, copies, inner, outer) for b in nested))
            if looping and stmt.seed and _folds(walked) != _folds(stmt):
                # A loop seeds the folds that stand in its body, and the copies of a loop unrolled into it brought
                # theirs: it seeds its own ahead of itself, as a statement, and the copies keep the seed they had.
                out.extend(_seeds(stmt))
                walked = walked.replace(seed=False)
            stmt = walked
        counts = trip_counts(stmt, ctx) if looping else None
        n = copies(stmt, counts) if counts is not None or (looping and runtime_bound(stmt)) else None
        if n is None or (counts is None and n < 2):
            out.append(stmt)
        elif counts is None:
            out.extend(_runtime(stmt, n, outer))
        elif n < counts[1]:
            out.append(_stepped(stmt, n, outer))
        else:
            out.extend(_unroll(stmt, n, ctx, outer, {name for s in out for name in s.defines()}))
    return Body(out)


def _folds(loop: Statement) -> dict[str, Accum]:
    """The folds that stand in ``loop``'s body, the first of each carrier: the ones the loop seeds when it seeds."""
    folds: dict[str, Accum] = {}
    for stmt in loop.body:
        if isinstance(stmt, Accum):
            folds.setdefault(stmt.name, stmt)
    return folds


def _carried(loop: Statement) -> set[str]:
    """The carriers ``loop`` folds from trip to trip: those of its folds that no statement of its body seeds again.
    A carrier seeded in the body is each trip's own, and so each copy's."""
    return set(_folds(loop)) - {stmt.name for stmt in loop.body if isinstance(stmt, Init)}


def _together(loop: Statement, outer: Collection[str], copies: Sequence[Body]) -> list[Statement]:
    """The ``copies`` of ``loop``'s body as one body: :func:`side_by_side` where no trip reads what the trip before it
    folded, a carrier folded once a trip and read by nothing else, and else one after the other."""
    carried = _carried(loop)
    folded = [stmt.name for stmt in loop.body.iter() if isinstance(stmt, Accum) and stmt.name in carried]
    read = {name for stmt in loop.body for name in free_names(stmt) if not (isinstance(stmt, Accum) and stmt.name == name)}
    if loop.body.defined <= _own(loop, outer) | carried and len(folded) == len(carried) and not carried & read:
        return side_by_side(copies)
    return [stmt for copy in copies for stmt in copy]


def _seeds(loop: Statement) -> list[Statement]:
    """The seed of each carrier ``loop`` seeds, as the statement that stands ahead of it."""
    return [Init(name, fold.op.identity, dtype=fold.dtype) for name, fold in _folds(loop).items()] if loop.seed else []


def _unroll(loop: Statement, trips: int, ctx: SimplifyCtx, outer: Collection[str], taken: Collection[str]) -> list[Statement]:
    """``loop`` as ``trips`` copies of its body, each with the axis bound to its trip's value.

    A carrier the loop seeds is seeded once ahead of the copies, as the loop would have seeded it. A trip some
    threads do not run keeps the loop's bound as its guard, and a guard the trip's value decides under the ranges of
    ``ctx`` is dropped: the copy holds the branch taken. A name the body defines is each copy's own
    (``<name>__u<trip>``, and a number after it where ``taken``, the names its scope already holds, has that one: two
    loops of one scope may define the same names, each in its own). The exception is a name that stands outside the
    loop: a carrier, or storage a statement of ``outer`` (the names defined around the loop) declared and the body
    updates in place.
    """
    out = _seeds(loop)
    own = _own(loop, outer) - _carried(loop) - {seed.name for seed in out}
    tags = chain(("",), (f"_{n}" for n in count(1)))
    tag = next(t for t in tags if not any(f"{name}__u{trip}{t}" in taken for name in own for trip in range(trips)))
    start, step = _constant_walk(loop)
    whole = loop.range is None and loop.step is None  # every thread runs every trip, so no copy needs a guard
    made: list[Body] = []
    for trip in range(trips):
        at = Literal(trip, "int") if whole else BinaryExpression("+", start, Literal(trip * step, "int"))
        copy = _copy(loop, at, {name: f"{name}__u{trip}{tag}" for name in own})
        if not whole:
            copy = Body((Cond(BinaryExpression("<", at, loop.axis.extent.expression), copy),))
        made.append(_decided(copy, ctx))
    out.extend(_together(loop, outer, made))
    return out


def _stepped(loop: Statement, copies: int, outer: Collection[str]) -> Loop:
    """``loop`` stepping ``copies`` trips at a time: its body holds that many copies of the original, the ``n``-th at
    the axis ``n`` steps on. Every thread runs a number of trips ``copies`` divides, so no copy needs a guard. It says
    it is ``unrolled``, so whatever generates its code keeps it a loop."""
    start, step = _constant_walk(loop)
    own = _own(loop, outer) - _carried(loop)
    axis = Var(loop.axis.name)
    made = [_copy(loop, axis + Literal(n * step, "int"), {name: f"{name}__u{n}" for name in own}) for n in range(copies)]
    body = _together(loop, outer, made)
    return Loop.strided(axis=loop.axis, start=start, step=Literal(step * copies, "int"), body=Body(body), seed=loop.seed, unrolled=True)


def _runtime(loop: Statement, copies: int, outer: Collection[str]) -> list[Statement]:
    """A :func:`runtime_bound` ``loop`` as a loop stepping ``copies`` trips at a time, then the trips left, in the
    shape of NVIDIA's compilers for a loop unrolled at run time:

    - The loop runs ``copies`` copies of the body a trip, the ``n``-th at the axis ``n`` steps on, while that many
      trips are left (its early stop). It seeds what the loop seeds.
    - The trips left run as blocks of half as many copies, a quarter as many, and so on down to one, each where its
      bit of the count left is set. Past 8 copies the blocks stop at four, and the last three trips at most are a
      loop of one copy.
    - The blocks stand under the condition that the loop runs at all, where the count of trips is not negative.

    Each copy defines names of its own (``<name>__u<n>``, ``n`` counting every copy). Both loops say they are
    ``unrolled``, and the PTX compiler marks both ``nounroll``.
    """
    start, step = _constant_walk(loop)
    bound = loop.axis.extent.expression
    own = _own(loop, outer) - _carried(loop)
    serial = count()

    def copy(at: Expression) -> Body:
        n = next(serial)
        return _copy(loop, at, {name: f"{name}__u{n}" for name in own})

    def block(at: Expression) -> Body:
        # A copy outside the loop folds over no axis: the loop's leaves its folds before the axis is bound.
        alone = loop.replace(
            body=loop.body.map(lambda s: s.replace(axes=tuple(a for a in s.axes if a != loop.axis.name)) if isinstance(s, Accum) else s)
        )
        n = next(serial)
        return _copy(alone, at, {name: f"{name}__u{n}" for name in own})

    def lit(value: int) -> Literal:
        return Literal(value, "int")

    def binary(op: str, left: Expression, right: Expression) -> Expression:
        return BinaryExpression(op, left, right)

    axis = Var(loop.axis.name)
    stepping = Loop.strided(
        axis=loop.axis,
        start=start,
        step=lit(step * copies),
        end=binary("-", bound, lit(step * (copies - 1))),
        body=Body(_together(loop, outer, [copy(binary("+", axis, lit(n * step))) for n in range(copies)])),
        seed=loop.seed,
        unrolled=True,
    )
    span = binary("-", bound, start)
    trips = span if step == 1 else binary("/", binary("+", span, lit(step - 1)), lit(step))

    def at(trip: Expression) -> Expression:
        return binary("+", start, trip if step == 1 else binary("*", trip, lit(step)))

    blocks = [copies >> k for k in range(1, copies.bit_length())]
    looped = len(blocks) > 3
    left: list[Statement] = []
    for size in blocks[:2] if looped else blocks:
        done = binary("-", trips, binary("%", trips, lit(2 * size)))
        body = _together(loop, outer, [block(at(binary("+", done, lit(n)))) for n in range(size)])
        left.append(Cond(binary(">=", binary("%", trips, lit(2 * size)), lit(size)), Body(body)))
    if looped:
        done = binary("-", trips, binary("%", trips, lit(4)))
        left.append(Loop.strided(axis=loop.axis, start=at(done), step=lit(step), body=loop.body, seed=False, unrolled=True))
    return [stepping, Cond(binary("<", start, bound), Body(left))]


def _own(loop: Statement, outer: Collection[str]) -> set[str]:
    """The names ``loop``'s body defines that no statement around the loop does."""
    return loop.body.defined - set(outer)


def _copy(loop: Statement, at: Expression, rename: dict[str, str]) -> Body:
    """``loop``'s body with its axis bound to ``at`` and its own names renamed.

    The axis is an integer, so an operation the binding leaves over two integer literals is the integer one, and the
    copy folds it so (``1 / 5`` is ``0``). The body's optimization would fold a quotient of integer literals in a value
    field as the float one, and a select's predicate over coordinates is a value field."""
    bound = Body(stmt.rewrite(lambda name: rename.get(name, name), Sigma({loop.axis.name: at})) for stmt in loop.body)
    return bound.map(lambda stmt: stmt.map_expressions(lambda expression: expression.rebuild(_integer_folded)))


def _integer_folded(expression: Expression) -> Expression:
    """``expression`` folded when it is an integer operation over two integer literals."""
    if not (isinstance(expression, BinaryExpression) and expression.op in ("+", "-", "*", "/", "%")):
        return expression
    left, right = expression.left, expression.right
    if not all(isinstance(side, Literal) and side.dtype == "int" for side in (left, right)):
        return expression
    if expression.op in ("/", "%") and right.value == 0:
        return expression
    return Literal(apply_binop(expression.op, left.value, right.value), "int")


def _decided(body: Body, ctx: SimplifyCtx) -> Body:
    """``body`` with each guard the ranges of ``ctx`` decide replaced by the branch it takes."""
    out: list[Statement] = []
    for stmt in body:
        nested = stmt.nested()
        if nested:
            stmt = stmt.with_bodies(tuple(_decided(inner, ctx) for inner in nested))
        cond = stmt.cond.simplify(ctx) if isinstance(stmt, Cond) else None
        if isinstance(cond, Literal):
            out.extend(stmt.body if cond.value else stmt.else_body)
        else:
            out.append(stmt)
    return Body(out)
