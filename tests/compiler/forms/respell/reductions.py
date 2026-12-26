"""Respellers of reductions: rewrites of how a kernel spells a sum or a maximum, each of which keeps its table.

A respeller takes a kernel of the opset and a ``random.Random``, and gives the kernel spelled another way, or ``None``
where the rewrite applies at no place of it. ``rng`` picks the place and whatever else is free, so one seed number gives
one spelling. :data:`RESPELLERS` lists them; the name of each says what it does.

Each is written for one place: a loop that starts reductions, among the statements beside it. All of them rest on one
law, that a reduction is its operation over its trips, and that a sum and a maximum have no order and no nesting. The
two that move a literal rest on the law that a scale goes into a sum.

Under a range, such as the causal mask, the number of trips is another at every row. A rewrite applies there where it
needs no trip that some row does not have. Four never do. A whole unroll would need as many operands as the row has
trips, another first trip a remainder by that number, and digits or groups of trips a last loop that is cut short. The
opset has no spelling for these.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property, partial, reduce, wraps
from itertools import count, product
from random import Random

from frozendict import frozendict

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import Expression, Literal, SimplifyCtx, Var, affine_form, affine_sum, apply
from emmy.compiler.ir.stmt import Accum, Assign, Body, Loop, Statement, Write

Block = tuple[Statement, ...]
Respeller = Callable[[Body, Random], Body | None]

RESPELLERS: list[Respeller] = []


# --- a place in a kernel ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Site:
    """A loop that starts reductions, with the statements ahead of it and behind it, under the loops ``around``."""

    before: Block
    loop: Loop
    after: Block
    around: tuple[Loop, ...]
    fresh: Callable[[str], str]
    rng: Random

    @property
    def axis(self) -> str:
        return self.loop.axis.name

    @property
    def size(self) -> int:
        return self.loop.axis.extent.as_static()

    @property
    def end(self) -> Expression:
        return _end(self.loop)

    @property
    def trips(self) -> int | None:
        """How many trips the loop takes, where every row takes as many."""
        return None if self.end.free_vars() else int(self.end.eval({}))

    @property
    def first_trips(self) -> int:
        """How many trips can be taken off the loop: at least one is left where the number of trips is one number, and
        under a range every row has those taken."""
        if self.trips is not None:
            return self.trips - 1
        read = [loop.axis for loop in self.around if loop.axis.name in self.end.free_vars()]
        places = product(*(range(axis.extent.as_static()) for axis in read))
        return min(int(self.end.eval(dict(zip((axis.name for axis in read), place, strict=True)))) for place in places)

    @cached_property
    def totals(self) -> dict[str, Accum]:
        """The reductions the loop starts, by name."""
        return {stmt.name: stmt for stmt in _folds(self.loop)}

    def shuffled(self) -> list[str]:
        """The names of the totals, in an order ``rng`` picks."""
        return self.rng.sample(list(self.totals), len(self.totals))

    def digit(self) -> int | None:
        """A size the number of trips is a whole multiple of, that is neither one nor all of them."""
        sizes = [size for size in range(2, self.trips or 0) if self.trips % size == 0]
        return self.rng.choice(sizes) if sizes else None

    def moved(self, trip: Callable[[Var], Expression]) -> Block:
        """The body of the loop, where the trip ``k`` does what the trip ``trip(k)`` did."""
        at = {self.axis: trip(Var(self.axis))}
        return _rewritten(self.loop.body, lambda e: e.substitute(at))

    def walk(self, end: Expression, size: int, trip: Callable[[Var], Expression]) -> tuple[Loop, dict[str, Expression]]:
        """A copy of the loop from zero to ``end``, where the trip ``k`` does what the trip ``trip(k)`` did. Every name in
        it is new. With it, what it gives each total."""
        axis = self.fresh(self.axis)
        body, names = _copied(self.moved(trip), self.fresh, {self.axis: axis})
        return _loop(axis, end, size, body), {name: Var(names[name]) for name in self.totals}

    def trip(self, at: Expression) -> tuple[Block, dict[str, Expression]]:
        """The one trip ``at`` of the loop, as statements that stand in no loop. Every name in it is new. With it, what
        it gives each total."""
        body, names = _copied(self.moved(lambda k: at), self.fresh)
        given = {names[name]: Var(names[name]) for name in self.totals}

        def alone(stmt: Statement) -> Block:
            if isinstance(stmt, Accum) and stmt.axes == (self.axis,):
                given[stmt.name] = stmt.value
                return ()
            return (stmt,)

        body = _over(_each(body, alone), {self.axis: ()})
        started = tuple(stmt.replace(seed=True) if isinstance(stmt, Loop) else stmt for stmt in body)
        return started, {name: given[names[name]] for name in self.totals}

    def combined(self, parts: Iterable[dict[str, Expression]]) -> dict[str, Expression]:
        """Each total of the loop, from the ``parts`` it was cut into."""
        parts = list(parts)
        return {name: reduce(partial(apply, total.op.name), (part[name] for part in parts)) for name, total in self.totals.items()}

    def with_total(self, name: str, *stmts: Statement) -> Loop:
        """The loop with ``stmts`` where it folds its total ``name``, and without what nothing in it reads then."""
        body = Body(_each(self.loop.body, lambda stmt: stmts if isinstance(stmt, Accum) and stmt.name == name else (stmt,)))
        loop = self.loop.replace(body=body)
        return loop.replace(body=body.pruned(tuple(stmt.name for stmt in _folds(loop))))

    def replaced(self, *stmts: Statement) -> Block:
        return (*self.before, *stmts, *self.after)


def _folds(loop: Loop) -> list[Accum]:
    """The reductions ``loop`` folds: where it starts any at all, it starts these."""
    return [stmt for stmt in loop.body.iter() if isinstance(stmt, Accum) and loop.axis.name in stmt.axes]


def _reduces(stmt: Statement) -> bool:
    """Whether ``stmt`` is a loop that starts reductions, each folded by one statement, and stores nothing."""
    if not isinstance(stmt, Loop) or not stmt.seed or any(isinstance(inner, Write) for inner in stmt.body.iter()):
        return False
    names = [fold.name for fold in _folds(stmt)]
    return bool(names) and len(names) == len(set(names))


def _copied(block: Block, fresh: Callable[[str], str], names: Mapping[str, str] = frozendict()) -> tuple[Block, dict[str, str]]:
    """``block`` with a new name for each value and each loop in it, and those of ``names``. With it, all the names."""
    names = dict(names)
    for stmt in Body(block).iter():
        for name in (stmt.axis.name,) if isinstance(stmt, Loop) else stmt.defines():
            if name not in names:
                names[name] = fresh(name)
    return tuple(stmt.rename(names) for stmt in block), names


def _alone(loop: Loop, totals: Iterable[str], fresh: Callable[[str], str], axis: str) -> Loop:
    """A copy of ``loop`` over ``axis`` that folds ``totals`` alone, each under its name. Any other name in it is new."""
    kept = {name: name for name in totals}
    body, _ = _copied(tuple(loop.body.pruned(tuple(kept))), fresh, {**kept, loop.axis.name: axis})
    return _loop(axis, _end(loop), loop.axis.extent.as_static(), body)


def _assigned(values: dict[str, Expression]) -> Block:
    return tuple(Assign(name, value) for name, value in values.items())


def _over(block: Block, axes: Mapping[str, tuple[str, ...]]) -> Block:
    """``block`` with each loop a reduction folds replaced by the loops ``axes`` gives for it."""

    def moved(stmt: Statement) -> Block:
        if not isinstance(stmt, Accum):
            return (stmt,)
        return (stmt.replace(axes=tuple(new for axis in stmt.axes for new in axes.get(axis, (axis,)))),)

    return _each(block, moved)


def _end(loop: Loop) -> Expression:
    return _whole(loop.axis.extent.as_static()) if loop.range is None else loop.range[1]


def _whole(value: int) -> Literal:
    return Literal(value, "int")


def _simple(e: Expression) -> Expression:
    """An index with its integers folded: ``i + 1 - 1`` is ``i``."""
    match affine_form(e, sorted(e.free_vars())):
        case (Literal() as offset, terms):
            return affine_sum([(scale, Var(name)) for name, scale in terms.items()], offset.value, False)
    return e.simplify(SimplifyCtx())


def _loop(axis: str, end: Expression, size: int, body: Iterable[Statement], seed: bool = True) -> Loop:
    """A reduce loop from zero to ``end``, on an axis of ``size``."""
    end = _simple(end)
    return Loop(axis=Axis(axis, size), body=tuple(body), range=None if end == _whole(size) else (_whole(0), end), seed=seed)


def _each(block: Iterable[Statement], of: Callable[[Statement], Iterable[Statement]]) -> Block:
    """``block`` with every statement that is no loop replaced by what ``of`` gives for it."""
    return tuple(
        new for stmt in block for new in ((stmt.with_bodies((Body(_each(stmt.body, of)),)),) if isinstance(stmt, Loop) else of(stmt))
    )


def _rewritten(block: Iterable[Statement], of: Callable[[Expression], Expression]) -> Block:
    """``block`` with ``of`` applied to each expression in it, at any depth. The loops a reduction folds stay."""
    block = tuple(stmt.map_expressions(of) for stmt in block)
    return tuple(stmt.with_bodies((Body(_rewritten(stmt.body, of)),)) if isinstance(stmt, Loop) else stmt for stmt in block)


def _reads(block: Iterable[Statement], name: str) -> int:
    """How many statements of ``block`` read ``name``."""
    return sum(name in stmt.deps() for stmt in Body(tuple(block)).iter())


def _reader(site: Site, total: str) -> tuple[int, Assign] | None:
    """The one statement that reads ``total``, with its position behind the loop, where it names a value beside it."""
    for position, stmt in enumerate(site.after):
        if isinstance(stmt, Assign) and total in stmt.deps() and _reads(site.after, total) == 1:
            return position, stmt
    return None


def _operands(e: Expression, *operations: str) -> tuple[str, Expression, Expression] | None:
    """The operation of ``e`` and its two operands, where it is one of ``operations``."""
    operation = getattr(e.operation, "name", None)
    return (operation, *e.operands) if operation in operations and len(e.operands) == 2 else None


def _scaled(e: Expression) -> tuple[Literal, Expression] | None:
    """The literal and what it scales, where ``e`` is their product."""
    match _operands(e, "multiply"):
        case (_, Literal() as factor, value) | (_, value, Literal() as factor):
            return factor, value
    return None


def _term(site: Site, total: Accum) -> Expression:
    """What ``total`` folds, read through its name."""
    named = site.loop.body.definitions.get(total.value.name) if isinstance(total.value, Var) else None
    return named.value if isinstance(named, Assign) else total.value


def _inner(loop: Loop) -> Loop | None:
    """The loop that is all ``loop`` holds and that goes on with its reductions."""
    only = loop.body[0] if len(loop.body) == 1 else None
    return only if isinstance(only, Loop) and not only.seed else None


def _names(body: Body) -> Callable[[str], str]:
    """Gives a name no statement of ``body`` has, and never one name twice."""
    taken = {name for stmt in body for name in stmt._names()}

    def fresh(name: str) -> str:
        stem = re.sub(r"_\d+$", "", name)
        new = next(f"{stem}_{number}" for number in count(1) if f"{stem}_{number}" not in taken)
        taken.add(new)
        return new

    return fresh


def _places(block: Block, around: tuple[Loop, ...] = (), put: Callable[[Block], Body] = Body) -> Iterator[tuple]:
    """Each loop of ``block``, at any depth, that starts reductions and stores nothing: the block it stands in, its
    position there, the loops around it, and the kernel that holds another block in place of that one."""

    def inside(position: int, loop: Loop, body: Block) -> Body:
        return put((*block[:position], loop.with_bodies((Body(body),)), *block[position + 1 :]))

    for position, stmt in enumerate(block):
        if _reduces(stmt):
            yield block, position, around, put
        if isinstance(stmt, Loop):
            yield from _places(tuple(stmt.body), (*around, stmt), partial(inside, position, stmt))


def _respeller(rewrite: Callable[[Site], Block | None]) -> Respeller:
    """``rewrite`` at a place of the kernel that ``rng`` picks among those it applies to."""

    @wraps(rewrite)
    def respelled(body: Body, rng: Random) -> Body | None:
        fresh = _names(body)
        places = list(_places(tuple(body)))
        rng.shuffle(places)
        for block, position, around, put in places:
            new = rewrite(Site(block[:position], block[position], block[position + 1 :], around, fresh, rng))
            if new not in (None, block):
                return put(new)
        return None

    RESPELLERS.append(respelled)
    return respelled


# --- the trips of a reduction ----------------------------------------------------------------------------------------


@_respeller
def unroll_a_reduction(site: Site) -> Block | None:
    """Every trip is written out, and their sum or their maximum is one expression."""
    if not site.trips:
        return None
    trips = [site.trip(_whole(at)) for at in range(site.trips)]
    return site.replaced(*(stmt for body, _ in trips for stmt in body), *_assigned(site.combined(given for _, given in trips)))


@_respeller
def peel_first_trips(site: Site) -> Block | None:
    """The first one, two or three trips are written out, and the loop walks the rest."""
    if site.first_trips < 1:
        return None
    peeled = site.rng.randint(1, min(site.first_trips, 3))
    trips = [site.trip(_whole(at)) for at in range(peeled)]
    rest, totals = site.walk(site.end - _whole(peeled), site.size - peeled, lambda k: k + _whole(peeled))
    parts = [*(given for _, given in trips), totals]
    return site.replaced(*(stmt for body, _ in trips for stmt in body), rest, *_assigned(site.combined(parts)))


@_respeller
def split_a_reduction(site: Site) -> Block | None:
    """One loop walks the first trips and another the rest. The halves are as likely as any other two parts, since two
    loops of one size can be put together again. Under a range the part of a fixed size is the first or the last."""
    if site.first_trips < 1:
        return None
    fixed = site.rng.randint(1, site.first_trips)
    if site.trips is not None and site.trips % 2 == 0 and site.rng.random() < 0.5:
        fixed = site.trips // 2
    rest = _simple(site.end - _whole(fixed))
    if site.rng.random() < 0.5:
        loops = [site.walk(_whole(fixed), fixed, lambda k: k), site.walk(rest, site.size - fixed, lambda k: k + _whole(fixed))]
    else:
        loops = [site.walk(rest, site.size - fixed, lambda k: k), site.walk(_whole(fixed), fixed, lambda k: k + rest)]
    return site.replaced(*(loop for loop, _ in loops), *_assigned(site.combined(totals for _, totals in loops)))


@_respeller
def walk_a_reduction_backwards(site: Site) -> Block:
    """The first trip is the last one."""
    last = _simple(site.end - _whole(1))
    return site.replaced(site.loop.replace(body=site.moved(lambda k: last - k)))


@_respeller
def start_a_reduction_at_another_trip(site: Site) -> Block | None:
    """The walk starts at a later trip, and goes on with the first one behind the last."""
    if site.trips is None or site.trips < 2:
        return None
    first = _whole(site.rng.randint(1, site.trips - 1))
    return site.replaced(site.loop.replace(body=site.moved(lambda k: (k + first) % _whole(site.trips))))


@_respeller
def fold_several_trips_at_once(site: Site) -> Block | None:
    """A trip of the new loop folds the sum or the maximum of two or more trips of the old one that stand together."""
    if not (together := site.digit()):
        return None
    k = Var(axis := site.fresh(site.axis))
    trips = [site.trip(_simple(_whole(together) * k + _whole(at))) for at in range(together)]
    values = site.combined(given for _, given in trips)
    folds = (total.replace(value=values[name], axes=(axis,)) for name, total in site.totals.items())
    groups = site.trips // together
    return site.replaced(_loop(axis, _whole(groups), groups, (*(stmt for body, _ in trips for stmt in body), *folds)))


@_respeller
def fold_a_total_over_one_trip(site: Site) -> Block:
    """A total is folded once more, by a loop of one trip: in a sum, which starts from zero, or where the total is a
    maximum in a maximum, which starts from the number the total started from."""
    name = site.shuffled()[0]
    once, axis = site.fresh(name), site.fresh(site.axis)
    folds = {stmt.op.name for stmt in site.loop.body.iter() if isinstance(stmt, Accum) and stmt.name == name}
    fold = Accum(name=name, value=Var(once), op=ElementwiseImpl(site.rng.choice(sorted({"add"} | (folds & {"maximum"})))), axes=(axis,))
    return site.replaced(site.loop.rename({name: once}), _loop(axis, _whole(1), 1, (fold,)))


# --- the loops of a reduction ----------------------------------------------------------------------------------------


@_respeller
def cut_a_reduction_into_digits(site: Site) -> Block | None:
    """Two loops fold what one did: one over the high digit of the trip, and in it one over the low digit."""
    if not (low := site.digit()):
        return None
    high = site.trips // low
    i, j = site.fresh(site.axis), site.fresh(site.axis)
    body = _over(site.moved(lambda k: _whole(low) * Var(i) + Var(j)), {site.axis: (i, j)})
    return site.replaced(_loop(i, _whole(high), high, (_loop(j, _whole(low), low, body, seed=False),)))


@_respeller
def join_the_digits_of_a_reduction(site: Site) -> Block | None:
    """One loop folds what two loops, the one in the other, folded at once."""
    inner = _inner(site.loop)
    if inner is None or not site.trips or _end(inner).free_vars():
        return None
    low, name = int(_end(inner).eval({})), site.fresh(site.axis)
    k, digits = Var(name), {site.axis, inner.axis.name}
    at = {site.axis: k / _whole(low), inner.axis.name: k % _whole(low)}

    def joined(e: Expression) -> Expression:
        return _simple(e.substitute(at)) if e.free_vars() & digits else e

    body = _over(inner.body, {site.axis: (name,), inner.axis.name: ()})
    trips = site.trips * low
    return site.replaced(_loop(name, _whole(trips), trips, _rewritten(body, joined)))


@_respeller
def swap_the_loops_of_a_reduction(site: Site) -> Block | None:
    """Of two loops that fold at once, the inner one is the outer one."""
    inner = _inner(site.loop)
    if inner is None or site.axis in _end(inner).free_vars():
        return None
    return site.replaced(inner.replace(seed=True, body=(site.loop.replace(seed=False, body=inner.body),)))


@_respeller
def fold_an_inner_loop_first(site: Site) -> Block | None:
    """Of two loops that fold at once, the inner one gives a total of its own, and the outer one folds those."""
    inner = _inner(site.loop)
    if inner is None:
        return None
    names = {name: site.fresh(name) for name in site.totals}
    totals = _over(inner.body, {site.axis: ()})
    folds = (total.replace(name=name, value=Var(names[name]), axes=(site.axis,)) for name, total in site.totals.items())
    first = inner.replace(seed=True, body=tuple(stmt.rename(names) for stmt in totals))
    return site.replaced(site.loop.replace(body=(first, *folds)))


@_respeller
def fold_an_inner_loop_at_once(site: Site) -> Block | None:
    """A reduction of the totals of an inner loop folds the trips of that loop itself."""
    beside = {stmt.value.name: stmt for stmt in site.loop.body if isinstance(stmt, Accum) and isinstance(stmt.value, Var)}
    for inner in filter(_reduces, site.loop.body):
        ops = {fold.name: fold.op for fold in _folds(inner)}
        if any(name not in beside or beside[name].op != op or _reads(site.loop.body, name) > 1 for name, op in ops.items()):
            continue
        folded = {name: beside[name].name for name in ops}
        body = _over(inner.body, {inner.axis.name: (site.axis, inner.axis.name)})
        at_once = inner.replace(seed=False, body=tuple(stmt.rename(folded) for stmt in body))
        kept = (stmt for stmt in site.loop.body if not any(stmt is beside[name] for name in ops))
        return site.replaced(site.loop.replace(body=tuple(at_once if stmt is inner else stmt for stmt in kept)))
    return None


# --- two reductions --------------------------------------------------------------------------------------------------


@_respeller
def put_two_reductions_in_two_loops(site: Site) -> Block | None:
    """One of the reductions a loop folds is folded by a loop of its own, ahead of the others or behind them."""
    if len(site.totals) < 2:
        return None
    first, *others = site.shuffled()
    parts = site.rng.sample([[first], others], 2)
    return site.replaced(*(_alone(site.loop, part, site.fresh, site.fresh(site.axis)) for part in parts))


@_respeller
def put_two_reductions_in_one_loop(site: Site) -> Block | None:
    """One loop folds what two loops of one range folded, where neither they nor what stands between them waits on the
    first of the two."""
    for position, other in enumerate(site.after):
        if any(name in stmt.deps() for name in site.totals for stmt in Body((other,)).iter()):
            return None
        if _reduces(other) and (_end(other), other.axis.extent) == (site.end, site.loop.axis.extent):
            axis = site.fresh(site.axis)
            one, two = (_alone(loop, [fold.name for fold in _folds(loop)], site.fresh, axis) for loop in (site.loop, other))
            both = one.replace(body=(*one.body, *two.body))
            return (*site.before, *site.after[:position], both, *site.after[position + 1 :])
    return None


@_respeller
def fold_the_parts_of_a_term_apart(site: Site) -> Block | None:
    """A sum of ``x + y`` or of ``x - y`` is a sum of ``x`` and a sum of ``y``, and so for a maximum."""
    for name in site.shuffled():
        total = site.totals[name]
        parts = _operands(_term(site, total), *(("add", "subtract") if total.op.name == "add" else ("maximum",)))
        if parts is None:
            continue
        operation, x, y = parts
        a, b = site.fresh(name), site.fresh(name)
        loop = site.with_total(name, total.replace(name=a, value=x), total.replace(name=b, value=y))
        return site.replaced(loop, Assign(name, apply(operation, Var(a), Var(b))))
    return None


@_respeller
def fold_two_totals_as_one(site: Site) -> Block | None:
    """Two sums that one loop folds and that are only added are one sum of ``x + y``, and so for a maximum."""
    for name in site.shuffled():
        total = site.totals[name]
        position, reader = _reader(site, name) or (0, None)
        parts = _operands(reader.value, "add", "subtract", "maximum") if reader else None
        if parts is None or not all(isinstance(part, Var) and part.name in site.totals for part in parts[1:]):
            continue
        operation, a, b = parts[0], parts[1].name, parts[2].name
        beside = [stmt for stmt in site.loop.body if isinstance(stmt, Accum) and stmt.name in (a, b)]
        if len(beside) < 2 or beside[0].op != beside[1].op or (operation == "maximum") != (total.op.name == "maximum"):
            continue
        if _reads(site.after, a) != 1 or _reads(site.after, b) != 1:
            continue
        value = {stmt.name: stmt.value for stmt in beside}
        one = beside[1].replace(name=site.fresh(reader.name), value=apply(operation, value[a], value[b]))
        body = [one if stmt is beside[1] else stmt for stmt in site.loop.body if stmt is not beside[0]]
        after = (*site.after[:position], *site.after[position + 1 :])
        return (*site.before, site.loop.replace(body=body), *(stmt.rename({reader.name: one.name}) for stmt in after))
    return None


# --- a literal factor ------------------------------------------------------------------------------------------------


@_respeller
def move_a_factor_into_a_sum(site: Site) -> Block | None:
    """What scaled a sum scales each of its terms."""
    for name in site.shuffled():
        total = site.totals[name]
        position, reader = _reader(site, name) or (0, None)
        scaled = _scaled(reader.value) if reader and total.op.name == "add" else None
        if scaled is None:
            continue
        term, whole = site.fresh("term"), site.fresh(reader.name)
        loop = site.with_total(name, Assign(term, scaled[0] * total.value), total.replace(name=whole, value=Var(term)))
        after = (*site.after[:position], *site.after[position + 1 :])
        return (*site.before, loop, *(stmt.rename({reader.name: whole}) for stmt in after))
    return None


@_respeller
def move_a_factor_out_of_a_sum(site: Site) -> Block | None:
    """What scaled each term of a sum scales the sum."""
    for name in site.shuffled():
        total = site.totals[name]
        scaled = _scaled(_term(site, total)) if total.op.name == "add" else None
        if scaled is not None:
            whole = site.fresh(name)
            loop = site.with_total(name, total.replace(name=whole, value=scaled[1]))
            return site.replaced(loop, Assign(name, scaled[0] * Var(whole)))
    return None
