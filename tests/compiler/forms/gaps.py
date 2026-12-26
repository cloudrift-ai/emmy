"""Known gaps of the normal form, set aside one by one, and the smallest kernel a failure shows on.

``test_one_table_one_form.py`` holds the normal form to the claim that one table has one form. Where it does not hold,
three things here make the failure readable:

- :func:`told_apart_by` names the known gaps that give two kernels of one table two forms. Each gap has a function that
  takes what the gap is about out of a kernel: it writes every number with a point, or every loop as its trips. Two
  kernels are told apart by the gaps it takes to give them one form. A pair no set of gaps explains is a new gap.
- :func:`law_of` names what a form with another table did to it.
- :func:`smallest` makes a kernel smaller for as long as it still fails in the same way.

A function that takes a gap out keeps what a kernel computes. So it can hide no wrong answer, only a second form.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from functools import cache, reduce
from itertools import combinations, count

from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import Expression, Literal, Var, apply
from emmy.compiler.ir.stmt import Accum, Assign, Body, Let, Load, Loop, Statement, Write, parse_body
from tests.compiler.forms import unroll
from tests.compiler.forms.kernels import STARTED
from tests.compiler.forms.respell.loops import _read_at
from tests.compiler.forms.unroll import Applied, OutsideOpset, Term, form, table

Block = tuple[Statement, ...]
#: A rewrite of one operation, given what each name in it stands for.
Rule = Callable[[Expression, dict[str, str]], Expression]


class Refused(Exception):
    """The normalizer gives a kernel no form: it raises or panics."""

    def __init__(self, kernel: Body, error: BaseException):
        super().__init__(f"{type(error).__name__}: {str(error)[:80]}")
        self.kernel = str(kernel)


def formed(kernel: Body) -> str:
    """The form of ``kernel``, or :class:`Refused`."""
    try:
        return form(kernel)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a panic of the extension is no Exception
        raise Refused(kernel, error) from error


# --- the values of a kernel ------------------------------------------------------------------------------------------


def _is(e: Expression, *operations: str) -> bool:
    return e.operation is not None and e.operation.name in operations


def _told(e: Expression, names: dict[str, str]) -> str:
    """``e`` with what each name stands for, so that it reads the same in two kernels that name their values apart."""
    return re.sub(r"[A-Za-z_]\w*", lambda name: f"<{names.get(name[0], name[0])}>", str(e))


def _names(body: Body) -> dict[str, str]:
    """What the name of each load and of each reduction stands for."""
    names: dict[str, str] = {}
    for stmt in body.iter():
        if isinstance(stmt, Load):
            place = (index if index.free_vars() else int(index.eval({})) for index in stmt.index)
            names[stmt.names[0]] = f"{stmt.input}[{', '.join(map(str, place))}]"
        elif isinstance(stmt, Accum):
            names[stmt.name] = f"{stmt.op.name} of {_told(stmt.value, names)}"
    return names


def _written_in(body: Body) -> Body:
    """``body`` with every named value written into its readers. A store reads a name of its own."""
    fresh = count()

    def write(block: Iterable[Statement], values: dict[str, Expression]) -> Iterator[Statement]:
        values = dict(values)
        for stmt in block:
            if isinstance(stmt, (Assign, Let)):
                values[stmt.name] = stmt.value.substitute(values)
            elif isinstance(stmt, Loop):
                yield stmt.replace(body=tuple(write(stmt.body, values)))
            elif isinstance(stmt, Accum):
                yield stmt.replace(value=stmt.value.substitute(values))
            elif isinstance(stmt, Write) and stmt.values[0] in values:
                name = f"stored{next(fresh)}"
                yield Assign(name, values[stmt.values[0]])
                yield stmt.replace(values=(name,))
            else:
                yield stmt

    return Body(write(body, {}))


def _each_operation(rule: Rule) -> Callable[[Body], Body]:
    """The rewrite of a kernel that applies ``rule`` to every operation of its values, the inner ones first."""

    def rewrite(body: Body) -> Body:
        body = _written_in(body)
        names = _names(body)

        def value(e: Expression) -> Expression:
            return rule(e.with_children([value(operand) for operand in e.operands]) if e.operands else e, names)

        return _each(body, lambda stmt: stmt.replace(value=value(stmt.value)) if isinstance(stmt, (Assign, Accum)) else stmt)

    return rewrite


def _each(block: Iterable[Statement], change: Callable[[Statement], Statement]) -> Body:
    """The statements with ``change`` applied to every one that is no loop."""
    return Body(stmt.replace(body=_each(stmt.body, change)) if isinstance(stmt, Loop) else change(stmt) for stmt in block)


def _joined(operation: str, parts: Iterable[Expression]) -> Expression:
    return reduce(lambda one, other: apply(operation, one, other), parts)


def _operands(e: Expression, operation: str) -> list[Expression]:
    """The operands of ``operation`` nested in any way."""
    return [part for operand in e.operands for part in _operands(operand, operation)] if _is(e, operation) else [e]


def _terms(e: Expression) -> list[tuple[float, Expression | None]]:
    """The terms of a sum, each with its number. The constant has no expression."""
    if isinstance(e, Literal):
        return [(e.value, None)]
    if _is(e, "add"):
        return [*_terms(e.operands[0]), *_terms(e.operands[1])]
    if _is(e, "subtract", "negative"):
        *kept, last = e.operands
        return [*(term for operand in kept for term in _terms(operand)), *((-number, part) for number, part in _terms(last))]
    if _is(e, "multiply"):
        for number, rest in (e.operands, e.operands[::-1]):
            if isinstance(number, Literal):
                return [(number.value * scale, part) for scale, part in _terms(rest)]
    return [(1, e)]


def _without_scale(e: Expression, names: dict[str, str]) -> tuple[float, Expression]:
    """The scale of a sum, which is the number of one of its terms, and the sum without it."""
    terms = _terms(e)
    scale = min(((_told(part, names), number) for number, part in terms if part is not None), default=("", 1))[1]
    if scale in (0, 1) or not math.isfinite(scale):
        return 1, e
    return scale, _joined("add", (_scaled(number / scale, part) for number, part in terms))


# --- what each gap is about, taken out -------------------------------------------------------------------------------


def _stores_in_order(body: Body) -> Body:
    """The stores of a block stand last in it, in the order of their places. A loop that only stores is one of them."""

    def order(block: Body) -> Body:
        block = [stmt.replace(body=order(stmt.body)) if isinstance(stmt, Loop) else stmt for stmt in block]
        stores = [stmt for stmt in block if _places(stmt) and not (isinstance(stmt, Loop) and _totals(stmt))]
        return Body((*(stmt for stmt in block if stmt not in stores), *sorted(stores, key=_places)))

    return order(body)


def _index(stmt: Load | Write) -> str:
    return ", ".join(map(str, stmt.index))


def _places(stmt: Statement) -> list[str]:
    """Where ``stmt`` stores, each of its loops named by its place among them."""
    axes = [loop.axis.name for loop in Body((stmt,)).iter() if isinstance(loop, Loop) and not _totals(loop)]
    stores = [f"{write.output} {_index(write)}" for write in Body((stmt,)).iter() if isinstance(write, Write)]
    return sorted(re.sub(r"\b[a-z]\w*", lambda name: f"<{axes.index(name[0])}>" if name[0] in axes else name[0], store) for store in stores)


def _with_a_point(e: Expression, names: dict[str, str]) -> Expression:
    """``2 * x`` is ``2.0 * x``, and so is ``x + x``, which the normal form writes as ``2 * x``."""
    if isinstance(e, Literal) and e.dtype == "int":
        return Literal(float(e.value))
    if not _is(e, "add"):
        return e
    like: dict[str, tuple[float, Expression | None]] = {}
    terms = _terms(e)
    for number, part in terms:
        told = "" if part is None else _told(part, names)
        like[told] = like.get(told, (0, part))[0] + number, part
    return e if len(like) == len(terms) else _joined("add", (_scaled(number, part) for number, part in like.values()))


def _scaled(number: float, part: Expression | None) -> Expression:
    if part is None:
        return Literal(float(number))
    return part if number == 1 else Literal(float(number)) * part


def _without_a_start(e: Expression, names: dict[str, str]) -> Expression:
    """``maximum(-1e+30, x)`` is ``x``: the number is what a reduction starts from."""
    if _is(e, "maximum"):
        for start, value in (e.operands, e.operands[::-1]):
            if isinstance(start, Literal) and -math.inf < start.value <= -STARTED:
                return value
    return e


def _flat(e: Expression, names: dict[str, str]) -> Expression:
    """A product and a maximum have one nesting, and one number at most."""
    if _is(e, "negative") and _is(e.operands[0], "multiply"):
        e = Literal(-1.0) * e.operands[0]
    if not _is(e, "multiply", "maximum"):
        return e
    operands = _operands(e, e.operation.name)
    numbers = [float(operand.value) for operand in operands if isinstance(operand, Literal)]
    rest = sorted((operand for operand in operands if not isinstance(operand, Literal)), key=lambda operand: _told(operand, names))
    if numbers:
        number = math.prod(numbers) if _is(e, "multiply") else max(numbers)
        if not rest or number != (1 if _is(e, "multiply") else -math.inf):
            rest = [Literal(number), *([_joined(e.operation.name, rest)] if rest else [])]
    return _joined(e.operation.name, rest)


def _without_a_repeat(e: Expression, names: dict[str, str]) -> Expression:
    """``maximum(maximum(x, y), y)`` is ``maximum(x, y)``."""
    if not _is(e, "maximum"):
        return e
    operands = _operands(e, "maximum")
    once = list({_told(operand, names): operand for operand in operands}.values())
    return e if len(once) == len(operands) else _joined("maximum", once)


def _sum_in_order(e: Expression, names: dict[str, str]) -> Expression:
    return _joined("add", sorted(_operands(e, "add"), key=lambda term: _told(term, names))) if _is(e, "add") else e


def _scale_ahead_of_a_product(e: Expression, names: dict[str, str]) -> Expression:
    """``(2 * x + 2 * y) * z`` is ``2 * ((x + y) * z)``."""
    if not _is(e, "multiply") or any(isinstance(operand, Literal) for operand in e.operands):
        return e
    scales, operands = zip(
        *(_without_scale(operand, names) if _is(operand, "add", "subtract") else (1, operand) for operand in e.operands), strict=True
    )
    return e if math.prod(scales) == 1 else Literal(float(math.prod(scales))) * (operands[0] * operands[1])


def _scale_behind_a_sum(body: Body) -> Body:
    """A sum over ``2 * x`` is twice the sum over ``x``."""
    body = _written_in(body)
    names = _names(body)

    def move(block: Body) -> Iterator[Statement]:
        for stmt in block:
            behind = []
            if isinstance(stmt, Loop):
                stmt = stmt.replace(body=tuple(move(stmt.body)))
                for total in _totals(stmt) if stmt.seed else ():
                    scale, value = _without_scale(total.value, names) if total.op.name == "add" else (1, total.value)
                    if scale != 1:
                        plain = total.replace(name=f"{total.name}_plain", value=value)
                        stmt = _each((stmt,), lambda inner, total=total, plain=plain: plain if inner == total else inner)[0]
                        behind.append(Assign(total.name, Literal(float(scale)) * Var(plain.name)))
            yield stmt
            yield from behind

    return Body(move(body))


def _totals(loop: Loop) -> list[Accum]:
    """The reductions ``loop`` folds."""
    return [stmt for stmt in loop.body.iter() if isinstance(stmt, Accum) and loop.axis.name in stmt.axes]


def _trips(loop: Loop) -> int | None:
    """How many trips ``loop`` takes, where every row takes as many."""
    if loop.range is None:
        return loop.axis.extent.as_static()
    return None if loop.range[1].free_vars() else int(loop.range[1].eval({}))


def _as_trips(storing: bool, folding: bool) -> Callable[[Body], Body]:
    """The rewrite that writes every loop as its trips: the loops that fold nothing where ``storing``, and those of a
    reduction where ``folding``."""

    def rewrite(body: Body) -> Body:
        fresh = (f"trip{number}" for number in count())

        def write(block: Iterable[Statement], named: dict[str, str], running: dict[str, str | None]) -> Iterator[Statement]:
            """The statements with their trips written out. ``named`` holds the new name of each value, and ``running``
            the last value of each reduction whose loop is written out, which is ``None`` ahead of its first trip."""
            for stmt in block:
                if isinstance(stmt, Loop):
                    totals = _totals(stmt)
                    if not (folding if totals else storing) or (trips := _trips(stmt)) is None:
                        yield stmt.replace(body=tuple(write(stmt.body, named, {} if stmt.seed else running)))
                        continue
                    started = {total.name: total.op.name for total in totals} if stmt.seed else {}
                    around = dict.fromkeys(started) if started else running
                    for trip in range(trips):
                        yield from write(_read_at(stmt.body, stmt.axis.name, Literal(trip, "int")), dict(named), around)
                    for name, operation in started.items():
                        named[name] = next(fresh)
                        nothing = Literal(0.0 if operation == "add" else -math.inf)
                        yield Assign(named[name], nothing if around[name] is None else Var(around[name]))
                elif isinstance(stmt, Accum):
                    value = stmt.value.substitute({name: Var(new) for name, new in named.items()})
                    if stmt.name in running:
                        ahead, running[stmt.name] = running[stmt.name], next(fresh)
                        yield Assign(running[stmt.name], value if ahead is None else apply(stmt.op, Var(ahead), value))
                    else:
                        yield stmt.replace(name=named.setdefault(stmt.name, next(fresh)), value=value)
                elif isinstance(stmt, Write):
                    yield stmt.replace(values=(named[stmt.values[0]],))
                else:
                    value = (
                        {"value": stmt.value.substitute({n: Var(new) for n, new in named.items()})}
                        if isinstance(stmt, (Assign, Let))
                        else {}
                    )
                    (name,) = stmt.defines()
                    named[name] = next(fresh)
                    yield stmt.rename({name: named[name]}).replace(**value)

        return Body(write(body, {}, {}))

    return rewrite


#: The known gaps, each with the function that takes out what it is about. The loops come last: a pair is told apart by
#: its loops only where no gap of its values says it.
GAPS: dict[str, Callable[[Body], Body]] = {
    "number": _each_operation(_with_a_point),
    "start": _each_operation(_without_a_start),
    "nesting": _each_operation(_flat),
    "repeat in a maximum": _each_operation(_without_a_repeat),
    "scale in a product": _each_operation(_scale_ahead_of_a_product),
    "scale of a sum": _scale_behind_a_sum,
    "loop": _as_trips(storing=True, folding=False),
    "reduction": _as_trips(storing=False, folding=True),
}


@cache
def _set_aside(given: str, gaps: tuple[str, ...]) -> frozenset[str]:
    """The form of ``given`` with ``gaps`` taken out of it, its stores in the order of their places.

    A loop written as its trips leaves them in the order of the walk, and the normal form may roll them again in that
    order. So their operands are put in one order, and each store that no loop holds is formed on its own."""
    kernels, values = [parse_body(given)], [gap for gap in GAPS if gap in gaps and gap not in ("loop", "reduction")]
    if len(values) < len(gaps):
        # Both kinds of loops at once: a range has a number of trips only once the loops around it are trips.
        (body,) = map(_as_trips(storing="loop" in gaps, folding="reduction" in gaps), kernels)
        body = _each_operation(_sum_in_order)(GAPS["nesting"](body))
        stores = [stmt for stmt in body if isinstance(stmt, Write)]
        kernels = [Body(stmt for stmt in body if stmt is kept or stmt not in stores).pruned(()) for kept in stores or [None]]
        values = list(dict.fromkeys([*values, "nesting"]))
    forms = set()
    for kernel in kernels:
        # Each time takes out what the time before put in: the normal form writes ``x + x`` as ``2 * x``.
        for _ in range(4):
            kernel = _stores_in_order(parse_body(formed(reduce(lambda body, gap: GAPS[gap](body), values, kernel))))
        forms.add(formed(kernel))
    return frozenset(forms)


def loses_a_start(normal: Body) -> bool:
    """Whether a loop goes on with a reduction that no loop around it starts."""
    return any(isinstance(loop, Loop) and not loop.seed and any(len(total.axes) == 1 for total in _totals(loop)) for loop in normal.iter())


def told_apart_by(one: Body, other: Body) -> tuple[str, ...] | None:
    """The known gaps that give two kernels of one table two forms, or ``None`` where they do not explain it.
    ``("stores",)`` says that only the order of the stores differs."""
    given, forms = (str(one), str(other)), (formed(one), formed(other))
    if any(loses_a_start(parse_body(text)) for text in forms):
        return ("a lost start",)

    def one_form(gaps: tuple[str, ...]) -> bool:
        return _set_aside(given[0], gaps) == _set_aside(given[1], gaps)

    if one_form(()):
        return ("stores",)
    # The loops that store are the last to blame where they are the same ones, and the first where they are not.
    stored = _stored(forms[0]) == _stored(forms[1])
    *values, storing, folding = GAPS
    ways = (*values, folding, storing) if stored else (*values, storing, folding)
    gaps = next(((gap,) for gap in ways if one_form((gap,))), tuple(GAPS))
    if not one_form(gaps):
        return None
    for gap in reversed(ways if len(gaps) > 1 else ()):
        if one_form(fewer := tuple(kept for kept in gaps if kept != gap)):
            gaps = fewer
    if stored:
        # The loops that store were written out for the sake of the reductions in them. With no reduction, each trip has
        # the same operands in both, and an index takes them from one trip to the next another way.
        rolled = (
            "reduction"
            if any(isinstance(loop, Loop) and _totals(loop) for text in forms for loop in parse_body(text).iter())
            else "pairing"
        )
        gaps = tuple(dict.fromkeys(rolled if gap == "loop" else gap for gap in gaps))
    return tuple(_way(gap, *forms) for gap in gaps)


def _stored(text: str) -> list[object]:
    """The trips of the loops that fold nothing and the places of the stores."""
    body = parse_body(text)
    return [sorted(_walks(body, folding=False)), sorted(filter(None, map(_places, body)))]


def _way(gap: str, one: str, other: str) -> str:
    """``gap`` with how the two forms differ by it. Of two nestings, one may be a recurrence. Two loops take other trips,
    or the same ones: under other loops, for other values, backwards or in another order."""
    if gap == "nesting" and (" = call " in one) != (" = call " in other):
        return "nesting as a recurrence"
    if gap not in ("loop", "reduction"):
        return gap
    folding, bodies = gap == "reduction", (parse_body(one), parse_body(other))
    walks = [_walks(body, folding) for body in bodies]
    if {*walks[0]} != {*walks[1]}:
        return f"{gap} in parts"
    loops = [
        sorted(str(stmt.axis.extent) for stmt in body.iter() if isinstance(stmt, Loop) and bool(_totals(stmt)) == folding)
        for body in bodies
    ]
    if len(walks[0]) != len(walks[1]) and not folding:
        return "loop for each store"
    if loops[0] != loops[1]:
        return f"{gap} in other loops"
    places = [[_index(stmt) for stmt in body.iter() if isinstance(stmt, (Load, Write))] for body in bodies]
    if folding and {*places[0]} == {*places[1]}:
        # The same loads over the same trips: there are more reductions, or a scale stands inside of one.
        totals = [sum(isinstance(stmt, Accum) for stmt in body.iter()) for body in bodies]
        return "reduction of each part" if totals[0] != totals[1] else "scale of a sum"
    turned = [[re.search(r"- ?(?:\d+ \* )?\(?a\d", place) is not None for place in read] for read in places]
    if len(turned[0]) != len(turned[1]):
        turned = [[sum(read)] for read in turned]
    return f"{gap} backwards" if turned[0] != turned[1] else f"{gap} in another order"


def _walks(body: Body, folding: bool, trips: int = 1) -> list[tuple[int, bool]]:
    """The trips of each innermost loop, those of the loops around it counted in, and whether a range ends it. Only the
    loops that fold are read, or only those that do not."""
    walks = []
    for loop in body:
        if isinstance(loop, Loop):
            own = trips * (loop.axis.extent.as_static() if bool(_totals(loop)) == folding else 1)
            inner = _walks(loop.body, folding, own)
            walks += inner or ([(own, loop.range is not None)] if bool(_totals(loop)) == folding else [])
    return walks


# --- a form with another table ---------------------------------------------------------------------------------------


def _by(laws: frozenset[str], term: Term, seen: dict[Term, Term]) -> Term:
    """``term``, by more ``laws`` than a table is compared by."""
    if term in seen:
        return seen[term]
    parts: list[tuple[unroll.Exact, Term]] = [(term.constant, unroll._number(1))]
    for atom, coefficient in term.atoms.items():
        if isinstance(atom, Applied):
            operands = [_by(laws, operand, seen) for operand in atom.operands]
            if atom.operation == "divide" and "quotient by a number" in laws and not operands[1].atoms and operands[1].constant:
                value = unroll._sum([(1 / operands[1].constant, operands[0])])
            elif atom.operation == "divide" and "quotient by a number" in laws and operands[0] == unroll._number(0):
                value = operands[0]
            elif atom.operation in ("multiply", "maximum"):
                operands = dict.fromkeys(operands) if "maximum(x, x)" in laws and atom.operation == "maximum" else operands
                value = reduce(unroll._OPERATIONS[atom.operation], operands)
            else:
                value = unroll._OPERATIONS[atom.operation](*operands)
        else:
            value = Term(type(term.atoms)({atom: Fraction(1)}))
        parts.append((coefficient, value))
    value = unroll._sum(parts)
    if "decimals" in laws:
        numbers = {atom: _rounded(coefficient) for atom, coefficient in value.atoms.items()}
        value = Term(type(term.atoms)(numbers), _rounded(value.constant))
    return seen.setdefault(term, value)


def _rounded(value: unroll.Exact) -> unroll.Exact:
    return value if isinstance(value, float) else Fraction(f"{float(value):.5g}")


#: What a normal form does to a table that no law of it says. ``start`` is no law: the number a maximum starts from is
#: kept as an operand.
LAWS = ("quotient by a number", "maximum(x, x)", "decimals")


def law_of(given: Body, normal: Body) -> str | None:
    """What makes the table of ``normal`` another one than the table of ``given``, or ``None`` where nothing known does."""
    want, got = table(given), table(GAPS["start"](normal))
    if want == got:
        return "start"
    for size in range(1, len(LAWS) + 1):
        for laws in map(frozenset, combinations(LAWS, size)):
            seen: dict[Term, Term] = {}
            if want.keys() == got.keys() and all(_by(laws, want[cell], seen) == _by(laws, got[cell], seen) for cell in want):
                return ", ".join(sorted(laws))
    return None


# --- the smallest kernel ---------------------------------------------------------------------------------------------


def smallest(given: Body, fails: Callable[[Body], bool]) -> Body:
    """The kernel of which no smaller one ``fails``, one step at a time. A kernel is smaller by its statements, then by
    its trips, then by its text."""

    def still(body: Body) -> bool:
        try:
            table(body)
            return fails(body)
        except (OutsideOpset, KeyError, Refused):
            return False

    while found := next((body for body in _smaller(given) if _measure(body) < _measure(given) and still(body)), None):
        given = found
    return given


def _measure(body: Body) -> tuple[int, int, int, str]:
    text = str(body)
    trips = sum(stmt.axis.extent.as_static() for stmt in body.iter() if isinstance(stmt, Loop))
    return len(text.splitlines()), trips, len(text), text


def _smaller(body: Body) -> Iterator[Body]:
    """The kernels one step smaller. They need not compute what ``body`` does."""

    def at_each(block: Body) -> Iterator[tuple[Statement, Callable[[Block], Body]]]:
        """Each statement, with what puts others in its place."""
        for at, stmt in enumerate(block):
            yield stmt, lambda stmts, at=at: Body((*block[:at], *stmts, *block[at + 1 :]))
            if isinstance(stmt, Loop):
                for inner, put in at_each(stmt.body):
                    yield (
                        inner,
                        lambda stmts, at=at, stmt=stmt, put=put: Body((*block[:at], stmt.replace(body=put(stmts)), *block[at + 1 :])),
                    )

    stores = sum(isinstance(stmt, Write) for stmt in body.iter())
    for stmt, put in at_each(body):
        own = sum(isinstance(inner, Write) for inner in Body((stmt,)).iter())
        if 0 < own < stores:
            yield put(()).pruned(())
        if isinstance(stmt, Loop):
            yield from (put(_one_trip(stmt, trip)) for trip in (0, 1))
            if stmt.range is not None:
                ends = [stmt.axis.extent.as_static(), *([_trips(stmt)] if _trips(stmt) else [])]
                yield from (put((stmt.replace(range=None, axis=Axis(stmt.axis.name, end)),)) for end in ends)
            else:
                yield from (put((stmt.replace(axis=Axis(stmt.axis.name, trips)),)) for trips in range(2, stmt.axis.extent.as_static()))
        elif isinstance(stmt, (Assign, Accum)):
            yield from (put((stmt.replace(value=part),)).pruned(()) for part in _below(stmt.value))
            yield from (put((stmt.replace(value=other),)) for other in _with_plain_numbers(stmt.value))
            if isinstance(stmt, Assign) and isinstance(stmt.value, Var):
                yield Body(other.rename({stmt.name: stmt.value.name}) for other in put(())).pruned(())
        elif isinstance(stmt, (Load, Write)):
            for at, index in enumerate(stmt.index):
                for part in (*_below(index), Literal(0, "int")):
                    if part.free_vars() == index.free_vars():
                        yield put((stmt.replace(index=(*stmt.index[:at], part, *stmt.index[at + 1 :])),))
    yield from _with_a_dimension_less(body)


def _below(e: Expression) -> Iterator[Expression]:
    return (part for part in dict.fromkeys(e.subterms()) if part != e)


def _with_plain_numbers(e: Expression) -> Iterator[Expression]:
    """``e`` with ``2.0`` for one of its numbers."""
    if isinstance(e, Literal) and e.dtype == "float" and math.isfinite(e.value):
        yield Literal(2.0)
    for at, operand in enumerate(e.operands):
        yield from (e.with_children([*e.operands[:at], other, *e.operands[at + 1 :]]) for other in _with_plain_numbers(operand))


def _one_trip(loop: Loop, trip: int) -> Block:
    """The body of ``loop`` at one trip. A reduction it folds is the value of that trip, or is folded by the other loop."""
    name = loop.axis.name

    def cut(stmt: Statement) -> Statement:
        if isinstance(stmt, Loop):
            inner = stmt.replace(body=tuple(map(cut, stmt.body)))
            return inner.replace(seed=True) if all(len(total.axes) == 1 for total in _totals(inner)) else inner
        if not isinstance(stmt, Accum) or name not in stmt.axes:
            return stmt
        axes = tuple(axis for axis in stmt.axes if axis != name)
        return stmt.replace(axes=axes) if axes else Assign(stmt.name, stmt.value)

    return tuple(map(cut, _read_at(loop.body, name, Literal(trip, "int"))))


def _with_a_dimension_less(body: Body) -> Iterator[Body]:
    """``body`` with a dimension less in one of its buffers, where each coordinate in it stands in another one too."""

    def buffer(stmt: Statement) -> str | None:
        return stmt.input if isinstance(stmt, Load) else stmt.output if isinstance(stmt, Write) else None

    indices: dict[str, list[tuple[Expression, ...]]] = {}
    for stmt in body.iter():
        if name := buffer(stmt):
            indices.setdefault(name, []).append(stmt.index)
    for name, met in indices.items():
        for at in range(len(met[0]) if len(met[0]) > 1 else 0):
            if all(index[at].free_vars() <= set().union(*(e.free_vars() for e in (*index[:at], *index[at + 1 :]))) for index in met):
                yield _each(
                    body,
                    lambda stmt, name=name, at=at: (
                        stmt.replace(index=(*stmt.index[:at], *stmt.index[at + 1 :])) if buffer(stmt) == name else stmt
                    ),
                )
