"""Put the digits of each coordinate in its place, and class what is left: a whole-number sum, or why not.

    python measure/digits.py OUT_DIR [--json PATH] [--points N]

Reads the records `questions.sh` left in OUT_DIR (`tests-*`, `real-INDEX.*`) and the tables `digits.sh` had the solver
write (`tables-tests.*`, `tables-real.*`, `tables-slow.*`). Counts three kinds of expression: the arguments of the
repeated-work questions, the sides of the comparisons in every other question of the decision, and the entries of the
solver's tables. `Unit` states the split and `Left` the classes. Each rewritten expression is held to the one it came
from at N points."""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
from collections import Counter, defaultdict
from functools import cache
from math import gcd
from pathlib import Path

from questions import COMPARED, JOINED, STAND_IN, asker, prefix_of, reads, table, tree

CLASSES = {
    1: "a whole-number sum",
    2: "a function of trailing digits that is no line",
    3: "a threshold in one coordinate",
    4: "a short last block",
    5: "divisors that do not nest",
    6: "mixes two coordinates and is no sum",
    7: "outside",
}


UNRANGED = ("a name with no range", "a cast or another expression that is not read")
LINES: dict[tuple, "Sum"] = {}  # what `Box.kept` found, by the part and the range of the name it reads


class Sum:
    """`number` and parts that are no sums, each with its multiple. A part is `("x", name)`, a coordinate or a digit;
    `("/", sum, n)` and `("%", sum, n)`; `("?", test, sum, sum)`; `("min", sum, sum)` and `("max", sum, sum)`; or
    `("out", why, text)`."""

    __slots__ = ("number", "parts", "_key")

    def __init__(self, number: int, parts: dict) -> None:
        self.number, self.parts = number, {part: by for part, by in parts.items() if by}
        self._key = (number, frozenset(self.parts.items()))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other) -> bool:
        return self._key == other._key

    def plus(self, other: "Sum", by: int = 1) -> "Sum":
        parts = Counter(self.parts)
        for part, times in other.parts.items():
            parts[part] += by * times
        return Sum(self.number + by * other.number, parts)

    def times(self, by: int) -> "Sum":
        return Sum(self.number * by, {part: by * held for part, held in self.parts.items()})


def number(n: int) -> Sum:
    return Sum(n, {})


def one(part: tuple) -> Sum:
    return Sum(0, {part: 1})


def inside(part: tuple) -> list[Sum]:
    """The sums in `part`, those of a test too."""
    if part[0] in ("x", "out"):
        return []
    if part[0] == "?":
        return [*sides(part[1]), part[2], part[3]]
    return [held for held in part[1:] if isinstance(held, Sum)]


def sides(test) -> list[Sum]:
    """The sums a test compares. A test is a truth, `(comparison, sum, sum)`, `("&&" or "||", test, test)`,
    `("?", test, test, test)` or `("out", why, text)`."""
    if isinstance(test, bool) or test[0] == "out":
        return []
    if test[0] in ("&&", "||", "?"):
        return [held for part in test[1:] for held in sides(part)]
    return [test[1], test[2]]


def outs(test) -> list[str]:
    if isinstance(test, bool):
        return []
    if test[0] == "out":
        return [test[1]]
    return [why for part in test[1:] for why in outs(part)] if test[0] in ("&&", "||", "?") else []


@cache
def names(held: Sum) -> frozenset:
    """The coordinates and digits a sum reads."""
    out = set()
    for part in held.parts:
        out |= {part[1]} if part[0] == "x" else set().union(*map(names, inside(part)))
    return frozenset(out)


class Box:
    """Ranges, and the sums over them made simple: multiples of a divisor go out of a quotient, and so does what is
    smaller than the multiple of all the rest."""

    def __init__(self, ranges: dict[str, tuple[int, int]]) -> None:
        self.ranges = ranges

    def span(self, held: Sum) -> tuple[int, int]:
        low = high = held.number
        for part, by in held.parts.items():
            a, b = self.part_span(part)
            low, high = low + min(by * a, by * b), high + max(by * a, by * b)
        return low, high

    def part_span(self, part: tuple) -> tuple[int, int]:
        kind = part[0]
        if kind == "x":
            return self.ranges[part[1]]
        if kind == "out":
            return -(1 << 80), 1 << 80
        if kind == "/":
            low, high = self.span(part[1])
            return low // part[2], high // part[2]
        if kind == "%":
            low, high = self.span(part[1])
            return (low % part[2], high % part[2]) if low // part[2] == high // part[2] else (0, part[2] - 1)
        if kind in ("min", "max"):
            (a, b), (c, d) = map(self.span, part[1:])
            return (min(a, c), min(b, d)) if kind == "min" else (max(a, c), max(b, d))
        held = [self.where(part[1], truth).span(side) for truth, side in ((True, part[2]), (False, part[3]))]
        return min(low for low, _ in held), max(high for _, high in held)

    def where(self, test, truth: bool) -> "Box":
        """This box where `test` is `truth`, as far as it is one comparison of a name and a number."""
        if isinstance(test, bool) or test[0] not in ("<", "<="):
            return self
        moved = test[1].plus(test[2], -1)
        if len(moved.parts) != 1 or next(iter(moved.parts))[0] != "x":
            return self
        ((_, name), by) = next(iter(moved.parts.items()))
        # by * name + number <= edge, or its failure.
        edge = (-1 if test[0] == "<" else 0) - moved.number
        if not truth:
            by, edge = -by, -edge - 1
        low, high = self.ranges[name]
        low, high = (low, min(high, edge // by)) if by > 0 else (max(low, -(edge // -by)), high)
        return self if low > high else Box({**self.ranges, name: (low, high)})

    def divided(self, held: Sum, by: int) -> tuple[Sum, Sum]:
        """The quotient and the remainder of `held` by `by`."""
        whole = Sum(held.number // by, {part: times // by for part, times in held.parts.items() if times % by == 0})
        rest = Sum(held.number % by, {part: times for part, times in held.parts.items() if times % by})
        low, high = self.span(rest)
        if low // by == high // by:
            return whole.plus(number(low // by)), rest.plus(number(-by * (low // by)))
        # `rest` is `block * above + below` with `below` in `0..block`: `below` is in no quotient.
        for block in sorted({gcd(times, by) for times in rest.parts.values()} - {1}, reverse=True):
            above = Sum(rest.number // block, {part: times // block for part, times in rest.parts.items() if times % block == 0})
            below = Sum(rest.number % block, {part: times for part, times in rest.parts.items() if times % block})
            low, high = self.span(below)
            if low >= 0 and high < block:
                quotient, left = self.divided(above, by // block) if by > block else (above, number(0))
                return whole.plus(quotient), left.times(block).plus(below)
        # A quotient of one quotient is the quotient by the product, and its digit the digit of that.
        ((part, times), *others) = rest.parts.items()
        if not others and times == 1 and part[0] == "/" and rest.number == 0:
            return whole.plus(self.quotient(part[1], part[2] * by)), self.kept(("%", rest, by))
        return whole.plus(self.kept(("/", rest, by))), self.kept(("%", rest, by))

    def quotient(self, held: Sum, by: int) -> Sum:
        return self.divided(held, by)[0]

    def kept(self, part: tuple) -> Sum:
        """`part`, or the line it is where it reads one name and is a line of it over its range."""
        read = frozenset().union(*map(names, inside(part)))
        if len(read) != 1:
            return one(part)
        key = (part, self.ranges[next(iter(read))])
        if key not in LINES:
            LINES[key] = self.line(part, *read) or one(part)
        return LINES[key]

    def line(self, part: tuple, name: str) -> Sum | None:
        low, high = self.ranges[name]
        if high - low >= 4096 or any(held[0] == "out" for held in every(part)):
            return None
        at = [value(part, {name: n}) for n in range(low, min(low + 2, high) + 1)]
        slope = at[1] - at[0] if high > low else 0
        if any(value(part, {name: n}) != at[0] + slope * (n - low) for n in range(low, high + 1)):
            return None
        return Sum(at[0] - slope * low, {("x", name): slope})

    def again(self, held: Sum, at: dict[str, Sum]) -> Sum:
        """`held` with a sum for each name `at` knows, made simple."""
        out = number(held.number)
        for part, by in held.parts.items():
            out = out.plus(self.again_part(part, at), by)
        return out

    def again_part(self, part: tuple, at: dict[str, Sum]) -> Sum:
        if part[0] == "x":
            return at.get(part[1]) or one(part)
        if part[0] == "out":
            return one(part)
        if part[0] in "/%":
            return self.divided(self.again(part[1], at), part[2])[part[0] == "%"]
        if part[0] == "?":
            test = self.again_test(part[1], at)
            if isinstance(test, bool):
                return self.again(part[2] if test else part[3], at)
            return self.chosen(test, self.again(part[2], at), self.again(part[3], at))
        return self.kept((part[0], self.again(part[1], at), self.again(part[2], at)))

    def chosen(self, test, held: Sum, other: Sum) -> Sum:
        return held if held == other else self.kept(("?", test, held, other))

    def again_test(self, test, at: dict[str, Sum]):
        if isinstance(test, bool) or test[0] == "out":
            return test
        if test[0] in ("&&", "||", "?"):
            return (test[0], *(self.again_test(part, at) for part in test[1:]))
        return (test[0], self.again(test[1], at), self.again(test[2], at))


def every(part: tuple) -> list[tuple]:
    """`part` and every part inside it."""
    found = [part, *(deep for held in inside(part) for own in held.parts for deep in every(own))]
    return found + ([("out", why) for why in outs(part[1])] if part[0] == "?" else [])


def value(part: tuple, at: dict[str, int]) -> int:
    if part[0] == "x":
        return at[part[1]]
    if part[0] == "/":
        return total(part[1], at) // part[2]
    if part[0] == "%":
        return total(part[1], at) % part[2]
    if part[0] in ("min", "max"):
        return (min if part[0] == "min" else max)(total(part[1], at), total(part[2], at))
    return total(part[2] if holds(part[1], at) else part[3], at)


def total(held: Sum, at: dict[str, int]) -> int:
    return held.number + sum(by * value(part, at) for part, by in held.parts.items())


def holds(test, at: dict[str, int]) -> bool:
    if isinstance(test, bool):
        return test
    if test[0] in ("&&", "||"):
        return (all if test[0] == "&&" else any)(holds(part, at) for part in test[1:])
    if test[0] == "?":
        return holds(test[2] if holds(test[1], at) else test[3], at)
    a, b = total(test[1], at), total(test[2], at)
    return {"<": a < b, "<=": a <= b, "==": a == b, "!=": a != b}[test[0]]


COMPARES = {"less/2": ("<", 0), "lessequal/2": ("<=", 0), "greater/2": ("<", 1), "greaterequal/2": ("<=", 1)}
COMPARES |= {"greater_equal/2": ("<=", 1), "equal/2": ("==", 0), "notequal/2": ("!=", 0)}


class Reader:
    """An expression of `questions.tree` as a `Sum` over a box, as it is written: only sums are made simple."""

    def __init__(self, ranged: set[str]) -> None:
        self.ranged = ranged

    def sum(self, e) -> Sum:
        if isinstance(e, bool) or (isinstance(e, str) and e in ("true", "false")):
            return number(int(e in (True, "true")))
        if isinstance(e, int):
            return number(e)
        out = lambda why: one(("out", why, prefix_of(e)))
        if isinstance(e, str):
            if e[0] != "$":
                return out("a cast or another expression that is not read")
            return one(("x", e[1:])) if e[1:] in self.ranged else out("a name with no range")
        op, *parts = e
        if op == "?":
            return one(("?", self.test(parts[0]), self.sum(parts[1]), self.sum(parts[2])))
        if op in ("add/2", "subtract/2"):
            return self.sum(parts[0]).plus(self.sum(parts[1]), 1 if op == "add/2" else -1)
        if op == "negative/1":
            return self.sum(parts[0]).times(-1)
        if op in ("minimum/2", "maximum/2"):
            return one((op[:3], self.sum(parts[0]), self.sum(parts[1])))
        if op == "multiply/2":
            a, b = map(self.sum, parts)
            if b.parts and a.parts:
                return out("a product of two coordinates")
            return b.times(a.number) if not a.parts else a.times(b.number)
        if op in ("divide/2", "floordivide/2", "remainder/2"):
            by = self.sum(parts[1])
            if by.parts or by.number <= 0:
                return out("a quotient by a coordinate or by no positive number")
            return one(("%" if op == "remainder/2" else "/", self.sum(parts[0]), by.number))
        return out("another operation")

    def test(self, e):
        if e in ("true", "false", 0, 1):
            return e in ("true", 1)
        if isinstance(e, tuple):
            op, *parts = e
            if op in COMPARES:
                sign, turned = COMPARES[op]
                a, b = map(self.sum, parts)
                return (sign, b, a) if turned else (sign, a, b)
            if op in JOINED:
                return ("&&" if op == "logicaland/2" else "||", *map(self.test, parts))
            if op == "?":
                return ("?", *map(self.test, parts))
        return ("out", "a cast or another expression that is not read", prefix_of(e))


class Unit:
    """Expressions that are read together, under one set of ranges, and the split of each coordinate they read.

    A coordinate `x` in `low..high` is `low` and a coordinate from 0. The divisors of `x` are found on the expressions
    made simple: a quotient or a remainder by `d` of a sum that reads `x` alone, `times * x + number`, needs the divisor
    `d / gcd(times, d)` of `x`. Where it reads digits of `x`, `times` is that of the most significant one, and where
    its weight is `w` the divisor is `w` times as large. A divisor as large as the
    range needs no split. The divisors that nest are the chain: where not all do, the longest chain, then the one read
    most often. A divisor fits where it divides the range, and the chain is cut to those that fit. Every expression
    is written in the digits and made simple, and this is done again while a new divisor is met."""

    def __init__(self, held: list[Sum], ranges: dict[str, tuple[int, int]], bounds: list[Sum], named: frozenset) -> None:
        self.ranges, self.named = ranges, named
        self.of = {}  # a digit's coordinate and weight
        at, box = {}, {}
        for name, (low, high) in ranges.items():
            at[name] = one(("x", name)).plus(number(low))
            box[name] = (0, high - low)
        self.base, self.sizes = at, {name: high + 1 for name, (_, high) in box.items()}
        self.needs: dict[str, Counter] = {name: Counter() for name in ranges}
        self.box = Box(box)
        self.before = [self.box.again(e, at) for e in held]
        self.bounds_before = [self.box.again(e, at) for e in bounds]
        self.after, self.bounds = self.before, self.bounds_before
        self.chains: dict[str, list[int]] = {name: [] for name in ranges}
        self.of = {name: (name, 1) for name in ranges}
        for _ in range(12):
            if not self.divisors():
                break
            self.split()

    def divisors(self) -> bool:
        met = False
        for held in [*self.after, *self.bounds]:
            for own in held.parts:
                for part in every(own):
                    need = self.need(part)
                    if need:
                        name, by = need
                        met |= by not in self.needs[name]
                        self.needs[name][by] += 1
        return met

    def need(self, part: tuple) -> tuple[str, int] | None:
        """The coordinate and the divisor a quotient or a remainder needs that reads one coordinate alone."""
        if part[0] not in "/%" or len({self.of[name][0] for name in names(part[1])}) != 1:
            return None
        top = max(names(part[1]), key=lambda name: self.of[name][1])
        inner = ("x", top)
        times = part[1].parts.get(inner)
        if times is None or any(top in names(one(held)) for held in part[1].parts if held != inner):
            return None
        name, weight = self.of[top]
        by = weight * (part[2] // gcd(times, part[2]))
        size = self.box.ranges[top][1] + 1
        return None if by >= weight * size else (name, by)

    def split(self) -> None:
        at, box, self.of = {}, {}, {}
        for name, needs in self.needs.items():
            self.chains[name] = chain = [by for by in chosen(needs) if self.sizes[name] % by == 0 and name not in self.named]
            weights = [1, *chain]
            out = number(0)
            for weight, above in zip(weights, [*chain, self.sizes[name]]):
                digit = f"{name}.{weight}" if chain else name
                box[digit] = (0, above // weight - 1 if chain else self.sizes[name] - 1)
                self.of[digit] = (name, weight)
                out = out.plus(one(("x", digit)), weight)
            at[name] = out
        self.box = Box(box)
        self.after = [self.box.again(e, at) for e in self.before]
        self.bounds = [self.box.again(e, at) for e in self.bounds_before]

    def points(self, n: int):
        """`n` points of the box, each as the coordinates and as the digits."""
        for turn in range(n):
            at = {}
            for name, (low, high) in self.ranges.items():
                at[name] = low if turn == 0 else high if turn == 1 else random.randint(low, high)
            digits = {}
            for digit, (name, weight) in self.of.items():
                digits[digit] = (at[name] - self.ranges[name][0]) // weight % (self.box.ranges[digit][1] + 1)
            yield at, digits

    def left(self, held: Sum, split: bool = True) -> tuple[int, str]:
        """The class of an expression after the split, the highest of its parts, and why it is outside."""
        found = [self.left_part(part) for part in held.parts]
        return max(found, default=(1, ""))

    def left_part(self, part: tuple) -> tuple[int, str]:
        if part[0] == "x":
            return 1, ""
        deep = every(part)
        why = [held[1] for held in deep if held[0] == "out"]
        if why:
            return 7, min(why)
        read = {self.of[name][0] for held in inside(part) for name in names(held)}
        if len(read) > 1:
            kinds = {held[0] for held in deep}
            return 6, "with a choice, a least or a greatest" if kinds & {"?", "min", "max"} else "a quotient or a remainder"
        needed = [need for held in deep if (need := self.need(held))]
        for name, by in needed:
            if by not in chosen(self.needs[name]):
                return 5, ""
        if needed:
            return 4, "a size that is a name" if needed[0][0] in self.named else ""
        # A quotient that reads several digits of one coordinate: divisors that do not nest leave one, a shift another.
        name = next(iter(read))
        spread = any(held[0] in "/%" and len(names(held[1])) > 1 for held in deep)
        if spread and len(chosen(self.needs[name])) < len(self.needs[name]):
            return 5, ""
        return (3, "") if any(held[0] in ("?", "min", "max") for held in deep) else (2, "")


def chosen(needs: Counter) -> list[int]:
    """The longest chain of divisors in which each divides the next, then the one read most often."""
    best: dict[int, tuple[int, int, list[int]]] = {}
    for by in sorted(needs):
        ahead = max((best[less] for less in best if by % less == 0), default=(0, 0, []))
        best[by] = (ahead[0] + 1, ahead[1] + needs[by], [*ahead[2], by])
    return max(best.values(), default=(0, 0, []))[2]


def text(held: Sum) -> str:
    def product(part: tuple, by: int) -> str:
        own = part_text(part)
        return own if by == 1 else f"-{own}" if by == -1 else f"{by} * {own}"

    parts = [product(part, by) for part, by in sorted(held.parts.items(), key=lambda one: (-abs(one[1]), part_text(one[0])))]
    if held.number or not parts:
        parts.append(str(held.number))
    return " + ".join(parts).replace("+ -", "- ")


def part_text(part: tuple) -> str:
    if part[0] == "x":
        return part[1]
    if part[0] == "out":
        return f"<{part[2]}>"
    grouped = lambda e: text(e) if len(e.parts) == 1 and not e.number and next(iter(e.parts.values())) == 1 else f"({text(e)})"
    if part[0] in "/%":
        return f"({grouped(part[1])} {part[0]} {part[2]})"
    if part[0] == "?":
        return f"({test_text(part[1])} ? {text(part[2])} : {text(part[3])})"
    return f"{part[0]}({text(part[1])}, {text(part[2])})"


def test_text(test) -> str:
    if isinstance(test, bool):
        return str(test)
    if test[0] == "out":
        return f"<{test[2]}>"
    if test[0] == "?":
        return f"({test_text(test[1])} ? {test_text(test[2])} : {test_text(test[3])})"
    if test[0] in ("&&", "||"):
        return f"({test_text(test[1])} {test[0]} {test_text(test[2])})"
    return f"{text(test[1])} {test[0]} {text(test[2])}"


def size(held: Sum) -> int:
    """How many parts are written in a sum, those inside its parts too."""
    return sum(len(every(part)) for part in held.parts)


class Read:
    """The expressions one question or one place of a table reads, under names that say only where each is first read."""

    def __init__(self, expressions: list, ranges: list, asks_tests: bool) -> None:
        given = {name: (low, high, bound and tree(bound.split())) for name, low, high, bound in ranges}
        self.names: dict[str, str] = {}
        spell = lambda e: rename(e, self.names)
        held = [spell(e) for e in expressions]
        spans, bounds, left, named = {}, [], list(self.names), set()
        while left:
            name = left.pop(0)
            if name in spans or name not in given:
                continue
            low, high, bound = given[name]
            spans[name] = (low, high)
            if high is not None and high >= STAND_IN - 1 and not isinstance(bound, int):
                named.add(self.names[name])
            if bound is not None and not isinstance(bound, int):
                bounds.append(spell(bound))
                left += [new for new in self.names if new not in spans]
        self.ranges = {self.names[name]: span for name, span in spans.items() if span[0] is not None}
        self.held, self.bounds, self.tests, self.named = held, bounds, asks_tests, frozenset(named)
        self.key = (tuple(map(prefix_of, held)), tuple(sorted(self.ranges.items())), tuple(map(prefix_of, bounds)), self.named, asks_tests)


def rename(e, names: dict[str, str]):
    if isinstance(e, tuple):
        return (e[0], *(rename(part, names) for part in e[1:]))
    return "$" + names.setdefault(e[1:], f"a{len(names)}") if isinstance(e, str) and e[0] == "$" else e


class Classed:
    """A `Read` after the split: each expression once, with its class, before and after."""

    def __init__(self, read: Read, points: int) -> None:
        self.empty = any(low > high for low, high in read.ranges.values())
        self.found: list[tuple] = []
        if self.empty:
            return
        reader, held = Reader(set(read.ranges)), []
        for e in read.held:
            if read.tests:
                test = reader.test(e)
                held += sides(test) + [one(("out", why, "a test")) for why in outs(test)]
            else:
                held.append(reader.sum(e))
        held = [e for e in dict.fromkeys(held) if e.parts]
        bounds = [reader.sum(e) for e in read.bounds]
        self.unit = unit = Unit(held, read.ranges, bounds, read.named)
        self.follows = any(names(e) for e in bounds)
        self.plain_bounds = all(unit.left(e)[0] == 1 for e in unit.bounds)
        for own, before, after in zip(held, unit.before, unit.after):
            where = tuple(sorted((name, read.ranges[name]) for name in names(own)))
            self.found.append((own, (where, unit.named & names(own)), before, after, *unit.left(after)))
        self.checked = 0
        for at, digits in unit.points(points):
            for own, _, _, after, class_, _ in self.found:
                if class_ != 7:
                    assert total(own, at) == total(after, digits), (text(own), text(after), at, digits)
                    self.checked += 1
        self.coordinates = []
        for name, needs in unit.needs.items():
            chain = chosen(needs)
            fits = len(unit.chains[name])
            self.coordinates.append((fits + 1, len(chain) - fits, len(needs) - len(chain), name in unit.named))


class Count:
    """The questions of one set, each as the reads it has: one, or one a place of a table."""

    def __init__(self) -> None:
        self.questions: dict[tuple, list] = {}

    def add(self, reads_: list[Read], calls: int, took: int) -> None:
        held = self.questions.setdefault(tuple(read.key for read in reads_), [reads_, 0, 0])
        held[1] += calls
        held[2] += took


def from_records(paths: list[str]) -> tuple[Count, Count]:
    work, other = Count(), Count()
    for path in paths:
        for line in open(path):
            held = json.loads(line)
            if "work" in held:
                e = [tree(one.split()) for one in held["arguments"]]
                work.add([Read(e, held["work"] + held["others"], False)], held["calls"][0], held["calls"][2])
            elif held.get("text"):
                tests = [tree(one.split()) for one in held["tests"]]
                by = [one for one in held["by"] if asker(one[0], tests)[0] != "repeated work"]
                if by:
                    other.add([Read(tests, held["ranges"], True)], sum(one[2] for one in by), sum(one[4] for one in by))
    return work, other


def from_tables(paths: list[str]) -> Count:
    """The tables of a set. One place is read once, and one kept for all that are the same under other names."""
    count = Count()
    kept: dict[tuple, Read] = {}
    met: dict[int, Read] = {}

    def read(place: list[str], given: list, bounds: list) -> Read:
        key = hash(json.dumps([place, given, bounds]))
        if key not in met:
            given = [[*entry[:3], bound and bound[0]] for entry, bound in zip(given, bounds)]
            new = Read([tree(one.split()) for one in place], given, False)
            met[key] = kept.setdefault(new.key, new)
        return met[key]

    for path in paths:
        for line in open(path):
            held = json.loads(line)
            if "prefix" in held:
                count.add([*map(read, held["prefix"], held["given"], held["bounds"])], 1, 0)
    return count


def report(name: str, count: Count, classed, timed: bool, examples: bool) -> None:
    part = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    ms = lambda ns: f"{ns / 1e6:,.1f}"
    distinct, before_plain = defaultdict(set), Counter()
    calls, took, whole = Counter(), Counter(), Counter()
    whole_calls, whole_took = Counter(), Counter()
    seen: dict[tuple, set] = defaultdict(set)
    samples: dict[tuple, dict] = defaultdict(dict)
    split, sizes, checked, empty, units = Counter(), Counter(), 0, 0, set()
    why7, why6, why4 = Counter(), Counter(), Counter()
    longer: list[tuple] = []
    free = Counter()  # of class 7, the sums of digits and of names or casts that have no range
    for reads_, times, ns in count.questions.values():
        held = [classed(read) for read in reads_]
        if any(one.empty for one in held):
            empty += 1
            continue
        all_found = [found for one in held for found in one.found]
        if not all_found:
            whole["numbers"] += 1
            whole_calls["numbers"] += times
            whole_took["numbers"] += ns
            continue
        follows = any(one.follows for one in held)
        plain_bounds = all(one.plain_bounds for one in held)
        worst = max(found[4] for found in all_found)
        kind = {1: "class 1", 2: "classes 1 and 2"}.get(worst, f"up to class {worst}")
        if worst == 1 and follows:
            kind = "class 1, a range follows another, its bound " + ("class 1" if plain_bounds else "not")
        whole[kind] += 1
        whole_calls[kind] += times
        whole_took[kind] += ns
        if all(all(p[0] == "x" for p in found[2].parts) for found in all_found):
            whole["sums before the split"] += 1
        for read, one in zip(reads_, held):
            if read.key not in units:
                units.add(read.key)
                checked += one.checked
                for digits, unfit, unnested, named in one.coordinates:
                    split["coordinates"] += 1
                    split["split"] += digits > 1
                    split[f"into {digits} digits"] += digits > 1
                    split["with a divisor that does not fit"] += unfit > 0 and not named
                    split["with a divisor and a size that is a name"] += unfit > 0 and named
                    split["with divisors that do not nest"] += unnested > 0
            for own, where, before, after, class_, why in one.found:
                key = (own, where)
                calls[class_] += times
                if class_ == 7 and all(p[0] == "x" or p[0] == "out" and p[1] in UNRANGED for p in after.parts):
                    free["calls"] += times
                    free["ns"] += ns / len(all_found)
                took[class_] += ns / len(all_found)
                plain = all(p[0] == "x" for p in before.parts)
                if key not in distinct[class_]:
                    distinct[class_].add(key)
                    before_plain[class_] += plain
                    seen[key].add(class_)
                    {7: why7, 6: why6, 4: why4}.get(class_, Counter())[why] += 1
                    free["expressions"] += class_ == 7 and all(p[0] == "x" or p[0] == "out" and p[1] in UNRANGED for p in after.parts)
                    a, b = size(before), size(after)
                    sizes[f"{'a sum' if plain else 'no sum'} before: {'longer' if b > a else 'shorter' if b < a else 'as long'} after"] += 1
                    sizes["a sum before and none after"] += plain and class_ != 1
                    if b > a:
                        longer.append((b - a, text(before), text(after)))
                form = re.sub(r"\d+", "n", text(before)) + str(class_)
                sample = samples[class_].setdefault(form, [0, text(own), text(after), where])
                sample[0] += times
    n = sum(map(len, distinct.values()))
    all_calls, all_took = sum(calls.values()), sum(took.values())
    print(f"\n## {name}\n")
    print(f"{len(count.questions):,} questions, {n:,} distinct expressions, {all_calls:,} calls of one" + (f", {ms(all_took)} ms" if timed else "") + ".\n")
    head = ["class", "expressions", "share", "a sum before the split", "calls", "share"] + ["ms", "share"] * timed
    rows = []
    for c, said in CLASSES.items():
        rows.append([f"{c}, {said}", len(distinct[c]), part(len(distinct[c]), n), before_plain[c], calls[c], part(calls[c], all_calls)])
        rows[-1] += [ms(took[c]), part(took[c], all_took)] * timed if timed else []
    print(table(head, rows))
    keys = ["class 1", "class 1, a range follows another, its bound class 1", "class 1, a range follows another, its bound not"]
    keys += ["classes 1 and 2", *(f"up to class {c}" for c in range(3, 8))]
    m, mc, mt = (sum(held[k] for k in keys) for held in (whole, whole_calls, whole_took))
    print("Whole questions, by the highest class of an expression in them:\n")
    head = ["all in", "questions", "share", "calls", "share"] + ["ms", "share"] * timed
    rows = [[k, whole[k], part(whole[k], m), whole_calls[k], part(whole_calls[k], mc)] + ([ms(whole_took[k]), part(whole_took[k], mt)] if timed else []) for k in keys]
    print(table(head, rows))
    print(f"Sums throughout before the split: {whole['sums before the split']:,} questions, {part(whole['sums before the split'], m)}. "
          f"Not in this table: {whole['numbers']:,} questions of numbers alone ({whole_calls['numbers']:,} calls), "
          f"{empty:,} with a range of no trip.\n")
    print("The coordinates, once for each set of expressions read together: " + "; ".join(f"{k} {v:,}" for k, v in sorted(split.items()) if v) + ".\n")
    print("Length of an expression, the parts written in it: " + "; ".join(f"{k} {v:,}" for k, v in sorted(sizes.items()) if v) + ".\n")
    print(f"Expressions met in more than one class: {sum(len(held) > 1 for held in seen.values()):,}. "
          f"Values compared before and after: {checked:,}, none differs.\n")
    for c, why in ((4, why4), (6, why6), (7, why7)):
        if why and set(why) != {""}:
            print(f"Class {c}: " + "; ".join(f"{k or 'a known size'} {v:,}" for k, v in why.most_common()) + ".\n")
    if distinct[7]:
        print(f"Of class 7, a whole-number sum but for a name or a cast with no range: {free['expressions']:,} expressions, "
              f"{free['calls']:,} calls" + (f", {ms(free['ns'])} ms" if timed else "") + ".\n")
    if examples:
        print("Typical expressions, before and after:\n")
        for c in CLASSES:
            for _, (times, own, after, where) in sorted(samples[c].items(), key=lambda one: -one[1][0])[:8]:
                ranges = "; ".join(f"{n} in {low}..{high + 1}" if n not in where[1] else f"{n} from {low}, to a size" for n, (low, high) in where[0])
                print(f"- class {c}, {times:,} calls: `{own}` ({ranges}) becomes `{after}`" if own != after else f"- class {c}, {times:,} calls: `{own}` ({ranges}) stays")
        for grown, before, after in sorted(longer, reverse=True)[:5]:
            print(f"- longer by {grown}: `{before}` becomes `{after}`")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--points", type=int, default=24)
    args = parser.parse_args()
    random.seed(0)
    real = {re.search(r"real-(\d+)\.", path)[1]: path for path in glob.glob(f"{args.out}/real-*")}
    ended = {str(run["program"]) for run in map(json.loads, open(f"{args.out}/lowered.with")) if "seconds" in run}
    slow = [real[index] for index in ("127", "128") if index in real]
    rest = [real[index] for index in sorted(ended - {"127", "128"}, key=int) if index in real]
    sets = {"the three tests": (glob.glob(f"{args.out}/tests-*"), "tests"), f"{len(rest)} programs": (rest, "real"), "programs 127 and 128": (slow, "slow")}
    memo: dict[tuple, Classed] = {}

    def classed(read: Read) -> Classed:
        if read.key not in memo:
            memo[read.key] = Classed(read, args.points)
        return memo[read.key]

    for name, (paths, tables) in sets.items():
        print(f"\n# {name[0].upper()}{name[1:]}")
        work, other = from_records(paths)
        report(f"Arguments of repeated work: {name}", work, classed, True, True)
        report(f"Sides of comparisons outside repeated work: {name}", other, classed, True, True)
        report(f"Entries of the solver's tables: {name}", from_tables(glob.glob(f"{args.out}/tables-{tables}.*")), classed, False, True)


if __name__ == "__main__":
    main()
