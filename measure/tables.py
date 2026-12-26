"""The solver's tables out of a dump (`EMMY_SOLVER_DUMP`), each once, with the cells its places read."""

import glob
import json
from collections import defaultdict

import numpy as np
from emmy.emmy_ir import parse

import emmy.compiler.ir.expression  # noqa: F401 - gives an expression its ``eval``

RULE = ("outline.rs:1052",)  # the call that asks for the parameters of a subroutine
POINTS = 1 << 21  # the most points of one place, or cells of one answer's box, that are listed


class Unlisted(Exception):
    """Why the cells of a table are not listed."""


def reads(texts, bounds):
    """The coordinates ``texts`` read, and those the bounds of these read."""
    seen, left = set(), [n for t in texts for n in parse(t).free_vars()]
    while left:
        name = left.pop()
        if name not in seen:
            seen.add(name)
            if bounds.get(name):
                left += parse(bounds[name]).free_vars()
    return sorted(seen)


def load(pattern):
    """The distinct tables, each with the tests and the callers that asked it, and what the rule made of it."""
    tables, by_ask = {}, {}
    solves = 0
    for path in sorted(glob.glob(pattern + "*")):
        for line in open(path):
            held = json.loads(line)
            if "group" in held:
                table = by_ask[path, held["group"]]
                assert len(table["table"]) == held["places"] and any(name in table["asked"] for name in RULE), held
                table["groups"][held["places"], tuple(held["taken"]), tuple(held["sides"])].append(held["test"])
                continue
            solves += 1
            given = []
            for row, under in zip(held["table"], held["given"]):
                names = reads(row, {name: bound for name, _, _, bound in under})
                given.append([entry for entry in under if entry[0] in names])
            key = json.dumps([held["table"], given])
            table = tables.setdefault(
                key,
                {
                    "table": held["table"],
                    "given": given,
                    "answer": held["answer"],
                    "asked": defaultdict(list),
                    "groups": defaultdict(list),
                    "solves": 0,
                },
            )
            assert table["answer"] == held["answer"], key
            table["solves"] += 1
            asked = table["asked"][held["from"]]
            if not asked or asked[-1] != held["test"]:
                asked.append(held["test"])
            by_ask[path, held["ask"]] = table
    return solves, list(tables.values())


def held_at(texts, env, count):
    """One row a point: what each of ``texts`` is under ``env``."""
    out = np.empty((count, len(texts)), dtype=np.int64)
    for at, text in enumerate(texts):
        value = np.asarray(parse(text).eval(env))
        if value.dtype.kind not in "iub":
            raise Unlisted("an entry is no integer")
        out[:, at] = value
    return out


def points(ranges):
    """The points of ``ranges``, ``(name, least, most)`` each, as one array a name."""
    count = 1
    for _, low, high in ranges:
        count *= max(high - low + 1, 0)
        if count > POINTS:
            raise Unlisted("too many points" if high < 1 << 40 else "a range of no known size")
    grid = np.meshgrid(*(np.arange(low, high + 1) for _, low, high in ranges), indexing="ij")
    return {name: axis.ravel() for (name, _, _), axis in zip(ranges, grid)}, count


def cells(table):
    """For each place the cells it reads, one tuple a point of its coordinates that its bounds allow."""
    out = []
    for row, under in zip(table["table"], table["given"]):
        known = {name for name, *_ in under}
        for name in reads(row, {name: bound for name, _, _, bound in under}):
            if name not in known:
                raise Unlisted("a coordinate of no known range")
        env, count = points([entry[:3] for entry in under])
        inside = np.ones(count, dtype=bool)
        for name, _, _, bound in under:
            if bound:
                inside &= env[name] < np.asarray(parse(bound).eval(env))
        out.append(held_at(row, env, count)[inside])
    return out


def answered(table):
    """The answer's box: its sides over 1, what the arguments hold at each of its cells, its corner and its edges, and
    whether each argument is a plain sum of the parameters."""
    answer = table["answer"]
    sides = answer["sides"]
    env, count = points([(f"_k{at}", 0, side - 1) for at, side in enumerate(sides)])
    held = held_at(answer["stands"], env, count)
    moving = [at for at, side in enumerate(sides) if side > 1]
    strides = [int(np.prod(sides[at + 1 :], dtype=np.int64)) for at in range(len(sides))]
    corner = held[0]
    edges = np.array([held[strides[at]] - corner for at in moving], dtype=np.int64).reshape(len(moving), held.shape[1])
    ways = np.array([env[f"_k{at}"] for at in moving], dtype=np.int64).reshape(len(moving), count)
    plain = bool((held == corner + ways.T @ edges).all())
    return [sides[at] for at in moving], held, corner, edges, plain
