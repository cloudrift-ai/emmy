"""Take every solved table and every count decision whose ranges follow a coordinate or a name again, at every size.

    python measure/decisions.py OUT_DIR [--jobs N] [--json FILE]

Reads OUT_DIR/tests.* and OUT_DIR/made.* (`EMMY_SOLVER_DUMP` with `EMMY_SOLVER_DUMP_FOLLOWED`). A size is a value of a
name no range is known of, from 0 to the number that stood there, or of a coordinate around a place that the ranges
inside it read. At each the points of a place are listed exactly, point by point, and

- a table's answer is held to them: what is passed lies in the box, and each argument is what the place reads;
- a decision is taken again with the count of those points: `repeats` (fewer cells than trips), `fills` (as many calls as
  the box has cells), `nest` (as many stores as the box has cells).

The start of a range is in no table, so a range that starts at a coordinate is read from the least value it starts at."""

import argparse
import functools
import glob
import json
import multiprocessing
import re
import signal
from collections import Counter, defaultdict

import numpy as np
import tables
from tables import Unlisted, held_at

parse = tables.parse = functools.cache(tables.parse)
MOST = 1 << 18  # the most points of one place at one size
#: How long one record may take at all its sizes.
SECONDS = 5


def closed(names, given):
    """`names` and the names the bounds of these read, each after those its bound reads."""
    bounds, out = {name: bound for name, _, _, bound in given}, []

    def add(name):
        if name not in out:
            for other in sorted(parse(bounds[name]).free_vars()) if bounds.get(name) else ():
                add(other)
            out.append(name)

    for name in names:
        add(name)
    return out


def listed(names, given, at):
    """Every point of the coordinates `names` and of those their ranges read, at the sizes `at`: an array a name."""
    ranges = {name: (low, high, bound) for name, low, high, bound in given}
    env, count = {}, 1
    for name in closed(names, given):
        if name in at:
            env[name] = np.full(count, at[name], dtype=np.int64)
            continue
        if name not in ranges:
            raise Unlisted("a coordinate of no known range")
        low, high, bound = ranges[name]
        end = np.full(count, high + 1, dtype=np.int64)
        if bound:
            end = np.minimum(end, np.asarray(parse(bound).eval({**env, **at}), dtype=np.int64))
        trips = np.maximum(end - low, 0)
        if trips.sum() > MOST:
            raise Unlisted("too many points" if high < 1 << 29 else "a range with no end")
        held = np.repeat(np.arange(count), trips)
        env = {other: values[held] for other, values in env.items()}
        starts = np.repeat(np.cumsum(trips) - trips, trips)
        env[name] = low + np.arange(len(held)) - starts
        count = len(held)
    return env, count


def distinct(rows):
    return len(np.unique(rows, axis=0)) if rows.shape[1] else min(len(rows), 1)


def box_of(rows):
    """The cells of the box `rows` stand in, each side counted as the solver does: from the least value to the greatest,
    by how far apart the values lie."""
    if not len(rows):
        return 0
    out = 1
    for column in rows.T:
        apart = column - column.min()
        out *= int(apart.max()) // max(int(np.gcd.reduce(apart)), 1) + 1
    return out


def read(texts):
    return sorted({name for text in texts for name in parse(text).free_vars()})


def sizes(record, bound):
    """The sizes the ranges of a record follow: the values of each name with no range, all of one kernel being one
    name; and beside them, where a range reads a coordinate, each value of the outermost such coordinates."""
    names, outer, ranges = set(), {}, {}
    for given in record["given"]:
        for name, low, high, held in given:
            ranges[name] = low, high, held
    for name, (_, _, held) in ranges.items():
        for other in parse(held).free_vars() if held else ():
            if other not in ranges:
                names.add(other)
            elif not (ranges[other][2] and read([ranges[other][2]])):
                outer[other] = ranges[other][:2]
    assert len(names) <= 1, record
    return sorted(names), outer


def table_at(record, at):
    """What fails of a table's answer at the sizes `at`, and the cells read beside those of the box at that size."""
    answer = record["answer"]
    cells, passed = [], []
    for row, passes, given in zip(record["table"], answer["passed"], record["given"]):
        env, count = listed(read(row + passes), given, at)
        env = {**env, **{name: np.full(count, value) for name, value in at.items()}}
        reads, pass_ = held_at(row, env, count), held_at(passes, env, count)
        if count and not ((pass_ >= 0) & (pass_ < np.array(answer["sides"], dtype=object))).all():
            return {"fault": "outside the box"}
        stood = held_at(answer["stands"], {f"_k{k}": pass_[:, k] for k in range(pass_.shape[1])}, count)
        if (stood != reads).any():
            return {"fault": "another argument"}
        cells.append(reads)
        passed.append(pass_)
    return {"cells": distinct(np.concatenate(cells)), "box": box_of(np.concatenate(passed))}


def decision_at(record, at):
    """The two counts of a decision at the sizes `at`, and what it is by them."""
    kind = record["decision"]
    if kind == "repeats":
        (passes,), (given,) = record["passed"], record["given"]
        env, trips = listed(record["over"] + read(passes), given, at)
        env = {**env, **{name: np.full(trips, value) for name, value in at.items()}}
        passes = held_at(passes, env, trips)
        box = box_of(passes)
        return {"counts": [box, trips], "held": box < trips, "cells": distinct(passes)}
    calls, held = 0, []
    for passes, given in zip(record["passed"], record["given"]):
        names = read(passes)
        env, count = listed(names, given, at)
        env = {**env, **{name: np.full(count, value) for name, value in at.items()}}
        # The calls are told by the coordinates they read: one that only a range reads makes no more of them.
        calls += distinct(np.stack([env[name] for name in names], axis=1)) if names else 1
        held.append(held_at(passes, env, count))
    held = np.concatenate(held)
    box = box_of(held)
    return {"counts": [box, calls], "held": calls >= box, "cells": distinct(held)}


def bound_of(label):
    found = re.search(r", loops? .* of (\d+)$", label)
    return int(found[1]) if found else None


def records(pattern):
    """The tables and the decisions of a dump, each once, with the kernels they are of."""
    found = {}
    for path in sorted(glob.glob(pattern + ".*")):
        for text in open(path):
            record = json.loads(text)
            label = record.pop("test")
            record.pop("ask", None)
            bound = bound_of(label)
            held = found.setdefault(json.dumps([bound, record]), (record, bound, []))
            if label not in held[2]:
                held[2].append(label)
    return list(found.values())


def points_of(record, bound):
    """`(what, [(size, at)])`: the names' sizes, and each value of the coordinates the ranges follow."""
    names, outer = sizes(record, bound)
    if names:
        assert bound is not None, record
        at = [(size, {names[0]: size}) for size in range(bound + 1)]
        what = "a name"
    elif len(outer) == 1:
        ((name, (low, high)),) = outer.items()
        if high >= 1 << 20:
            raise Unlisted("a range with no end")
        what, at = "a coordinate", [("all", {})] + [(value, {name: value}) for value in range(low, high + 1)]
    else:
        what, at = "more than one coordinate", [("all", {})]
    if record.get("decision") != "repeats":
        return what, at
    # A coordinate a value's loops do not walk is a parameter of the subroutine around it: it stands at one value.
    given, walked = record["given"][0], record["over"]
    fixed = [name for name in closed(walked + read(record["passed"][0]), given) if name not in walked and name not in names]
    if not fixed:
        return what, at
    out = []
    for size, held in at if names else [("", {})]:
        env, count = listed(fixed, given, held)
        for k in range(count):
            own = {name: int(env[name][k]) for name in fixed}
            out.append((f"{size} {' '.join(f'{name}={value}' for name, value in own.items())}".strip(), {**held, **own}))
    return what + ", at each value of a parameter", out


def measured(record, bound):
    what, at = points_of(record, bound)
    take = table_at if "table" in record else decision_at
    return what, {size: take(record, held) for size, held in at}


def classes(record, what, held):
    """The class of a record by what holds at its bound and what fails at which sizes."""
    if "table" in record:
        out = {fault["fault"] for fault in held.values() if "fault" in fault}
        if out:
            return out
        last = held["all"] if "all" in held else held[max(held)]
        if len(record["table"]) < 2 or last["cells"] != last["box"]:
            return {"holds"}
        less = [size for size, at in held.items() if size != "all" and at["cells"] != at["box"]]
        return {"holds" if not less else "holds; one box at the bound, and not below"}
    own = record["held"]
    unnumbered = None in record["counts"]
    if any(isinstance(size, str) and size != "all" for size in held):
        other = {at["held"] != own for at in held.values() if at["counts"][1] > 1}
        said = ("yes" if own else "no") + (" with no count" if unnumbered else "")
        return {
            f"{said}; "
            + (
                "so at every size"
                if other <= {False}
                else "the true count says the other at " + ("every" if other == {True} else "some") + " size"
            )
        }
    at_all = held["all"] if "all" in held else held[max(held)]
    said = "yes" if own else "no"
    out = set()
    if unnumbered:
        said += " with no count"
    if at_all["held"] != own:
        out.add(f"{said}; the true count says the other at the bound")
    other = [size for size, at in held.items() if size != "all" and at["held"] != own]
    if "all" not in held:
        other = [size for size in other if size != max(held)]
    # A loop of no trip or of one repeats nothing and fills anything.
    large = [size for size in other if size >= 2]
    if large:
        out.add(f"{said}; the true count says the other at a size of 2 or more below it")
    elif other:
        out.add(f"{said}; the true count says the other at sizes 0 or 1 alone")
    return out or {f"{said}; so at every size"}


def _late(*_):
    raise Unlisted("too long to list")


def judged(item):
    """A record's group, its classes and what was counted at each size; or why it is left out."""
    record, bound, _ = item
    kind = "table" if "table" in record else record["decision"]
    if kind == "table" and record["answer"] is None:
        return "table: the solver has no answer", None, None
    signal.signal(signal.SIGALRM, _late)
    signal.alarm(SECONDS)
    try:
        what, held = measured(record, bound)
    except Unlisted as why:
        return f"{kind}: {why}", None, None
    finally:
        signal.alarm(0)
    if kind in ("fills", "table"):
        kind += f", {'one place' if len(record['given']) == 1 else 'several places'}"
    return f"{kind}, follows {what}", classes(record, what, held), held


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--json", help="write every record with its classes and its counts here")
    args = parser.parse_args()
    told = open(args.json, "w") if args.json else None
    with multiprocessing.Pool(args.jobs) as pool:
        for source in ("tests", "made"):
            counts, points, left, records_ = defaultdict(Counter), Counter(), Counter(), Counter()
            todo = records(f"{args.out}/{source}")
            for item, (group, found, held) in zip(todo, pool.imap(judged, todo, chunksize=16), strict=True):
                if found is None:
                    left[group] += 1
                    continue
                points[group] += len(held)
                records_[group] += 1
                counts[group].update(found)
                if told:
                    record, bound, labels = item
                    row = {"source": source, "group": group, "classes": sorted(found), "tests": labels, "bound": bound}
                    told.write(json.dumps({**row, "record": record, "sizes": held}) + "\n")
            print(f"\n===== {source}: {len(todo)}")
            for group in sorted(counts):
                print(f"\n{group}: {records_[group]}, {points[group]} sizes")
                for class_, count in counts[group].most_common():
                    print(f"  {class_}: {count}")
            print("\nleft out:", dict(left))
