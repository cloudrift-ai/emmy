"""Class the questions the decision of whole-number sums was asked, and hold the simple ones to their values.

    python measure/questions.py OUT_DIR [--json PATH] [--cap N] [--whole N]

Reads the records `questions.sh` left: `tests-NAME.*` of the form, settle and answer tests, `real-INDEX.*` of the traced
programs of a golden. Prints the counts and the times by level, by asker and by kind, the slowest questions, typical
ones, and every answer the values contradict.

The levels: 1 where the question reads one coordinate at most; 2 where it reads several and no comparison, least,
greatest or choice compares two; 3 where one does, or where the range of one coordinate follows another; `outside` where
it reads what is no such expression. An equality of two sums over several coordinates is of level 2 where the asker asks
only whether it holds everywhere (`equal_everywhere`), and of level 3 otherwise."""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

STAND_IN = 2**30
COMPARED = {"less/2", "lessequal/2", "greater/2", "greaterequal/2", "greater_equal/2", "equal/2", "notequal/2"}
JOINED = {"logicaland/2", "logicalor/2"}
SUMS = {"add/2", "subtract/2", "negative/1", "multiply/2"}
KINDS = {"divide/2": "quotient", "floordivide/2": "quotient", "remainder/2": "remainder", "minimum/2": "least or greatest"}
KINDS |= {"maximum/2": "least or greatest", "?": "choice"}
HANDFUL = {
    "41": "a decoder layer of Qwen3-0.6B at one token: attention, RMS norms and an MLP",
    "42": "the same layer at 512 tokens",
    "79": "an RMS norm and an MLP with quantized weights",
    "97": "a layer norm and an MLP",
    "99": "a layer with linear attention, a convolution and an MLP, at one token",
    "101": "such a layer at two tokens",
    "111": "the queries, keys and values with their norms, at a named count of tokens",
    "120": "attention over a cache of a named length",
    "125": "rotary positions and the write into the cache",
    "128": "attention of an image encoder with rotary positions",
}


def tree(words: list[str]):
    """The expression of its prefix form: `(operation, parts...)`, an integer, or a leaf's text."""
    word = words.pop(0)
    if word == "?":
        return ("?", tree(words), tree(words), tree(words))
    if "/" in word and word[0] not in "$@":
        return (word, *(tree(words) for _ in range(int(word.rsplit("/", 1)[1]))))
    return int(word) if re.fullmatch(r"-?\d+", word) else word


def prefix(e, names: dict[str, str]) -> str:
    if isinstance(e, tuple):
        return " ".join([e[0], *(prefix(part, names) for part in e[1:])])
    return "$" + names.setdefault(e[1:], f"v{len(names)}") if isinstance(e, str) and e[0] == "$" else str(e)


def reads(e) -> set[str]:
    if isinstance(e, tuple):
        return set().union(*map(reads, e[1:]))
    return {e[1:]} if isinstance(e, str) and e[0] == "$" else set()


def operations(e) -> set[str]:
    return {e[0]}.union(*map(operations, e[1:])) if isinstance(e, tuple) else set()


def why_outside(e, ranged: set[str], test: bool, out: set[str]) -> None:
    """Add to `out` why `e`, read as a test or as an integer, is no expression of the theory."""
    if isinstance(e, int) or (test and e in ("true", "false")):
        return
    if isinstance(e, str):
        whole = e[0] == "$" and e[1:] in ranged and not test
        if not whole:
            why = "a cast or another expression that is not read" if e[0] == "@" else "no whole number or no test"
            out.add("a name with no range" if e[0] == "$" and not test else why)
        return
    op, *parts = e
    if op == "?":
        why_outside(parts[0], ranged, True, out)
        why_outside(parts[1], ranged, test, out)
        why_outside(parts[2], ranged, test, out)
    elif test and op in COMPARED | JOINED:
        for part in parts:
            why_outside(part, ranged, op in JOINED, out)
    elif not test and (op in SUMS or op in KINDS):
        for part in parts:
            why_outside(part, ranged, False, out)
        if op == "multiply/2" and not any(isinstance(part, int) for part in parts):
            out.add("a product of two coordinates")
        if op in ("divide/2", "floordivide/2", "remainder/2") and not (isinstance(parts[1], int) and parts[1] > 0):
            out.add("a quotient by a coordinate or by no positive number")
    else:
        out.add("no whole number or no test")


def mixed(e) -> list[tuple]:
    """The comparisons, leasts and greatests in `e` whose two sides read two coordinates or more between them."""
    if not isinstance(e, tuple):
        return []
    own = [e] if (e[0] in COMPARED or e[0] in ("minimum/2", "maximum/2")) and len(reads(e)) > 1 else []
    return own + [held for part in e[1:] for held in mixed(part)]


def equal_everywhere(e, holds: bool = True) -> str:
    """How `e` reads where it is asked whether it holds everywhere, or fails everywhere: `plain` with no comparison of two
    coordinates, `equal` where it says two sums are equal at points a plain test takes, and `mixed` otherwise."""
    if not mixed(e):
        return "plain"
    if e[0] in ("equal/2", "notequal/2"):
        return "equal" if (e[0] == "equal/2") == holds and not mixed(e[1]) and not mixed(e[2]) else "mixed"
    if e[0] == "?" and not mixed(e[1]):
        return max((equal_everywhere(part, holds) for part in e[2:]), key=["plain", "equal", "mixed"].index)
    if e[0] in JOINED:
        parts = [equal_everywhere(part, holds) for part in e[1:]]
        if "mixed" not in parts and ((e[0] == "logicaland/2") == holds or parts.count("equal") < 2):
            return "equal"
    return "mixed"


def asker(path: str, tests: list) -> tuple[str, str]:
    """Who asked, and what is read of the answer: whether the test holds everywhere, nowhere, or both."""
    root = tests[0][0] if isinstance(tests[0], tuple) else ""
    if path == "polyhedron":
        return "polyhedron", "nowhere"
    if path.endswith("solver/mod.rs"):
        return "solver's check", "everywhere"
    if path.endswith("outline.rs"):
        return "repeated work", "nowhere"
    if path.endswith("normalize/simplify.rs"):
        return "branch of a select", "both"
    if path.endswith("expr/mod.rs"):
        return ("least or greatest" if root == "lessequal/2" else "choice"), "everywhere"
    return ("comparison" if root in COMPARED else "tests joined"), "both"


def grows(bound) -> bool:
    """Whether a bound over sizes alone grows with each, so that no coordinate's range is cut by it."""
    if isinstance(bound, tuple):
        return (bound[0] == "add/2" or bound[0] == "multiply/2" and any(isinstance(p, int) and p > 0 for p in bound[1:])) and all(
            grows(part) for part in bound[1:]
        )
    return True


class Question:
    def __init__(self, held: dict) -> None:
        self.polyhedron = not held["text"]
        tests = [tree(test.split()) for test in held["tests"]]
        if self.polyhedron:
            both = tests[0] if tests else 1
            for test in tests[1:]:
                both = ("logicaland/2", both, test)
            tests = [both]
        self.tests, self.told = tests, held["told"]
        names: dict[str, str] = {}
        texts = [prefix(test, names) for test in tests]
        given = {name: (low, high, bound and tree(bound.split())) for name, low, high, bound in held["ranges"]}
        ranged = {name for name, (low, _, _) in given.items() if low is not None}
        self.text = " | ".join(held["text"]) or " && ".join(spelled(tree(test.split())) for test in held["tests"])
        self.read = set().union(*map(reads, tests))
        self.outside: set[str] = set()
        for test in tests:
            why_outside(test, self.read if self.polyhedron else ranged, True, self.outside)
        # The coordinates in reach of the bounds, and whether a range follows another or a size that is a name.
        reach, left = set(), sorted(self.read)
        while left:
            if (name := left.pop()) not in reach and name in given:
                reach.add(name)
                left += sorted(reads(given[name][2])) if given[name][2] is not None else []
        bounds = {name: given[name][2] for name in reach if name in ranged and given[name][2] is not None}
        self.follows = any(reads(bound) & ranged for bound in bounds.values())
        sized = {name for name, bound in bounds.items() if reads(bound) - ranged}
        self.sized = bool(sized) or any(given[name][1] is not None and given[name][1] >= STAND_IN for name in reach)
        if any(not grows(bounds[name]) for name in sized):
            self.outside.add("a bound that is no growing sum of sizes")
        self.ranges = {}
        for name in sorted(reach & ranged):
            low, high, bound = given[name]
            if isinstance(bound, int):
                high = min(high, bound - 1)
            self.ranges[name] = (low, high, bound if name not in sized and reads(bound or 0) else None)
        if self.polyhedron:
            self.ranges = {name: (None, None, None) for name in sorted(self.read)}
        order = sorted(names, key=lambda name: int(names[name][1:]))
        order += sorted(reach - set(order))
        for name in order:
            names.setdefault(name, f"v{len(names)}")
        spelled_ranges = [f"{low}..{high} {'-' if b is None else prefix(b, names)}" for low, high, b in (given.get(n, (None,) * 3) for n in order)]
        self.key = ("polyhedron" if self.polyhedron else "", *texts, *spelled_ranges)
        self.by: Counter = Counter()
        self.time: Counter = Counter()
        self.computing: list[int] = []
        self.calls: dict[tuple, list[int]] = defaultdict(lambda: [0] * 4)

    @cache
    def level(self, need: str) -> str:
        if self.outside:
            return "outside"
        if self.follows:
            return "3"
        if not any(mixed(test) for test in self.tests):
            return "1" if len(self.read) < 2 else "2"
        return "2" if self.by_equality(need) else "3"

    def by_equality(self, need: str) -> bool:
        """Whether the question is only of sums that are equal everywhere: where each test ahead fails, the first holds."""
        if need == "both" or len(self.tests) > 1:
            return False
        return equal_everywhere(self.tests[0], need == "everywhere") == "equal"

    @cache
    def kind(self) -> str:
        """What the comparisons of two coordinates are made of."""
        held = [one for test in self.tests for one in mixed(test)]
        ops = {op for one in held for op in operations(one)}
        kinds = sorted({KINDS[op] for op in ops if op in KINDS})
        kind = "with a " + ", a ".join(kinds) if kinds else "plain sums"
        if not held:
            kind = "none"
        return f"{kind}; a range follows a coordinate" if self.follows else kind

    def arguments(self) -> str:
        """Of a question whether two trips pass the same arguments, the highest level of an argument alone."""
        parts, left = [], [self.tests[0]]
        while left:
            e = left.pop()
            if isinstance(e, tuple) and e[0] == "logicaland/2":
                left += e[1:]
            elif isinstance(e, tuple) and e[0] == "equal/2":
                parts.append(e[1])
        if self.follows or self.outside:
            return "a range follows a coordinate" if self.follows else "outside"
        return str(max((3 if mixed(part) else 2 if len(reads(part)) > 1 else 1) for part in parts))

    def coarse(self) -> str:
        kind = self.kind()
        if self.follows:
            return "a range follows a coordinate"
        if kind == "plain sums":
            return kind
        return "with a choice, a least or a greatest" if "choice" in kind or "least" in kind else "with a quotient or a remainder"

    def coordinates(self) -> int:
        return max((len(reads(one)) for test in self.tests for one in mixed(test)), default=2)

    def lines(self, whole: bool) -> bytes:
        ranges = []
        for name in self.ranges if whole else sorted(self.read):
            low, high, bound = self.ranges[name]
            ranges.append(f"{name} {'-' if low is None else low} {'-' if high is None else high} {'-' if bound is None else prefix_of(bound)}")
        return ("\n".join(ranges) + "\n\n" + "\n".join(map(prefix_of, self.tests))).encode()

    def said(self) -> str:
        names = [f"{n} in {low}..{high + 1}" + (f", {n} < {spelled(b)}" if b is not None else "") for n, (low, high, b) in self.ranges.items() if low is not None]
        return f"`{self.text}`" + (f" ({'; '.join(names)})" if names else " (no ranges told)" if self.polyhedron else "")


def prefix_of(e) -> str:
    return " ".join([e[0], *map(prefix_of, e[1:])]) if isinstance(e, tuple) else str(e)


SIGNS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "floordivide": "//", "remainder": "%", "less": "<", "lessequal": "<="}
SIGNS |= {"greater": ">", "greaterequal": ">=", "greater_equal": ">=", "equal": "==", "notequal": "!=", "logicaland": "&&", "logicalor": "||"}


def spelled(e) -> str:
    if not isinstance(e, tuple):
        return str(e).lstrip("$")
    op = e[0].split("/")[0]
    if op == "?":
        return f"({spelled(e[1])} ? {spelled(e[2])} : {spelled(e[3])})"
    if op in SIGNS:
        return f"({spelled(e[1])} {SIGNS[op]} {spelled(e[2])})"
    return f"{op}({', '.join(map(spelled, e[1:]))})"


def load(paths: list[str]) -> tuple[dict, Counter, Counter, list[str]]:
    questions: dict = {}
    unanswered = []
    tallies, times = Counter(), Counter()
    for path in paths:
        for line in open(path):
            held = json.loads(line)
            if "work" in held:
                continue
            if "tally" in held:
                tallies[held["tally"]] += held["times"]
                times[held["tally"]] += held["ns"]
                continue
            new = Question(held)
            if held["told"] == "unfinished":
                who, need = asker(held["by"][0][0], new.tests)
                unanswered.append(f"{Path(path).name.split('.')[0]}, level {new.level(need)}, {who}, {held['by'][0][4] / 1e9:.0f} s: {new.said()}")
                continue
            one = questions.setdefault(new.key, new)
            if one.told != new.told:
                one.told = f"{one.told}|{new.told}"
            for who, within, calls, computed, took, computing, least in held["by"]:
                who, need = asker(who, new.tests)
                here = one.calls[who, need, within]
                for at, value in enumerate((calls, computed, took, computing)):
                    here[at] += value
                if computed:
                    one.computing.append(least)
    return questions, tallies, times, unanswered


def table(head: list[str], rows: list[list]) -> str:
    rows = [[f"{held:,}" if isinstance(held, int) else str(held) for held in row] for row in rows]
    line = "|" + "---|" + "---:|" * (len(head) - 1)
    return "\n".join(["| " + " | ".join(head) + " |", line, *("| " + " | ".join(row) + " |" for row in rows)]) + "\n"


def shares(questions: dict, by) -> list[list]:
    """For each class `by` gives a question and one asker of it: the distinct questions, the calls, those computed and the
    time, each with its share."""
    distinct, calls, computed, took = defaultdict(set), Counter(), Counter(), Counter()
    for key, question in questions.items():
        for (who, need, within), held in question.calls.items():
            if (name := by(question, who, need, within)) is None:
                continue
            distinct[name].add(key)
            calls[name] += held[0]
            computed[name] += held[1]
            took[name] += held[2]
    every, all_calls, all_time = len(questions), sum(calls.values()), sum(took.values())
    part = lambda n, of: f"{100 * n / of:.1f}%" if of else "-"
    rows = []
    for name in sorted(distinct, key=str):
        n = len(distinct[name])
        rows.append([name, n, part(n, every), calls[name], part(calls[name], all_calls), computed[name], f"{took[name] / 1e6:.2f}", part(took[name], all_time)])
    return [*rows, ["all", every, "", all_calls, "", sum(computed.values()), f"{all_time / 1e6:.2f}", ""]]


HEAD = ["distinct", "share", "calls", "share", "computed", "ms", "share of time"]


def hold(questions: dict, cap: int, whole: int) -> tuple[list[list], list[str], list[str], list[tuple]]:
    """Each question decided by its values, beside what the decision told. The last list holds the time by values to the
    bound, that of the decision, the level and the question."""
    lib = ctypes.CDLL(str(Path(__file__).parent / "liblevels.so"))
    lib.decide.argtypes = [ctypes.c_char_p, ctypes.c_bool, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
    lib.decide.restype = None

    def ask(question: Question, every: bool, most: int) -> list[int]:
        out = (ctypes.c_int64 * 6)()
        lib.decide(question.lines(every), every, most, out)
        return list(out)

    counts: dict[str, Counter] = defaultdict(Counter)
    wrong, left, timed = [], [], []
    for question in questions.values():
        needs = {need for _, need, _ in question.calls}
        levels = {question.level(need) for need in needs}
        if "outside" in levels:
            continue
        level = min(levels)
        # An equality of level 2 is told to hold everywhere or not, and no more.
        equal = level == "2" and any(mixed(test) for test in question.tests)
        fails = equal and "nowhere" in needs
        name = "2, an equality" if equal else level
        count = counts[name]
        count["questions"] += 1
        told = question.told

        def agrees(out: list[int], half: bool) -> bool:
            holds, not_all = out[1], out[2]
            said = "nowhere" if not holds else "neither" if not_all else "everywhere"
            # A polyhedron is told to have a point or none.
            if question.polyhedron or (half and fails):
                return (said == "nowhere") == (told == "nowhere")
            if half:
                return (said == "everywhere") == (told == "everywhere")
            return said == told

        for every, most in ((True, whole), (False, cap)):
            if not every and level == "3":
                continue
            way = "every point" if every else "to the bound"
            out = ask(question, every, most)
            if out[0]:
                count[f"{way}: left"] += 1
                if not every:
                    left.append(f"level {name}, {'a period past 2^22' if out[0] == 2 else 'not read'} or over {cap:,} points: {question.said()}")
                continue
            count[f"{way}: held"] += 1
            count[f"{way}: points"] += out[4]
            count[f"{way}: ns"] += out[5]
            count[f"{way}: decision"] += min(question.computing, default=0)
            count[f"{way}: slower"] += out[5] > min(question.computing, default=0)
            if not every:
                timed.append((out[5], min(question.computing, default=0), name, question))
            if not agrees(out, equal and not every):
                count[f"{way}: contradicted"] += 1
                wrong.append(f"level {name}, {way}: told `{told}`, by values holds somewhere {out[1]}, fails somewhere {out[2]}: {question.said()}")
    rows = []
    for name, count in sorted(counts.items()):
        for way in ("every point", "to the bound"):
            if name == "3" and way == "to the bound":
                continue
            held = count[f"{way}: held"]
            rows.append(
                [name, way, count["questions"], held, count[f"{way}: left"], count[f"{way}: contradicted"], count[f"{way}: points"]]
                + [f"{count[f'{way}: ns'] / 1e6:.2f}", f"{count[f'{way}: decision'] / 1e6:.2f}", count[f"{way}: slower"]]
            )
    return rows, wrong, left, timed


def report(name: str, questions: dict, tallies: Counter, times: Counter, unanswered: list[str], args) -> dict:
    print(f"\n# {name}\n")
    print(f"Asked and not answered when the process was stopped, in no table: {len(unanswered)}\n")
    print("\n".join(f"- {one[:900]}" for one in unanswered) + "\n")
    print(table(["level", *HEAD], shares(questions, lambda q, who, need, within: q.level(need))))
    print("Who asked:\n")
    print(table(["asker", *HEAD], shares(questions, lambda q, who, need, within: who)))
    print("Who asked, by level:\n")
    print(table(["asker, level", *HEAD], shares(questions, lambda q, who, need, within: f"{who}, {q.level(need)}")))
    print("Asked inside an exact range:\n")
    print(table(["inside", *HEAD], shares(questions, lambda q, who, need, within: str(within))))
    print("Level 3, by kind:\n")
    kind = lambda q, who, need, within: q.kind() if q.level(need) == "3" else None
    print(table(["kind", *HEAD], shares(questions, kind)[:-1]))
    print("Level 3, by kind, in four:\n")
    print(table(["kind", *HEAD], shares(questions, lambda q, w, n, i: q.coarse() if q.level(n) == "3" else None)[:-1]))
    print("Repeated work, by the loops its arguments read (each stands twice in the question):\n")
    loops = lambda q: len({name.removeprefix("_again_") for name in q.read})
    print(table(["loops", *HEAD], shares(questions, lambda q, w, n, i: str(loops(q)) if w == "repeated work" else None)[:-1]))
    print("Repeated work, by the level of its arguments, each alone at one trip (the highest):\n")
    print(table(["level", *HEAD], shares(questions, lambda q, w, n, i: q.arguments() if w == "repeated work" else None)[:-1]))
    print("Level 3, by asker and kind:\n")
    print(table(["asker, kind", *HEAD], shares(questions, lambda q, w, n, i: f"{w}: {q.kind()}" if q.level(n) == "3" else None)[:-1]))
    print("Level 3, by the most coordinates one comparison reads:\n")
    print(table(["coordinates", *HEAD], shares(questions, lambda q, w, n, i: str(q.coordinates()) if q.level(n) == "3" else None)[:-1]))
    half = lambda q, w, n, i: "an equality, both asked" if q.level(n) == "3" and not q.follows and n == "both" and q.by_equality("everywhere") else None
    print("Level 3 whose half `everywhere` is of level 2:\n")
    print(table(["", *HEAD], shares(questions, half)[:-1]))
    print("Level 2, an equality of sums over several coordinates:\n")
    print(table(["", *HEAD], shares(questions, lambda q, w, n, i: w if q.level(n) == "2" and any(map(mixed, q.tests)) else None)[:-1]))
    print("Outside, by why:\n")
    print(table(["why", *HEAD], shares(questions, lambda q, w, n, i: " and ".join(sorted(q.outside)) or None)[:-1]))
    print("A named size or its stand-in is read:\n")
    print(table(["level, sized", *HEAD], shares(questions, lambda q, w, n, i: f"{q.level(n)}, {'a named size' if q.sized else 'numbers'}")))
    print("What was told:\n")
    print(table(["level, told", *HEAD], shares(questions, lambda q, w, n, i: f"{q.level(n)}, {q.told}")))
    print("Counted beside the decision:\n")
    print(table(["what", "times", "ms"], [[what, n, f"{times[what] / 1e6:.2f}"] for what, n in sorted(tallies.items())]))
    print("Held to the values:\n")
    rows, wrong, left, timed = hold(questions, args.cap, args.whole)
    print(table(["level", "tried at", "questions", "held", "left out", "contradicted", "points", "ms by values", "ms of the decision", "slower by values"], rows))
    print(f"Contradicted: {len(wrong)}\n")
    print("\n".join(f"- {one}" for one in wrong[:60]))
    print(f"\nLeft out at the bound: {len(left)}\n")
    print("\n".join(f"- {one[:300]}" for one in left[:12]))
    timed.sort(key=lambda one: -one[0])
    print("\nBy values to the bound, the questions the values take most of:\n")
    rows = []
    for first in (10, 100, 1000, len(timed)):
        by_values, decided = sum(one[0] for one in timed[:first]), sum(one[1] for one in timed[:first])
        rows.append([f"the first {min(first, len(timed)):,}", f"{by_values / 1e6:.2f}", f"{decided / 1e6:.2f}"])
    print(table(["questions", "ms by values", "ms of the decision"], rows))
    for took, decided, level, q in timed[:3]:
        print(f"- {took / 1e3:,.0f} us by values, {decided / 1e3:,.0f} us by the decision, level {level}: {q.said()[:300]}")
    long = [q for q in questions.values() if q.computing and min(q.computing) > 1e8]
    took = sum(calls[2] for q in long for calls in q.calls.values()) / 1e6
    print(f"\nOver 0.1 s each: {len(long)} questions, {took:,.0f} ms in all, {Counter(level for q in long for level in [q.kind()])}\n")
    print("\nThe slowest ten, each as first computed:\n")
    level_of = lambda q: "/".join(sorted({q.level(need) for _, need, _ in q.calls}))
    slow = sorted((q for q in questions.values() if q.computing), key=lambda q: -min(q.computing))[:10]
    for q in slow:
        print(f"- {min(q.computing) / 1e3:,.0f} us, level {level_of(q)}, {'/'.join(sorted({w for w, _, _ in q.calls}))}, told `{q.told}`: {q.said()[:420]}")
    print("\nTypical questions, by how often they are asked:\n")
    for level in ("1", "2", "3", "outside"):
        held = [q for q in questions.values() if level_of(q) == level]
        held.sort(key=lambda q: -sum(calls[0] for calls in q.calls.values()))
        # Every twentieth of the hundred asked most and of the rest, so that no one spelling fills the list.
        picked = held[:4] + held[4 :: max(1, (len(held) - 4) // 7)][:7]
        for q in picked:
            asked = sum(calls[0] for calls in q.calls.values())
            print(f"- level {level}, {asked:,} calls, {'/'.join(sorted({w for w, _, _ in q.calls}))}, told `{q.told}`: {q.said()[:300]}")
    return {"name": name, "distinct": len(questions), "contradicted": wrong, "left": left}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--json")
    parser.add_argument("--cap", type=int, default=1_000_000)
    parser.add_argument("--whole", type=int, default=65_536)
    args = parser.parse_args()
    sets = {f"The {name} tests": glob.glob(f"{args.out}/tests-{name}.*") for name in ("forms", "settles", "answers")}
    sets["The three tests together"] = [path for paths in sets.values() for path in paths]
    real = {re.search(r"real-(\d+)\.", path)[1]: path for path in glob.glob(f"{args.out}/real-*")}
    sets["Ten programs of the RTX 5090's golden"] = [real[index] for index in HANDFUL if index in real]
    sets["Every program of the RTX 5090's golden"] = list(real.values())
    ended = {str(run["program"]) for run in map(json.loads, open(f"{args.out}/lowered.with")) if "seconds" in run}
    sets["Every program that was lowered, without 127 and 128"] = [real[i] for i in sorted(ended - {"127", "128"}) if i in real]
    print("The ten programs:", "; ".join(f"{index}, {what}" for index, what in HANDFUL.items() if index in real))
    for path in sorted(glob.glob(f"{args.out}/lowered.with*")):
        runs = [json.loads(line) for line in open(path)]
        failed = [run for run in runs if "failed" in run]
        runs = [run for run in runs if "failed" not in run]
        print("".join(f"Not lowered: program {run['program']}, {run['failed']}\n" for run in failed), end="")
        for label, picked in (("the ten", [r for r in runs if str(r["program"]) in HANDFUL]), ("every program", runs)):
            seconds, kernels = sum(r["seconds"] for r in picked), sum(r["kernels"] for r in picked)
            print(f"Lowered, {Path(path).name.split('.')[1]} the record, {label}: {len(picked)} programs, {kernels} kernels, {seconds:.1f} s")
    lowered = [json.loads(line) for path in glob.glob(f"{args.out}/lowered.with") for line in open(path)]
    seconds = {str(run["program"]): run["seconds"] for run in lowered if "seconds" in run}
    spent = {}
    for index, path in real.items():
        by = [one for line in open(path) for one in json.loads(line).get("by", [])]
        spent[index] = (sum(one[4] for one in by) / 1e9, sum(one[4] for one in by if one[0].endswith("outline.rs")) / 1e9)
    whole = [index for index in spent if index in seconds]
    print(f"Of {sum(seconds[i] for i in whole):.1f} s of lowering {len(whole)} programs, the decision takes {sum(spent[i][0] for i in whole):.1f} s,")
    print(f"and {sum(spent[i][1] for i in whole):.1f} s of it for repeated work. The programs it takes most of:\n")
    most = sorted(spent, key=lambda index: -spent[index][0])[:25]
    rows = [[index, f"{seconds[index]:.1f}" if index in seconds else "stopped", f"{spent[index][0]:.1f}", f"{spent[index][1]:.1f}"] for index in most]
    print(table(["program", "s of lowering", "s of the decision", "s for repeated work"], rows))
    kept = [report(name, *load(paths), args) for name, paths in sets.items() if paths]
    if args.json:
        Path(args.json).write_text(json.dumps(kept))


if __name__ == "__main__":
    main()
