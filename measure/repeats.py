"""Answer the recorded questions of repeated work by parts, and hold the answers to those of the decision.

    python measure/repeats.py OUT_DIR [--json PATH] [--false N]

Reads the records `questions.sh` left (a `work` line for each question). `parts.rs` answers each with the theorems of
`proofs/NormalForm/OneToOne.lean` alone. Prints what each step answers, what is left out and why, every answer that is
not the decision's, and the times of both. With `--false N` every Nth answer of the decision is made false first, and the
report says how many of those were found.

The decision's answers, as `outline.rs` reads them: `nowhere` is "does not repeat", `neither` and `everywhere` are
"repeats", and `none` is no answer, which the normalizer takes as "does not repeat"."""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from questions import HANDFUL, prefix, reads, spelled, table, tree

NAMED, WITHIN, HELD = 1, 2, 4  # what `parts.rs` tries beside the steps
LISTED = 2**20


def ends_at_a_name(high: int, bound: str | None) -> bool:
    """Whether a range ends at a size that is a name: 2^30 stands in for it, where a bound that is a number does not."""
    return high >= 2**30 - 1 and not (bound or "").isdigit()


SAID = {"nowhere": "No", "neither": "Repeats", "everywhere": "Repeats", "none": "None"}


class Work:
    """One question, the same under other names: `lines` is what `parts.rs` reads."""

    def __init__(self, held: dict) -> None:
        self.told = held["told"]
        self.coordinates, self.others, self.texts = held["work"], held["others"], held["text"]
        names: dict[str, str] = {}
        for name, *_ in self.coordinates:
            names[name] = f"c{len(names)}"
        arguments = [tree(one.split()) for one in held["arguments"]]
        self.unread = any("@" in one for one in held["arguments"])
        spelled_arguments = [f"a {self.spell(one, names)}" for one in arguments]
        pending = [bound for *_, bound in self.coordinates if bound]
        for bound in pending:
            self.spell(tree(bound.split()), names)
        given = {name: (low, high, bound) for name, low, high, bound in self.others}
        lines = []
        for name, low, high, bound in self.coordinates:
            lines.append(f"c {names[name]} {low} {high} {self.spell(tree(bound.split()), names) if bound else '-'}")
        for name in [*names, *sorted(set(given) - set(names))]:
            if name in given:
                low, high, bound = given[name]
                bound = self.spell(tree(bound.split()), names) if bound else "-"
                names.setdefault(name, f"c{len(names)}")
                lines.append(f"p {names[name]} {'-' if low is None else low} {'-' if high is None else high} {bound}")
        self.back = {new: old for old, new in names.items()}
        self.lines = "\n".join([*lines, *spelled_arguments])
        self.calls = [0] * 4
        self.least = None

    @staticmethod
    def spell(e, names: dict[str, str]) -> str:
        for name in sorted(reads(e)):
            names.setdefault(name, f"c{len(names)}")
        return prefix(e, names)

    def said(self) -> str:
        def ranges(held: list) -> str:
            def one(name: str, low: int, high: int, bound: str | None) -> str:
                under = f"{name} < {spelled(tree(bound.split()))}" if bound and not bound.lstrip("-").isdigit() else ""
                span = f"{name} in {low}..{high + 1}" if not ends_at_a_name(high, bound) else f"{name} from {low}"
                return f"{span}, {under}" if under else span

            return "; ".join(one(*each) for each in held if each[1] is not None)

        kept = list(dict.fromkeys(self.texts))
        others = f"; the same at both: {ranges(self.others)}" if ranges(self.others) else ""
        return f"{ranges(self.coordinates)}{others}: " + ", ".join(f"`{one}`" for one in kept)


class Answered:
    def __init__(self, lib, work: Work) -> None:
        out = ctypes.create_string_buffer(1 << 16)

        def ask(ways: int, listed: int = LISTED, most: int = 0) -> list[str]:
            lib.by_parts(work.lines.encode(), ways, listed, most, out, len(out))
            return out.value.decode().splitlines()

        def short(ways: int, listed: int = LISTED) -> tuple[str, int]:
            said, took = ask(ways, listed)[0].split()[:2]
            return said, int(took)

        head, *parts = ask(0, most=65_536)
        head, self.left = head.split("|", 1)
        self.all, took, values, follows, self.whole = head.split()
        self.took, self.values, self.follows = int(took), int(values), follows == "true"
        self.parts = []
        for part in parts:
            what, shape, names = part.split("|")
            said, step, by = what.split(" ", 2)
            self.parts.append((said, int(step), by, shape, [work.back[name] for name in names.split()]))
        # The part that answers: the one that repeats, or the last step any group needed.
        order = {"its values listed": 1, "its box listed": 1, "a small step searched": 1}
        picked = [part for part in self.parts if part[0] == self.all] or [part for part in self.parts if part[0] == "Repeats"]
        self.part = max(picked, key=lambda part: (part[1], order.get(part[2], 0)), default=None)
        if self.all == "Left" and not self.left:
            self.left = f"step {self.part[1]}, {self.part[2]}"
            if self.part[1] == 5:
                self.left += f": {self.part[3]}"
        self.named = self.left.endswith("a named size") or "named size" in self.left
        # What a list of the first values of a named size would say.
        self.listed = short(NAMED)[0] if self.named else ""
        self.lists = any("listed" in by or "too l" in by for _, _, by, *_ in self.parts)
        # The same with fewer listed, and with what is tried beside the steps.
        same = (self.all, self.took)
        self.also = {f"at most {most:,} listed": short(0, most) if self.lists else same for most in (2**8, 2**12, 2**16)}
        self.also[f"at most {LISTED:,} listed"] = same
        self.also["a box inside the trips too"] = short(WITHIN) if self.follows else same
        self.also["a settled coordinate held too (no theorem)"] = short(HELD) if any(p[1] > 3 for p in self.parts) or self.left else same
        self.also["both"] = short(WITHIN | HELD) if self.follows or any(p[1] > 3 for p in self.parts) or self.left else same
        few = (2**12, WITHIN | HELD)
        self.also["both, at most 4,096 listed"] = short(few[1], few[0])

    def step(self) -> str:
        return f"{self.part[1]}, {self.part[2]}"


def load(paths: list[str]) -> dict[str, Work]:
    works: dict[str, Work] = {}
    for path in paths:
        for line in open(path):
            held = json.loads(line)
            if "work" not in held:
                continue
            new = Work(held)
            one = works.setdefault(new.lines, new)
            assert one.told == new.told, (one.told, new.told, one.lines)
            for at, value in enumerate(held["calls"][:4]):
                one.calls[at] += value
            one.least = min(held["calls"][4], one.least or held["calls"][4])
    return works


def whole_time(paths: list[str]) -> int:
    """The nanoseconds of the decision on every question, whoever asked it."""
    held = (json.loads(line) for path in paths for line in open(path))
    return sum(calls[4] for one in held if "by" in one for calls in one["by"])


def report(name: str, works: dict[str, Work], answers: dict[str, Answered], every: int, whole: int) -> dict:
    print(f"\n# {name}\n")
    held = [(work, answers[key]) for key, work in works.items()]
    told = [SAID[work.told] for work, _ in held]
    if every:
        told = [{"No": "Repeats", "Repeats": "No"}.get(one, one) if at % every == 0 else one for at, one in enumerate(told)]
    n, all_time = len(held), sum(work.calls[2] for work, _ in held)
    calls = sum(work.calls[0] for work, _ in held)
    ms = lambda ns: f"{ns / 1e6:,.2f}"
    part = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"

    def rows(key, first: list[str]) -> str:
        counts: dict[str, Counter] = defaultdict(Counter)
        for (work, one), said in zip(held, told):
            if (label := key(work, one)) is None:
                continue
            for at in (label, "all"):
                count = counts[at]
                count["questions"] += 1
                count["calls"] += work.calls[0]
                count["agree"] += one.all == said
                count["contradicted"] += {one.all, said} == {"No", "Repeats"}
                count["not told"] += said == "None"
                count["parts"] += one.took
                count["least"] += work.least
                count["lists"] += one.lists
                count["time"] += work.calls[2]
        order = [label for label in sorted(counts) if label != "all"] + ["all"] * bool(counts)
        head = [*first, "questions", "share", "calls", "agree", "contradicted", "that list", "ms by parts", "ms of the decision, first", "ms of the decision, all calls", "share of its time"]
        return table(head, [
            [label, c["questions"], part(c["questions"], n), c["calls"], c["agree"], c["contradicted"], c["lists"], ms(c["parts"]), ms(c["least"]), ms(c["time"]), part(c["time"], all_time)]
            for label in order for c in [counts[label]]
        ])

    print(f"{n:,} distinct questions, {calls:,} calls, {ms(all_time)} ms of the decision. It told: {dict(Counter(told))}\n")
    known_time = sum(work.calls[2] for work, one in held if one.all != "Left")
    print(f"The decision on every question, whoever asks: {ms(whole)} ms. Repeated work is {part(all_time, whole)} of it, and the "
          f"questions of it that are answered by parts {part(known_time, whole)}.\n")
    print("Answered, by the last step needed:\n")
    print(rows(lambda w, a: None if a.all == "Left" else a.step(), ["step"]))
    print("Of these, by the answer:\n")
    print(rows(lambda w, a: None if a.all == "Left" else a.all, ["answer"]))
    print("Of these, by whether anything was listed:\n")
    print(rows(lambda w, a: None if a.all == "Left" else "a list" if a.lists else "the facts alone", ["with"]))
    print("Left out, by why (`agree` and the times by parts say nothing here):\n")
    print(rows(lambda w, a: a.left if a.all == "Left" else None, ["why"]))
    print("Left out, by the bounds that read another coordinate, and what the decision told:\n")

    def bounds(w, a):
        held = [spelled(tree(bound.split())) for *_, bound in w.coordinates if bound and not bound.lstrip("-").isdigit()]
        return ", ".join(sorted({*held})) or "none"

    print(rows(lambda w, a: f"`{bounds(w, a)}`, {SAID[w.told]}" if a.all == "Left" else None, ["bounds"]))
    print("Groups of several coordinates that are no sums (step 5), answered, by shape:\n")
    print(rows(lambda w, a: a.part[3] if a.all != "Left" and a.part[1] == 5 else None, ["shape"]))
    print("What more was needed:\n")

    def more(w, a):
        kinds = [f"each value of a parameter ({'answered' if a.all != 'Left' else 'left out'})"] if a.values else []
        kinds += [f"a range follows another coordinate ({'answered' if a.all != 'Left' else 'left out'})"] if a.follows else []
        sized = any(ends_at_a_name(high, bound) for _, _, high, bound in w.coordinates)
        kinds += [f"a coordinate of a named size ({'answered' if a.all != 'Left' else 'left out'})"] if sized else []
        return " and ".join(kinds) or None

    print(rows(more, ["what"]))
    print("Other ways:\n")
    lines = []
    for way in held[0][1].also if held else []:
        got = [(w, *a.also[way], s) for (w, a), s in zip(held, told)]
        known = [(w, said, took, s) for w, said, took, s in got if said != "Left"]
        lines.append([way, len(known), part(len(known), n), sum({said, s} == {"No", "Repeats"} for _, said, _, s in known), ms(sum(took for *_, took, _ in got)),
                      ms(sum(took for *_, took, _ in known)), ms(sum(w.least for w, *_ in known)), part(sum(w.calls[2] for w, *_ in known), all_time)])
    print(table(["way", "answered", "share", "contradicted", "ms by parts, every question", "ms by parts, the answered", "ms of the decision on these, first", "share of its time"], lines))
    groups: dict[str, Counter] = defaultdict(Counter)
    for _, one in held:
        for said, step, by, *_ in one.parts:
            groups[f"{step}, {by}"][said] += 1
    print("Groups looked at, by step (a question with one that repeats looks at no more):\n")
    print(table(["step", "does not repeat", "repeats", "left"], [[step, c["No"], c["Repeats"], c["Left"]] for step, c in sorted(groups.items())]))
    named = Counter((one.listed, said) for (_, one), said in zip(held, told) if one.named)
    print(f"Left out for a named size; what the list of its first values says, and what the decision told: {dict(named)}\n")
    checked = [(one.whole, one.all, said) for (_, one), said in zip(held, told) if one.whole != "Left"]
    print(f"All trips tried, where they are at most 65,536: {len(checked):,} questions. By parts agrees {sum(w == a for w, a, _ in checked):,}, "
          f"left out {sum(a == 'Left' for _, a, _ in checked):,}, contradicted {sum(a not in (w, 'Left') for w, a, _ in checked):,}. "
          f"The decision agrees {sum(w == s for w, _, s in checked):,}, contradicted {sum(s not in (w, 'None') for w, _, s in checked):,}.\n")
    wrong = [(w, a, s) for (w, a), s in zip(held, told) if {a.all, s} == {"No", "Repeats"}]
    if every:
        false = sum(SAID[w.told] != s for (w, _), s in zip(held, told))
        found = sum(SAID[w.told] != s for w, _, s in wrong)
        left = sum(SAID[w.told] != s and a.all == "Left" for (w, a), s in zip(held, told))
        print(f"Made false: {false}; found: {found}; of questions left out: {left}; contradicted that were not made false: {len(wrong) - found}\n")
        return {}
    print(f"Contradicted: {len(wrong)}\n")
    for w, a, s in wrong[:60]:
        print(f"- by parts {a.all} ({a.step()}), the decision {s}, all trips {a.whole}: {w.said()}")
    known = [(w, a) for w, a in held if a.all != "Left"]
    print("The slowest ten of the decision, first answers:\n")
    for w, a in sorted(held, key=lambda one: -one[0].least)[:10]:
        print(f"- {w.least / 1e3:,.0f} us, by parts {a.took / 1e3:,.1f} us, {a.all} ({a.step() if a.all != 'Left' else a.left}): {w.said()[:500]}")
    print("\nThe slowest ten by parts:\n")
    for w, a in sorted(known, key=lambda one: -one[1].took)[:10]:
        print(f"- {a.took / 1e3:,.0f} us, the decision {w.least / 1e3:,.0f} us, {a.all} ({a.step()}): {w.said()[:500]}")
    slower = sum(a.took > w.least for w, a in known)
    print(f"\nSlower by parts: {slower:,} of {len(known):,}\n\nTypical questions:\n")
    steps: dict[str, list] = defaultdict(list)
    for w, a in sorted(held, key=lambda one: -one[0].calls[0]):
        steps[f"step {a.step()}" if a.all != "Left" else f"left out, {a.left}"].append((w, a))
    for step in sorted(steps):
        many = steps[step]
        for w, a in many[:3] + many[3 :: max(1, (len(many) - 3) // 7)][:7]:
            print(f"- {step}, {a.all if a.all != 'Left' else w.told}, {w.calls[0]:,} calls: {w.said()[:400]}")
    return {"name": name, "questions": n, "contradicted": [w.said() for w, _, _ in wrong]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--json")
    parser.add_argument("--false", type=int, default=0)
    args = parser.parse_args()
    lib = ctypes.CDLL(str(Path(__file__).parent / "liblevels.so"))
    lib.by_parts.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int64, ctypes.c_char_p, ctypes.c_size_t]
    lib.by_parts.restype = None
    real = {re.search(r"real-(\d+)\.", path)[1]: path for path in glob.glob(f"{args.out}/real-*")}
    ended = {str(run["program"]) for run in map(json.loads, open(f"{args.out}/lowered.with")) if "seconds" in run}
    slow = {"127", "128"}
    lowered = sorted(ended - slow, key=int)
    sets = {
        "The form, settle and answer tests": glob.glob(f"{args.out}/tests-*"),
        "Ten programs of the RTX 5090's golden": [real[index] for index in HANDFUL if index in real],
        f"The {len(lowered)} programs that were lowered, without 127 and 128": [real[index] for index in lowered if index in real],
        "Programs 127 and 128": [real[index] for index in sorted(slow) if index in real],
        "Every record, the programs that were stopped too": [*glob.glob(f"{args.out}/tests-*"), *real.values()],
    }
    loaded = {name: load(paths) for name, paths in sets.items() if paths}
    answers: dict[str, Answered] = {}
    for works in loaded.values():
        for key, work in works.items():
            if key not in answers:
                answers[key] = Answered(lib, work)
    kept = [report(name, works, answers, args.false, whole_time(sets[name])) for name, works in loaded.items()]
    if args.json:
        Path(args.json).write_text(json.dumps(kept))


if __name__ == "__main__":
    main()
