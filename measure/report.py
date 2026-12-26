"""Count what ``measure.py`` wrote: the classes of the comparison, the cut beside what the rule makes of the places
today, and the digits. ``--list CLASS`` prints the tables of a class, ``--case NAME`` those a case asked.

    python measure/report.py OUT.json [--list CLASS | --case NAME] [--most N]
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

CASES = Path(__file__).parents[1] / "tests/compiler/forms/cases"

# Who asks, by the file and the function of the call.
CALLERS = {
    "outline.rs:1052": "subroutine", "outline.rs:943": "repeats", "siblings.rs:962": "loops shared",
    "siblings.rs:1086": "stored by then", "digits.rs:84": "one number", "advance.rs:106": "copies", "copies.rs:337": "copies",
}  # fmt: skip


def named(table):
    """The cases and the kernels that asked, the form cases first."""
    tests = {test for held in table["asked"].values() for test in held}
    names = {re.sub(r"^.*::\w+?\[(.*)\] \(call\)$", r"\1", test): "test_forms" not in test for test in tests}
    # The test that makes every seed once more names none.
    names = {name: other for name, other in names.items() if "::" not in name} or names
    return sorted(names, key=lambda name: (names[name], name))


def of(table):
    """The class of a table."""
    if "cut" not in table:
        return "not listed or cut"
    boxes, box = len(table["cut"]), table.get("box")
    if table["cells"] == 1:
        return "one cell"
    if not box:
        return f"{'one box' if boxes == 1 else 'boxes'}: no answer"
    more = box["volume"] > table["cells"]
    digits = box["sums"] and box["rank"] < len(box["sides"])
    if boxes == 1:
        same = "bigger" if more else "digits" if digits else "no sums"
        return "one box: " + ("same" if table.get("same") else same)
    return f"boxes: {'bigger' if more else 'filled'}, {'digits' if digits else 'sums' if box['sums'] else 'no sums'}"


def canonical(rows, given):
    """The table of ``rows`` with each coordinate named by where it is first read, as the solver names it."""
    names, bounds = [], {name: bound for under in given for name, _, _, bound in under}

    def add(text):
        names.extend(name for name in dict.fromkeys(re.findall(r"_c\d+", text)) if name not in names)

    for text in (text for row in rows for text in row):
        add(text)
    for name in names:
        add(bounds.get(name) or "")

    def to(text):
        return re.sub(r"_c\d+", lambda name: f"_c{names.index(name[0])}", text)

    under = [sorted([to(name), low, high, bound and to(bound)] for name, low, high, bound in held) for held in given]
    return json.dumps([[[to(text) for text in row] for row in rows], under])


def today(table, by, places=None):
    """What the rule makes of the places of ``table``: the places of each subroutine and its box. Those it leaves are
    read again, which their own table says, and stand under ``None`` where it holds no such table or is no subroutine."""
    places = places or list(range(len(table["table"])))
    if not table["groups"]:
        return [(None, places)]
    ((_, taken, sides, _), *_) = table["groups"]
    rest = [at for at in range(len(places)) if at not in taken]
    made = [([places[at] for at in taken], sides)] if taken else []
    if not taken or not rest:
        return made or [(None, places)]
    other = by.get(canonical([table["table"][at] for at in rest], [table["given"][at] for at in rest]))
    left = [places[at] for at in rest]
    return made + (today(other, by, left) if other else [(None, left)])


def printed(table, by):
    print("---", of(table), "|", ", ".join(named(table)[:3]), "|", ", ".join(CALLERS[name] for name in table["asked"]))
    for row, under in zip(table["table"], table["given"]):
        print("   ", row, " ".join(f"{name}:{low}..{high}" for name, low, high, _ in under))
    box = table.get("box")
    print(f"    {table.get('cells')} cells, by place {table.get('by_place')}, the answer's box {box and box['sides']}", end=" ")
    print(box and table["answer"]["stands"], "today", today(table, by) if len(table["table"]) > 1 else "")
    held = table.get("from") or [None] * 99
    for (corner, edges, extents), places in list(zip(table.get("cut", []), held))[:8]:
        sides = " + ".join(f"{tuple(edge)} x{extent}" for edge, extent in zip(edges, extents)) or "one cell"
        print(f"      {tuple(corner)}: {sides}", "" if places is None else f"places {places}")
    if len(table.get("cut", [])) > 8:
        print(f"      and {len(table['cut']) - 8} more")


def counted(title, rows, columns):
    """A table of counts: ``rows`` are pairs of a row and a column."""
    held = Counter(rows)
    print(f"\n{title}\n| | {' | '.join(columns)} |\n| --- |{' ---: |' * len(columns)}")
    for row in sorted({row for row, _ in held}):
        print(f"| {row} | {' | '.join(str(held[row, column]) for column in columns)} |")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("out")
    args.add_argument("--list")
    args.add_argument("--case")
    args.add_argument("--most", type=int, default=20)
    args = args.parse_args()
    held = json.load(open(args.out))
    all_ = held["tables"]
    by = {canonical(table["table"], table["given"]): table for table in all_}
    if args.list or args.case:
        picked = [t for t in all_ if args.list and of(t) == args.list or args.case and any(args.case in n for n in named(t))]
        for table in sorted(picked, key=lambda table: table.get("cells", 0))[: args.most]:
            printed(table, by)
        return
    print(f"{held['solves']} solves, {len(all_)} distinct tables")
    print("not listed:", Counter(table["unlisted"] for table in all_ if "unlisted" in table))
    print("not cut:", Counter(table["over"] for table in all_ if "over" in table), "caps", held["cap"], held["budget"])
    files = {"forms": "test_forms", "settles": "test_settles", "answers": "test_answers"}
    in_file = {name: [t for t in all_ if any(f in test for h in t["asked"].values() for test in h)] for name, f in files.items()}
    print({name: len(held) for name, held in in_file.items()})
    several = [table for table in all_ if len(table["table"]) > 1]
    columns = ["all", "one place", "several places", *files]
    rows = [(of(t), c) for t in all_ for c in ("all", "several places" if len(t["table"]) > 1 else "one place")]
    counted("Tables by class", rows + [(of(t), name) for name, held in in_file.items() for t in held], columns)
    callers = list(dict.fromkeys(CALLERS.values()))
    counted("Tables of several places by who asks", [(of(t), c) for t in several for c in {CALLERS[n] for n in t["asked"]}], callers)
    counted("Tables of one place by who asks",
            [(of(t), c) for t in all_ if len(t["table"]) == 1 for c in {CALLERS[n] for n in t["asked"]}], callers)  # fmt: skip
    print("\nplaces that share a cell:", sum(t.get("met", 0) > 0 for t in several), "of", len(several))
    alike = [t for t in several if "met" in t and set(t["by_place"]) == {t["cells"]}]
    print("every place reads all the cells:", len(alike))

    ruled = [table for table in several if table["groups"]]
    print(f"\nPlaces the rule makes subroutines of: {len(ruled)} tables")
    rows, cases = [], {}
    for table in ruled:
        if "cut" not in table:
            continue
        made = today(table, by)
        groups = [places for places, _ in made if places]
        does = "one subroutine" if len(groups) == 1 and len(groups[0]) == len(table["table"]) else "some of them" if groups else "none"
        if len(table["cut"]) == 1:
            how = "one box"
        elif any(sum(at in places for places in table["from"]) > 1 for at in range(len(table["table"]))):
            how = "boxes, a place in more than one"
        else:
            how = "boxes, each place in one"
        for name in ("all", *[name for name, held in in_file.items() if table in held]):
            rows.append((f"{how}: today {does}", name))
        if table in in_file["forms"]:
            cases.setdefault(f"{how}: today {does}", set()).update(name.split("/")[0] for name in named(table))
    counted("The cut beside the rule today", rows, ["all", *files])
    for row, names in sorted(cases.items()):
        print(f"  {row}, the form cases:", ", ".join(sorted(name for name in names if (CASES / f"{name}.loop").exists())))
    alone = [table for table in all_ if len(table["table"]) == 1 and table["groups"] and "cut" in table]
    print(f"\nA value the rule makes a subroutine at its one place: {len(alone)} tables, cut in boxes:",
          sum(len(t["cut"]) > 1 for t in alone), {name: (sum(t in alone for t in h), sum(t in alone and len(t["cut"]) > 1 for t in h)) for name, h in in_file.items()})  # fmt: skip

    cut = [table for table in all_ if len(table.get("cut", [])) > 1]
    for title, held in (
        ("all", cut),
        ("several places", [t for t in cut if len(t["table"]) > 1]),
        ("the rule's", [t for t in cut if t in ruled]),
    ):
        print(f"\nNo one box, {title}: {len(held)}; boxes:", sorted(Counter(len(t["cut"]) for t in held).items()))
        print("  a place that is one box by itself is split:", sum(bool(t["split"]) for t in held if len(t["table"]) > 1))
        print("  another cut with the arguments listed the other way round:", sum(t["turned"] is False for t in held))
        single = [t for t in held if any(not edges for _, edges, _ in t["cut"])]
        print("  a cell left alone:", len(single))
    one = [t for t in cut if len(t["table"]) == 1]
    print("\nOne place cut in boxes:", len(one), {name: sum(t in one for t in held) for name, held in in_file.items()})
    kinds = Counter(
        ("a quotient, clamp or choice" if not t["plain"] else "sums") + (", a loop to the trip of another" if t["bounded"] else "")
        for t in one
    )
    print("  ", kinds)

    digits = [t for t in all_ if t.get("box") and t["box"]["sums"] and t["box"]["rank"] < len(t["box"]["sides"]) and "cut" in t]
    print(
        f"\nDigits, the parameters of a sum depend on each other: {len(digits)}, {sum(len(t['kept']) == 1 for t in digits)} of one argument"
    )
    for title, held in (
        ("one argument", [t for t in digits if len(t["kept"]) == 1]),
        ("several", [t for t in digits if len(t["kept"]) > 1]),
    ):
        for name, of_places in (
            ("one place", [t for t in held if len(t["table"]) == 1]),
            ("several places", [t for t in held if len(t["table"]) > 1]),
        ):
            print(
                f"  {title}, {name}:",
                sorted(Counter((len(t["cut"]), "filled" if t["box"]["volume"] == t["cells"] else "bigger") for t in of_places).items()),
            )


if __name__ == "__main__":
    main()
