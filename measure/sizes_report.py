"""What `values.py` found, counted: `python measure/sizes_report.py OUT.json [--show CLASS]`."""

import argparse
import json
from collections import Counter, defaultdict

FAULTS = ("value", "infinite", "cells")  # what is another answer
SOFT = ("start", "no number")


def faults(found):
    """The classes of what differs at one size."""
    out = set()
    for key in ("numbers", "infinities"):
        if key in found:
            kind = found[key][0]
            out.add(kind if kind in SOFT else "differs")
    out |= {key for key in ("reads", "form fails", "invalid", "long") if key in found}
    return out or {"agrees"}


parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--show")
parser.add_argument("--most", type=int, default=5)
args = parser.parse_args()
rows = [json.loads(line) for line in open(args.out)]
base = {(row["set"], row["name"], row["level"]): row for row in rows if not row["how"]}
kernels, sizes, shown = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
for row in rows:
    if row["how"]:
        group = row["how"].split()[-1]
    else:
        group = "given, a range that follows" if row["ranged"] else "given"
    own = set()
    if "stopped" in row:
        own = {"stopped"}
    elif "refused" in row:
        own = {"refused"}
    given = base[row["set"], row["name"], row["level"]]
    before = faults(given["sizes"].get("all", {})) if "refused" not in given and "stopped" not in given else {"refused"}
    for size, found in row["sizes"].items():
        for kind in faults(found):
            if row["how"]:
                if kind != "agrees" and kind in before:
                    kind += ", the kernel as given too"
                elif kind != "agrees":
                    kind += " at size 0" if size == "0" else " at the bound too" if faults(row["sizes"][str(row["bound"])]) & {kind} else " below the bound"
            sizes[group][kind] += 1
            own.add(kind)
    for kind in own:
        kernels[group][kind] += 1
        shown[f"{group}: {kind}"].append(row)
for group in kernels:
    print(f"\n{group}: {sum(('given' if not r['how'] else r['how'].split()[-1]) == group.split(',')[0] for r in rows)} kernels, {sum(sizes[group].values())} sizes")
    for kind, count in kernels[group].most_common():
        print(f"  {kind}: {count} kernels, {sizes[group][kind]} sizes")
if args.show:
    for row in shown[args.show][: args.most]:
        print("=====", row["label"], row["level"], row.get("refused", ""))
        print({size: {k: v for k, v in found.items() if k != "steps"} for size, found in row["sizes"].items() if faults(found) != {"agrees"}})
        print(row["text"], "\n-- form\n" + row.get("form", ""))
