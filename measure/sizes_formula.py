"""The count decisions beside the true counts at every size, and beside a count written as a formula in the size.

    python measure/sizes_formula.py OUT_DIR/decisions.json [--show CLASS] [--most N]

Reads what `decisions.py --json` writes. A decision that follows a named size is held to its true counts at each size from
2 to the number that stood there (one trip repeats nothing, and at 0 there is nothing). `bounded` is a range `0..n of 8`,
whose bound is 8; `extent` is a loop `0..n`, which the solver counts as one of 2^30 trips, so the sizes held lie far
below its bound. Two counts are one formula where they are equal at every such size; `formula right` says what the test
"the two counts are one formula" would have decided: the box is filled where they are, and the value is repeated work
where they are not."""

import argparse
import json
from collections import Counter, defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("found")
parser.add_argument("--show")
parser.add_argument("--most", type=int, default=3)
args = parser.parse_args()


def polynomial(values):
    """Whether values at sizes in a row are those of a polynomial, or None where they are too few to tell."""
    values = list(values)
    few = len(values) < 6
    while len(values) > 1:
        if len(set(values)) == 1:
            return True
        values = [after - before for before, after in zip(values, values[1:], strict=False)]
    return None if few else False


counts, shown = defaultdict(Counter), defaultdict(list)
for line in open(args.found):
    row = json.loads(line)
    record = row["record"]
    if "decision" not in record or not row["group"].endswith("follows a name"):
        continue
    repeats = record["decision"] == "repeats"
    at = {int(size): found["counts"] for size, found in row["sizes"].items()}
    held = {size: pair for size, pair in at.items() if size >= 2}
    if not held:
        continue
    said = {cells < trips if repeats else trips >= cells for cells, trips in held.values()}
    spelled = "extent" if any(high >= 1 << 29 for given in record["given"] for _, _, high, _ in given) else "bounded"
    group = f"{record['decision']}, {spelled}"
    if said == {record["held"]}:
        name = "the rule is right at every size"
    elif len(said) == 1:
        name = "the rule is wrong at every size"
    else:
        name = "the right answer turns with the size"
        if spelled == "bounded":
            last = held[max(held)]
            right = (last[0] < last[1] if repeats else last[1] >= last[0]) == record["held"]
            name += f", the rule is {'right' if right else 'wrong'} at the bound"
    one = all(cells == trips for cells, trips in held.values())
    formula = one != repeats
    if len(said) == 1:
        name += f"; formula {'right' if {formula} == said else 'wrong'}"
    name += f" (the rule says {'yes' if record['held'] else 'no'}{', with no count' if None in record['counts'] else ''})"
    counts[group][name] += 1
    kinds = {polynomial(pair[side] for _, pair in sorted(held.items())) for side in (0, 1)}
    counts[f"{group}: both counts a polynomial in the size"][
        "no" if False in kinds else "too few sizes to tell" if None in kinds else "yes"
    ] += 1
    shown[f"{group}: {name}"].append((row, at))
for group in sorted(counts):
    print(f"\n{group}: {sum(counts[group].values())}")
    for name, count in counts[group].most_common():
        print(f"  {name}: {count}")
for row, at in shown[args.show][: args.most] if args.show else ():
    print("-----", row["tests"][:2], json.dumps(row["record"])[:700])
    print("   ", at)
