"""Hold the fast cut to the brute force of ``peel.py`` on every distinct set of cells ``measure.py`` kept.

    python measure/check.py OUT.json [--cells N] [--jobs N]

The brute force looks at boxes of 3 edges at most, so the fast cut is held to that limit where it runs with it, and both
run once more with no limit on the sets of more than 3 arguments and at most 14 cells.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import cut
import peel


def agreed(cells):
    peel.MOST_EDGES = 3
    limited = peel.peel(cells) == cut.cut(cells, 3)
    free = None
    if len(cells[0]) > 3 and len(cells) <= 14:
        peel.MOST_EDGES = len(cells[0])
        free = peel.peel(cells) == cut.cut(cells)
    return limited, free


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("out")
    args.add_argument("--cells", type=int, default=16)
    args.add_argument("--jobs", type=int, default=8)
    args = args.parse_args()
    start = time.time()
    held = [table["listed"] for table in json.load(open(args.out))["tables"] if "listed" in table]
    sets = {tuple(map(tuple, cells)) for cells in held if cells[0] and len(cells) <= args.cells}
    sets = sorted(sets, key=len, reverse=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        found = list(pool.map(agreed, sets))
    differ = [cells for cells, (limited, free) in zip(sets, found) if not limited or free is False]
    print(f"{len(sets)} distinct sets of at most {args.cells} cells, {sum(len(c) > 1 for c in sets)} of more than one;")
    print(f"{sum(free is not None for _, free in found)} of them with no limit on the edges too; {len(differ)} differ")
    print(f"{time.time() - start:.0f} s")
    for cells in differ[:5]:
        print(cells)


if __name__ == "__main__":
    main()
