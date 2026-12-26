"""Hold the rule that cuts cells into boxes against what the solver answers, on every table of a dump.

    PYTHONPATH=. python measure/measure.py DUMP_PREFIX OUT.json [--cap CELLS] [--brute CELLS] [--budget STEPS] [--jobs N]

Writes one record a table to OUT.json; ``report.py`` counts them.
"""

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor

import cut
import numpy as np
import peel
import tables

NO_SUM = re.compile(r"[/%?<>=]|minimum|maximum")


def slim(cells):
    """``cells`` without the arguments that are one number at every cell or repeat one ahead: neither moves an order,
    an edge or an extent. And which arguments are left."""
    kept, seen = [], set()
    for at in range(cells.shape[1]):
        column = cells[:, at]
        if (column != column[0]).any() and column.tobytes() not in seen:
            seen.add(column.tobytes())
            kept.append(at)
    return cells[:, kept], kept


def distinct(cells):
    """The distinct rows of ``cells`` in their order. As ``np.unique(cells, axis=0)``, by one integer a row where one
    holds it."""
    if not cells.size:
        return cells[:1]
    low, sides = cells.min(axis=0), np.ptp(cells, axis=0) + 1
    if np.prod(sides, dtype=float) >= 2.0**62:
        return np.unique(cells, axis=0)
    weights = np.append(np.cumprod(sides[:0:-1])[::-1], 1)
    return cells[np.unique((cells - low) @ weights, return_index=True)[1]]


def forwards(edge):
    first = next((x for x in edge if x), 0)
    return tuple(-x for x in edge) if first < 0 else tuple(edge)


def measured(job):
    table, cap, brute, budget = job
    answer = table["answer"]
    out = {
        "table": table["table"], "given": table["given"], "answer": answer, "solves": table["solves"],
        "asked": {name: sorted(set(tests)) for name, tests in table["asked"].items()},
        "groups": [[places, taken, sides, sorted(set(tests))] for (places, taken, sides), tests in table["groups"].items()],
        "plain": not any(NO_SUM.search(entry) for row in table["table"] for entry in row),
        "bounded": any(b and not b.lstrip("-").isdigit() for under in table["given"] for *_, b in under),
    }  # fmt: skip
    try:
        by_place = [distinct(held) for held in tables.cells(table)]
    except tables.Unlisted as why:
        return {**out, "unlisted": str(why)}
    held = distinct(np.concatenate(by_place))
    out["cells"] = len(held)
    out["by_place"] = [len(place) for place in by_place]
    out["met"] = sum(out["by_place"]) - len(held)
    if not len(held):
        return {**out, "unlisted": "no cell: a loop of no trips"}
    if answer:
        sides, image, corner, edges, sums = tables.answered(table)
        found = distinct(image)
        rank = int(np.linalg.matrix_rank(edges)) if edges.size else 0
        out["box"] = {
            "sides": sides, "volume": int(np.prod(sides, dtype=np.int64)), "image": len(found), "sums": sums, "rank": rank,
            "covers": found.shape == held.shape and bool((found == held).all()), "edges": edges.tolist(),
        }  # fmt: skip
    small, kept = slim(held)
    out["kept"] = kept
    cells = [tuple(cell) for cell in small.tolist()]
    start = time.perf_counter()
    # A set over the cap is cut only where it is one box, which takes no search.
    boxes = cut.cut(small, budget=budget if len(held) <= cap else 0) if kept else [((), (), ())]
    out["seconds"] = time.perf_counter() - start
    if boxes is None:
        return {**out, "over": "cells" if len(held) > cap else "steps"}
    out["cut"] = boxes
    if answer and len(boxes) == 1 and sums:
        ours = sorted((forwards([edge[at] for at in kept]), side) for edge, side in zip(edges.tolist(), sides))
        out["same"] = ours == sorted(zip(boxes[0][1], boxes[0][2]))
    # With no budget only a set that is one box is cut. Which places a box of the cut holds cells of, and whether a place whose own cells are one box is split by it.
    if len(boxes) > 1:
        places = [{tuple(cell) for cell in place[:, kept].tolist()} for place in by_place]
        made = [peel.cells_of(*box) for box in boxes]
        out["from"] = [[at for at, place in enumerate(places) if box & place] for box in made]
        whole = [at for at, place in enumerate(places) if place and cut.cut(sorted(place), budget=0)]
        out["whole"] = whole
        out["split"] = [at for at in whole if not any(places[at] <= box for box in made)]
        # The same cells with the arguments listed the other way round, and the cut told in the first order again.
        turned = cut.cut(sorted(cell[::-1] for cell in cells), budget=budget)
        out["turned"] = turned and {frozenset(box) for box in made} == {
            frozenset(cell[::-1] for cell in peel.cells_of(*box)) for box in turned
        }
    if len(cells) <= brute:
        out["listed"] = cells
    return out


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("dump")
    args.add_argument("out")
    args.add_argument("--cap", type=int, default=4096, help="the most cells of a set that is no one box to cut")
    args.add_argument("--brute", type=int, default=64, help="the most cells of a set kept for ``check.py``")
    args.add_argument("--budget", type=int, default=cut.BUDGET, help="the most steps the search of one set looks at")
    args.add_argument("--jobs", type=int, default=8)
    args = args.parse_args()
    start = time.time()
    solves, held = tables.load(args.dump)
    jobs = [(table, args.cap, args.brute, args.budget) for table in held]
    with ProcessPoolExecutor(args.jobs) as pool:
        out = list(pool.map(measured, jobs, chunksize=1))
    json.dump({"solves": solves, "cap": args.cap, "budget": args.budget, "brute": args.brute, "tables": out}, open(args.out, "w"))
    print(f"{solves} solves, {len(out)} tables, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
