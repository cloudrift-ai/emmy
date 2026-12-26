"""Brute force: cut a finite set of integer cells into boxes, by a rule that reads the cells alone.

Rule: take the least cell left. Of the boxes that have it as corner and lie inside the cells left, take the one with
the most cells; of those the one with the fewest edges; of those the one whose list of edges is least; of those the
one whose list of extents is greatest (the least edge runs longest). Remove it, repeat.
A box has independent edges, each forwards, in rising order, and every extent is at least 2 (the proved lemma).
"""

from fractions import Fraction
from itertools import combinations, product

MOST_EDGES = 3  # the scratch script's own limit, a name here so that it can be lifted


def rank(vectors):
    rows = [[Fraction(x) for x in v] for v in vectors]
    r = 0
    for col in range(len(rows[0]) if rows else 0):
        pivot = next((i for i in range(r, len(rows)) if rows[i][col] != 0), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][col] != 0:
                f = rows[i][col] / rows[r][col]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def add(p, v, a=1):
    return tuple(x + a * y for x, y in zip(p, v))


def cells_of(corner, edges, extents):
    return {
        tuple(c + sum(a * v[i] for a, v in zip(coefficients, edges)) for i, c in enumerate(corner))
        for coefficients in product(*(range(n) for n in extents))
    }


def best_box(left):
    corner = min(left)
    steps = sorted(tuple(x - c for x, c in zip(p, corner)) for p in left if p != corner)
    best = (1, 0, (), ())  # cells, -edges..., kept as (count, edges, extents)
    best_key = (-1, 0, (), ())
    for r in range(1, min(len(corner), MOST_EDGES) + 1):
        for edges in combinations(steps, r):
            if rank(edges) < r:
                continue
            reach = []
            for v in edges:
                n = 1
                while add(corner, v, n) in left:
                    n += 1
                reach.append(n)
            if min(reach) < 2:
                continue
            for extents in product(*(range(2, n + 1) for n in reach)):
                count = 1
                for n in extents:
                    count *= n
                key = (-count, r, edges, tuple(-n for n in extents))
                if key >= best_key and best_key[0] != -1:
                    continue
                if cells_of(corner, edges, extents) <= left:
                    best_key, best = key, (count, r, edges, extents)
    if best_key[0] == -1:
        return corner, (), ()
    return corner, best[2], best[3]


def peel(cells):
    left, boxes = set(cells), []
    while left:
        corner, edges, extents = best_box(left)
        boxes.append((corner, edges, extents))
        left -= cells_of(corner, edges, extents)
    return boxes


def show(name, cells):
    print(f"{name}: {len(set(cells))} cells")
    for corner, edges, extents in peel(cells):
        sides = ", ".join(f"{v} by {n}" for v, n in zip(edges, extents)) or "one cell"
        print(f"   corner {corner}: {sides}")


if __name__ == "__main__":
    show("a box (value a step apart)", [(j, j + p) for j in range(8) for p in range(2)])
    show("a loop beside one cell", [(c, c) for c in range(8)] + [(3, 4)])
    show("cells in no line", [(0, 0), (1, 1), (2, 5)])
    show("offsets in no progression", [(64 * c + o,) for c in range(8) for o in (0, 1, 63)])
    show("rows 0, 1 and 5", [(0,), (1,), (5,)])
    show("two loops that overlap in part, at two places", [(0, r) for r in range(0, 8)] + [(1, r) for r in range(4, 12)])
    show("an L of cells", [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)])
    show("an L of cells, wider", [(i, j) for i in range(4) for j in range(4) if i < 2 or j < 2])
    show("a triangle", [(i, j) for i in range(4) for j in range(i + 1)])
    # the same cells listed in another order give the same cut
    import random

    cells = [(c, c) for c in range(8)] + [(3, 4), (9, 2), (9, 3), (9, 4)]
    cuts = set()
    for seed in range(20):
        random.Random(seed).shuffle(cells)
        cuts.add(tuple(peel(cells)))
    print("one cut for 20 orders of the same cells:", len(cuts) == 1)
