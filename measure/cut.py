"""The cut of a finite set of cells into boxes (``cut.rs``), built where it is older than its source."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BUDGET = 20_000_000_000  # steps the search of one set may look at


def _built():
    source, built = HERE / "cut.rs", HERE / "libcut.so"
    if not built.exists() or built.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["rustc", "--edition=2024", "-O", "--crate-type=cdylib", "-o", built, source], check=True)
    made = ctypes.CDLL(str(built)).cut
    made.argtypes = [ctypes.c_void_p, *[ctypes.c_size_t] * 3, ctypes.c_uint64, ctypes.c_void_p]
    made.restype = ctypes.c_int64
    return made


_cut = _built()


def cut(cells, most_edges=None, budget=BUDGET):
    """The boxes the rule cuts ``cells``, distinct and in their order, into: ``(corner, edges, extents)`` each, as
    ``peel.peel`` gives them. ``None`` where the budget ran out."""
    held = np.ascontiguousarray(cells, dtype=np.int64)
    count, width = held.shape
    out = np.empty(4 * count + 4, dtype=np.int64)
    wrote = _cut(held.ctypes.data, count, width, most_edges or width, budget, out.ctypes.data)
    if wrote < 0:
        return None
    boxes, at = [], 0
    while at < wrote:
        corner, edges = held[out[at]], int(out[at + 1])
        sides = out[at + 2 : at + 2 + 2 * edges].reshape(edges, 2)
        boxes.append((
            tuple(corner.tolist()),
            tuple(tuple((held[one] - corner).tolist()) for one, _ in sides),
            tuple(sides[:, 1].tolist()),
        ))  # fmt: skip
        at += 2 + 2 * edges
    return boxes
