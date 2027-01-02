"""The lift keeps what a kernel computes.

Loop IR states the facts of a computation and Tile IR takes the decisions (the IR ``ARCHITECTURE.md``, "The boundary
between Loop IR and Tile IR"), so the tile the lift forms computes what its kernel does. Each kernel a fresh lowering
of the repository goldens' traced programs writes is lifted, its tile is lowered to loops again, and the two bodies
are asked for what they store:

* Under the laws of real numbers they store the same, every one. A tile that did not would be another computation.
* Under the key's own laws they store the same too, but for the one reassociation the lift is licensed to take: the
  factors of a storage decode that a sum does not move are applied once behind the sum (``_decode_split``). That
  changes a rounding and nothing else, which is what the first check says of it.

A fusion by a recipe is a later pass and is not read here: the key reads no carried state of a recipe. The default lane
holds the RTX 5090's programs; the ``goldens`` lane holds every card's.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from emmy.emmy_ir import NotTold, fingerprint

from emmy.compiler.graph import Graph
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import typed
from emmy.compiler.ir.stmt import Body
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.search.golden import GoldenFile
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, document_of, repository_golden_paths
from tests.compiler.helpers import golden_lane

_LIMIT = 2_000_000
# What the lift names a sum whose decode factors it applies behind it (``_hoisted``).
_BEHIND_THE_SUM = "__sum"


def _programs(every: bool) -> dict[str, tuple[Path, int]]:
    programs: dict[str, tuple[Path, int]] = {}
    with repository_golden_paths() as paths:
        for path in paths:
            if not every and golden_lane(path):
                continue
            for index, program in enumerate(GoldenFile.load(path).programs):
                programs.setdefault(json.dumps(program, sort_keys=True), (path, index))
    return programs


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One node per program: every one where the ``goldens`` marker is selected, else those of the default lane."""
    if "index" not in metafunc.fixturenames:
        return
    selected = "goldens" in (metafunc.config.getoption("-m") or "")
    marks = (pytest.mark.goldens,) if selected else ()

    def label(path: Path, index: int) -> str:
        name = path.stem if path.parent == _RECORDS_DIR else f"{path.parent.parent.name}/{path.stem}"
        return f"{name}/program-{index}"

    programs = _programs(every=selected).values()
    metafunc.parametrize(("path", "index"), [pytest.param(*at, id=label(*at), marks=marks) for at in programs])


def _stored(body: Body, *, real: bool) -> str | None:
    """What ``body`` stores, its buffers told by their names, or ``None`` where the key does not tell it."""
    try:
        return fingerprint(body, _LIMIT, True, real=real)
    except NotTold:
        return None


def lifted_and_lowered(graph: Graph, node_id: str) -> tuple[Body, Body] | None:
    """The kernel of ``node_id`` as the lift reads it, and its tile lowered to loops again. ``None`` for a kernel the
    lift takes through another door: one that carries a buffer of its own, or a piece a split wrote."""
    node = graph.nodes[node_id]
    types = {name: tensor.dtype for name in node.inputs if (tensor := graph.buffer(name)) is not None}
    loop = replace(node.op, body=typed(node.op.body, types))
    try:
        tile = lift_kernel(loop)
        lowered = Body(tuple(tile.op.lower(frozenset(), tile.output_specs, tile.axes)))
    except ValueError:
        return None
    return (loop.body, lowered) if not tile.own_buffers else None


def test_the_lift_keeps_what_every_kernel_of_a_golden_program_computes(path: Path, index: int) -> None:
    fused = Pipeline.build(LOOP_PASSES).run(document_of(path).program(index))
    kernels = [node_id for node_id, node in fused.nodes.items() if isinstance(node.op, LoopOp)]
    assert kernels
    other_numbers, other_rounding = [], []
    for node_id in kernels:
        if (bodies := lifted_and_lowered(fused, node_id)) is None:
            continue
        kernel, tile = bodies
        real = _stored(kernel, real=True), _stored(tile, real=True)
        if None in real:
            continue
        if real[0] != real[1]:
            other_numbers.append(node_id)
        elif _stored(kernel, real=False) != _stored(tile, real=False) and _BEHIND_THE_SUM not in str(tile):
            other_rounding.append(node_id)
    assert other_numbers == [], "a tile that stores other numbers than its kernel"
    assert other_rounding == [], "a tile that rounds otherwise than its kernel, with no decode factor behind a sum"
