"""The deploy join key — ``Op.deploy_identity`` over the schedule-free lowered Loop-IR body.

What these pin: (a) the key hashes the canonical lowered body, not the term — kernels whose
epilogues differ only within one compute-unit op cluster (``relu`` vs ``tanh``) share the key
while their term hashes differ, because their schedule evidence transfers; (b) DISCRIMINATION —
a cross-cluster op change moves the key, and so does an extent change (the extent fingerprint,
folded in beside the body digest)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from tests.compiler.helpers import same_computation


def _tile(body: Body):
    graph = Graph()
    graph.add_node(LoopOp(body=body), [], Tensor("out", (1,)), node_id="out")
    graph.outputs = ["out"]
    return Pipeline.build(["tile/lift"], select=["lift"]).run(graph).nodes["out"].op


def _matmul_tile(epilogue_op: str | None = None, k_extent: int = 128, n_outer: bool = False):
    result, epilogue = ("acc", "") if epilogue_op is None else ("outv", f"\n                outv = {epilogue_op}(acc)")
    outer, inner = ("n in 0..64", "m in 0..32") if n_outer else ("m in 0..32", "n in 0..64")
    return _tile(
        parse_body(
            f"""
        for {outer}:
            for {inner}:
                for k in 0..{k_extent}:
                    xv = load x[m, k]
                    wv = load w[n, k]
                    prod = multiply(xv, wv)
                    acc <- add(acc, prod) over k{epilogue}
                out[m, n] = {result}
        """
        )
    )


def test_two_epilogues_key_apart() -> None:
    """Two operations are two kernels, whatever unit of the card computes them: no identity collapses them."""
    epilogues = [_matmul_tile(op) for op in ("relu", "tanh", "abs")]
    for with_io in (False, True):
        assert len({tile.identity_key(with_io=with_io) for tile in epilogues}) == len(epilogues)


def test_the_key_is_the_terms_not_the_source_nests() -> None:
    """The derived body binds the free coordinates with the term's own loops, in the order the
    tree declares them, so the source nest's spelling of its parallel loops does not reach the
    key: ``for m: for n`` and ``for n: for m`` lift to one term and one identity."""
    assert _matmul_tile().loop_body == _matmul_tile(n_outer=True).loop_body
    assert _matmul_tile().identity_key(with_io=True) == _matmul_tile(n_outer=True).identity_key(with_io=True)


def test_extent_moves_the_key() -> None:
    assert _matmul_tile(k_extent=128).identity_key(with_io=True) != _matmul_tile(k_extent=64).identity_key(with_io=True)


def test_a_load_that_leaves_its_type_unsaid_keys_as_one_that_says_it() -> None:
    """A load's type is its buffer's fact. A program that enters at the lift may leave it unsaid, where fusion writes it
    on every load: one kernel, one identity and one name of its recurrence."""

    def lifted(said: str):
        text = f"""
sub start(p in 0..4) -> x:
  {said}x = load X[p]
sub state(t in 0..3, p in 0..4) -> v seed start[X]:
  old = recur(t - 1, p)
  {said}w = load W[t]
  v = old * w
for t in 0..3:
  for i in 0..4:
    y = call state[W, X](t, i)
    out[t, i] = y
"""
        graph = Graph()
        for name, extent in (("X", 4), ("W", 3)):
            graph.add_node(InputOp(), [], Tensor(name, (extent,), "f16"), node_id=name)
        graph.add_node(LoopOp(body=parse_body(text)), ["X", "W"], Tensor("out", (3, 4), "f16"), node_id="out")
        graph.inputs, graph.outputs = ["X", "W"], ["out"]
        lift = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
        (node,) = (node for node in lift.nodes.values() if isinstance(node.op, TileOp))
        return node.op.with_io(lift, node)

    unsaid, said = lifted(""), lifted("f16 ")
    assert unsaid.state_routes == said.state_routes and len(said.state_routes) == 1
    assert unsaid.identity_key(with_io=True) == said.identity_key(with_io=True)


def test_identity_key_lattice() -> None:
    """One function, one lattice: the named identities are points of ``identity_key``, and each
    flag folds in exactly one fact."""
    tile = _matmul_tile("relu", k_extent=128)
    assert tile.identity_key() == tile.identity_key()
    assert tile.identity_key(with_io=True) == tile.identity_key(with_io=True)
    assert tile.identity_key(with_io=True, with_knobs=True) == tile.identity_key(with_io=True, with_knobs=True)
    base = _matmul_tile("relu", k_extent=128)
    knobbed = replace(base, knobs={**base.knobs, "TILE": "f4"})
    assert knobbed.identity_key(with_io=True) == tile.identity_key(with_io=True), "knobs stay out without the flag"
    assert knobbed.identity_key(with_io=True, with_knobs=True) != tile.identity_key(with_io=True, with_knobs=True)


# ``v`` depends on ``b`` alone, and a product under a loop over ``i`` reads it too.
_READ_UNDER_A_LOOP = """
for b in 0..6:
  f32 q = load g[b]
  v = sigmoid(q)
  T[b] = v
  for i in 0..12:
    for d in 0..16:
      f32 p = load u[i, d]
      s <- add(s, p) over d
    for e in 0..16:
      f32 r = load u[i, e]
      t = r * s
      z = t * v
      W[i, b, e] = z
"""
# The stored value is one along ``r``: every row of ``T`` holds it.
_ONE_ALONG_THE_ROWS = """
for r in 0..2:
  for i in 0..12:
    for d in 0..16:
      f32 p = load u[r, i, d]
      s <- add(s, p) over d
    for b in 0..5:
      f32 q = load g[i, b]
      v = sigmoid(q)
      for e in 0..16:
        f32 y = load u[r, i, e]
        w = s * y
        V[r, b, i, e] = w
        z = w * v
        W[r, b, i, e] = z
      T[r, b, i] = v
"""


@pytest.mark.known_gap(
    "under-a-loop-and-outside",
    "under-a-loop",
    raises=ValueError,
    reason=(
        "known gap (#1710, name-twice): a kernel that binds a name twice, or reads it ahead of its definition, is "
        "refused (loop/ir.py _validate) or keeps both definitions; main's normal form names them apart"
    ),
)
@pytest.mark.parametrize(
    "text",
    [
        _READ_UNDER_A_LOOP,
        _READ_UNDER_A_LOOP.replace("  T[b] = v\n", "  T[b] = v\n  x = v * v\n  X[b] = x\n"),
        _ONE_ALONG_THE_ROWS,
    ],
    ids=["under-a-loop", "under-a-loop-and-outside", "one-along-the-rows"],
)
def test_a_lifted_kernel_written_back_is_the_kernel_it_came_from(text: str) -> None:
    """A value read under a loop it does not depend on is defined again there, and stored at its own scope alone. So
    each cell is stored once, and the kernel computes what the program does."""
    body = parse_body(text)
    tile = _tile(body)
    assert len(tile.stored_body.writes) == len(body.writes)
    assert same_computation(LoopOp(body=tile.stored_body).body, LoopOp(body=body).body)
