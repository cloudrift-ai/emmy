"""Two loops of one fused kernel that share a name and not an extent stay two loops in the lifted kernel.

Fusion stands the nests of a region side by side, and a loop's name is its nest's own in Loop IR, so a kernel may hold
a loop of 40 and a loop of 12 under one name. A lifted kernel holds one extent for a name (``TileOp.axes``). The CPU
backend cuts such nests into kernels of their own, so its answers say nothing here: each test runs the one lifted
kernel, from outputs of NaN, and asks for every cell.
"""

from __future__ import annotations

from math import prod
from textwrap import dedent

import numpy as np
import pytest
import torch

from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.kernel.ir import Grid
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import loops_apart
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.pure.fold import binding_extents
from emmy.compiler.ir.loop.shared import loops_shared
from emmy.compiler.ir.stmt import Accum, Body, Loop, Write, optimize_body, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._free_axes import canonical_free_axes
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, realize
from emmy.compiler.tensor import Tensor
from tests.compiler.helpers import compile_with_kernels, host_kernel, uncut

_SILU = "lambda h, x, y: (x * torch.nn.functional.silu(h), y * torch.nn.functional.silu(h))"
_WIDE_AND_NARROW = ((8, 1), (8, 40), (8, 12))

# (the program, the shapes of what it takes)
_PROGRAMS = {
    "two-maps": (_SILU, _WIDE_AND_NARROW),
    "two-maps-the-narrow-one-first": (_SILU, ((8, 1), (8, 12), (8, 40))),
    "two-sums": ("lambda h, x, y: ((x * h).sum(-1), (y * h).sum(-1))", _WIDE_AND_NARROW),
    "a-map-and-a-sum": ("lambda h, x, y: (x * torch.exp(h), (y * torch.exp(h)).sum(-1))", _WIDE_AND_NARROW),
    "two-products": ("lambda h, x, y: (torch.exp(h) @ x, torch.exp(h) @ y)", ((8, 16), (16, 40), (16, 12))),
    "three-maps": ("lambda h, x, y: (x * torch.exp(h), y * torch.exp(h), torch.exp(h) + 1)", ((8, 1, 1), (8, 5, 7), (8, 3, 11))),
    "scores-under-another-rows-maximum": (
        "lambda x, y: torch.exp(x[None, :, :] - x.amax(-1)[:, None, None]).sum(-1)",
        ((6, 32), (6, 32)),
    ),
    "distance-to-another-rows-mean": ("lambda x, y: ((x[None, :, :] - x.mean(-1)[:, None, None]) ** 2).sum(-1)", ((6, 32), (6, 32))),
    "product-of-crossed-rows": (
        "lambda x, y: ((torch.exp(x)[:, None] + y[None]) * (torch.exp(x)[None] + y[:, None])).sum(-1)",
        ((6, 32), (6, 32)),
    ),
    "softmax": ("lambda x, y: torch.softmax(x, -1)", ((6, 32), (6, 32))),
    "a-running-sum-and-a-map": ("lambda x, y: (x.cumsum(-1), torch.exp(y))", ((8, 32), (8, 32))),
    "two-products-of-one-operand": ("lambda x, wg, wu: (x @ wg) * (x @ wu)", ((5, 16), (16, 8), (16, 8))),
    "matmul-scores-under-another-rows-maximum": (
        "lambda x, y: torch.exp((x @ y.T)[None, :, :] - (x @ y.T).amax(-1)[:, None, None]).sum(-1)",
        ((6, 32), (6, 32)),
    ),
}


def _fused(program: str, shapes):
    graph, _, _ = graph_from_code(f"({program})({', '.join(f'torch.randn{shape}' for shape in shapes)})")
    graph = Pipeline.build(LOOP_PASSES).run(graph)
    (node,) = (node for node in graph.nodes.values() if isinstance(node.op, LoopOp))
    return graph, node


def _extents_by_name(body) -> dict[str, set]:
    """The extents of the loops of ``body``, by the loops' name."""
    out: dict[str, set] = {}
    for loop in body.iter_of_type(Loop):
        out.setdefault(loop.axis.name, set()).add(loop.axis.extent)
    return out


def _cells(body) -> list:
    """How many cells each store of ``body`` stores, by its buffer, over its loops and the grid of a card's kernel."""

    def walk(stmts, around: int):
        for stmt in stmts:
            if isinstance(stmt, Write):
                yield stmt.output, around * len(stmt.values)
            axes = (stmt.axis,) if isinstance(stmt, Loop) else stmt.axes if isinstance(stmt, Grid) else ()
            for nested in stmt.nested():
                yield from walk(nested, around * prod(axis.extent.as_static() for axis in axes))

    return sorted(walk(body, 1))


@pytest.mark.parametrize("name", list(_PROGRAMS))
def test_a_lifted_kernel_stores_every_cell_of_every_output(name: str) -> None:
    program, shapes = _PROGRAMS[name]
    graph, fused = _fused(program, shapes)
    rng = np.random.default_rng(1)
    given = [rng.standard_normal(shape, np.float32) for shape in shapes]
    want = eval(program, {"torch": torch})(*map(torch.from_numpy, given))  # noqa: S307 - the program above
    want = dict(zip(graph.outputs, want if isinstance(want, tuple) else (want,), strict=True))

    lifted = Pipeline.build(["tile/lift"], select=["lift", "twisted"]).run(graph)
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    assert node.op.loop_body.unbound_reads() == []
    extents = _extents_by_name(node.op.loop_body)
    assert all(len(own) == 1 for own in extents.values()), extents
    assert all(own == {node.op.axis_of(axis).extent} for axis, own in extents.items())

    kernel = host_kernel(node)
    assert _cells(kernel.written_out().body) == _cells(fused.op.written_out().body)
    unwritten = {output: np.full(want[output].shape, np.nan, np.float32) for output in kernel.outputs}
    got = execute_loop_op_cpp(
        kernel,
        {buffer: array for buffer, array in zip(graph.inputs, given, strict=True) if buffer in kernel.inputs},
        {output: array.shape for output, array in unwritten.items()},
        initial=unwritten,
    )
    for output, array in zip(kernel.outputs, got if isinstance(got, tuple) else (got,), strict=True):
        assert not np.isnan(array).any(), f"{np.isnan(array).sum()} of {array.size} cells of {output} are not stored"
        np.testing.assert_allclose(array, want[output].numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", ["two-maps", "two-maps-the-narrow-one-first", "two-products", "three-maps", "a-running-sum-and-a-map"])
def test_the_grid_of_a_kernel_is_the_loops_its_nests_share(name: str) -> None:
    """Fusion stands the nests of two outputs side by side. The lifted kernel runs them as one over their shared rows, so
    the rows are its grid; two nests with nothing around both leave a kernel no grid, and no schedule to offer."""
    program, shapes = _PROGRAMS[name]
    graph, _ = _fused(program, shapes)
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    assert [axis.extent for axis in node.op.place.free] == [Dim(8)]


def _lifted(program: str, shapes) -> TileOp:
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_fused(program, shapes)[0])
    (tile,) = (node.op for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    return tile


def test_two_products_of_one_operand_are_one_fold_of_two_states() -> None:
    """``(x @ wg) * (x @ wu)``: the two sums walk one range and neither reads the other, so they share their loop and are
    one contraction over the shared operand with a channel each, which one tile takes."""
    tile = _lifted(*_PROGRAMS["two-products-of-one-operand"])
    (contraction,) = (site.node for site in tile.sites if site.node.as_contraction() is not None)
    assert len(contraction.bilinear_channels()) == 2 and len(contraction.operands) == 3


def test_two_products_of_one_normed_operand_are_one_fold_of_two_states() -> None:
    """A gate and an up product read one normed row. Written out, each has its own mean of squares, and the two means
    share their loop: two states of one fold, and one value. So the products share their operand, the kernel is one
    contraction with a channel each beside one mean."""
    normed = "x * torch.rsqrt((x * x).mean(-1, keepdim=True))"
    tile = _lifted(f"lambda x, wg, wu: (({normed}) @ wg) * (({normed}) @ wu)", ((5, 16), (16, 8), (16, 8)))
    (contraction,) = (site.node for site in tile.sites if site.node.as_contraction() is not None)
    assert len(contraction.bilinear_channels()) == 2
    assert len(list(tile.loop_body.iter_of_type(Accum))) == 3


def test_a_softmax_keeps_its_sums_and_its_division_apart() -> None:
    """The division reads the sum, which stands behind its last round: the two loops of 32 stay two."""
    body = _lifted(*_PROGRAMS["softmax"]).loop_body
    assert [loop.axis.extent for loop in body.iter_of_type(Loop) if not loop.is_reduce] == [Dim(6), Dim(32)]
    assert any(loop.is_reduce for loop in body.iter_of_type(Loop))


def test_two_sums_of_one_loop_are_asked_apart_for_their_free_axes() -> None:
    """One sum reads the columns whole, the other a column's place in its block alone. The loops over blocks and columns
    stay two free axes, whether the two sums have a loop each or share one. Both read the loop over the places, so
    neither leaves it and they share theirs."""
    apart = parse_body(
        dedent(
            """
            for i in 0..8:
              for b in 0..4:
                for c in 0..16:
                  for k in 0..32:
                    x = load X[i, k]
                    w = load W[k, 16 * b + c]
                    p = x * w
                    s <- add(s, p) over k
                  for l in 0..32:
                    y = load Y[i, l]
                    v = load V[l, c]
                    q = y * v
                    t <- add(t, q) over l
                  r = s * t
                  O[i, 16 * b + c] = r
            """
        )
    )
    shared = loops_shared(apart)
    assert [sum(loop.is_reduce for loop in body.iter_of_type(Loop)) for body in (apart, shared)] == [2, 1]
    free = lambda body: [loop.axis.extent for loop in (canonical_free_axes(body, {}) or body).iter_of_type(Loop) if not loop.is_reduce]  # noqa: E731
    assert free(apart) == free(shared)


def _fold_rounds(tile: TileOp) -> int:
    """How many rounds of its folds one launch of ``tile`` runs: each cell of the grid runs the body."""
    grid = {axis.name for axis in tile.place.free}

    def walk(stmts, rounds: int) -> int:
        total = 0
        for stmt in stmts:
            inner = rounds * stmt.axis.extent.as_static() if isinstance(stmt, Loop) and stmt.axis.name not in grid else rounds
            total += rounds * isinstance(stmt, Accum) + sum(walk(nested, inner) for nested in stmt.nested())
        return total

    return walk(tile.loop_body, prod(axis.extent.as_static() for axis in tile.place.free))


@pytest.mark.parametrize("rows", [(5,), (3, 5)], ids=["rows", "two-row-axes"])
def test_a_norm_is_a_kernel_over_its_rows(rows) -> None:
    """The mean of squares of a row reads no column, so it stands outside the loop over the columns: the grid is the
    rows, and each row is summed once."""
    shape = (*rows, 32)
    tile = _lifted("lambda x: x * torch.rsqrt((x * x).mean(-1, keepdim=True))", (shape,))
    assert prod(axis.extent.as_static() for axis in tile.place.free) == prod(rows)
    assert _fold_rounds(tile) == prod(shape)


def test_a_sum_of_a_row_leaves_the_columns_of_a_loop_over_every_cell() -> None:
    """One loop stores every cell of a matrix, and the sum reads its row, the loop's high digit. The lift reads the loop
    as the rows and the columns, and the sum stands outside the columns."""
    tile = lift_kernel(
        LoopOp(
            body=parse_body(
                dedent(
                    """
                    for a in 0..160:
                      for k in 0..32:
                        x = load X[a / 32, k]
                        s <- add(s, x) over k
                      y = load X[a / 32, a % 32]
                      z = y / s
                      O[a / 32, a % 32] = z
                    """
                )
            )
        )
    )
    assert [axis.extent for axis in tile.place.free] == [Dim(5)]
    assert _fold_rounds(tile) == 5 * 32


def test_a_cut_takes_out_the_sum_that_sharing_a_loop_repeats() -> None:
    """Two rows scaled by their own mean of squares share the loop over their columns, so each column computes the mean
    again. The cut offers each mean, and with both in pieces of their own every sum is computed once."""
    scaled = "{0} * torch.rsqrt(({0} * {0}).mean(-1, keepdim=True))"
    graph, _ = _fused(f"lambda a, b: ({scaled.format('a')}, {scaled.format('b')})", ((3, 6, 32), (2, 6, 32)))
    (root,) = (n for n in Pipeline.build(["tile/lift"], select=["lift"]).run(graph).nodes.values() if isinstance(n.op, TileOp))
    once = (3 + 2) * 6 * 32
    assert [axis.extent for axis in root.op.place.free] == [Dim(6), Dim(32)]
    assert _fold_rounds(root.op) == 32 * once
    means = tuple(seam for seam in cuttable_seams(root.op) if seam.target is not None)
    pieces = [node.op for node in realize(root, means).nodes.values() if isinstance(node.op, TileOp)]
    assert sum(map(_fold_rounds, pieces)) == once


def test_the_kernel_of_a_card_stores_every_cell() -> None:
    """The one kernel lowered for a card, its loops and its vector stores counted out."""
    program, shapes = _PROGRAMS["two-maps"]
    graph, _, _ = graph_from_code(f"({program})({', '.join(f'torch.randn{shape}' for shape in shapes)})")
    _, kernels = compile_with_kernels(graph, ctx=Context.from_target((12, 0)), decide=uncut())
    (kernel,) = kernels.values()
    stored = {}
    for output, cells in _cells(kernel.body):
        stored[output] = stored.get(output, 0) + cells
    assert sorted(stored.values()) == [8 * 12, 8 * 40]


# Kernels whose loops share a name in other places than side by side at the top.
_KERNELS = {
    "two-sums-in-one-loop": """
        for i in 0..4:
          for k in 0..9:
            x = load X[i, k]
            s <- add(s, x) over k
          for k in 0..5:
            y = load Y[i, k]
            t <- add(t, y) over k
          r = s + t
          O[i] = r
        """,
    "a-sum-under-the-name-of-a-loop-of-another-nest": """
        for i in 0..4:
          for k in 0..9:
            x = load X[i, k]
            s <- add(s, x) over k
          O[i] = s
        for k in 0..5:
          y = load Y[0, k]
          v = y * y
          P[k] = v
        """,
    "the-next-name-is-taken-inside-the-loop": """
        for i in 0..4:
          for a in 0..9:
            x = load X[i, a]
            u = x * x
            O[i, a] = u
        for a in 0..4:
          for a_1 in 0..5:
            y = load Y[a, a_1]
            v = y * y
            P[a, a_1] = v
        """,
}


@pytest.mark.parametrize("name", list(_KERNELS))
def test_a_kernel_stores_what_it_stored_before_the_lift(name: str) -> None:
    loop = LoopOp(body=parse_body(dedent(_KERNELS[name])))
    body = lift_loop_op(loop).loop_body
    assert body.unbound_reads() == []
    lifted = LoopOp(body=body)
    assert all(len(own) == 1 for own in _extents_by_name(lifted.body).values())
    rng = np.random.default_rng(1)
    given = {"X": rng.standard_normal((4, 9), np.float32), "Y": rng.standard_normal((4, 5), np.float32)}
    want, got = ((run,) if len(op.outputs) == 1 else run for op in (loop, lifted) for run in (op.forward(*map(given.get, op.inputs)),))
    assert loop.outputs.keys() == lifted.outputs.keys()
    for output, array in zip(lifted.outputs, got, strict=True):
        np.testing.assert_allclose(array, want[tuple(loop.outputs).index(output)], rtol=1e-5)


def _three_stores() -> LoopOp:
    """Three stores in one loop, the second over a value the loop does not reach, so the lift stores it from a nest of its
    own and the loop runs once for each side of it. In the third, ``r`` is read by a fold and by what reads the fold."""
    return LoopOp(
        body=parse_body(
            dedent(
                """
                for g in 0..3:
                  for i in 0..5:
                    p = load P[g, i]
                    A[g, i] = p
                  for j in 0..4:
                    for k in 0..7:
                      x = load X[j, k]
                      s <- add(s, x) over k
                    B[g, j] = s
                  for m in 0..6:
                    for a in 0..8:
                      n = load N[m]
                      r = exp(n)
                      for c in 0..8:
                        y = load Y[m, a, c]
                        z = y * r
                        t <- add(t, z) over c
                      q = load Q[g, a]
                      v = t * r
                      w = v * q
                      u <- add(u, w) over a
                    d <- add(d, u) over m
                  C[g] = d
                """
            )
        )
    )


def test_a_value_a_fold_and_its_reader_read_is_bound_ahead_of_both() -> None:
    """The lowered term binds ``r`` around the loop of the fold's reader and again in it, behind the fold. Each stays: the
    fold reads the one around it."""
    body = lift_kernel(_three_stores()).loop_body
    assert body.unbound_reads() == []
    kernel = LoopOp(body=optimize_body(body))  # each value once, in the written order: a Loop kernel binds a name once
    rng = np.random.default_rng(1)
    shapes = {"P": (3, 5), "X": (4, 7), "N": (6,), "Y": (6, 8, 8), "Q": (3, 8)}
    given = {name: rng.standard_normal(shape, np.float32) for name, shape in shapes.items()}
    got = dict(zip(kernel.outputs, kernel.forward(*(given[name] for name in kernel.inputs)), strict=True))
    want = {
        "A": given["P"],
        "B": np.broadcast_to(given["X"].sum(-1), (3, 4)),
        "C": np.einsum("m,mac,ga->g", np.exp(given["N"]) ** 2, given["Y"], given["Q"]),
    }
    assert got.keys() == want.keys()
    for output, array in got.items():
        np.testing.assert_allclose(array, want[output], rtol=1e-4, atol=1e-4, err_msg=output)


def test_the_lift_refuses_to_write_a_read_nothing_ahead_binds(monkeypatch) -> None:
    """A body that reads a name out of its scope is a fault of the compiler, and the lift says so by the kernel, the
    statement and the name."""
    late = parse_body("for m in 0..6:\n  y = exp(n)\n  n = load N[m]\n  C[m] = y")
    monkeypatch.setattr(TileOp, "stored_body", late)
    with pytest.raises(RuntimeError, match=r"stores C reads 'n' where nothing ahead binds it: `y = exp\(n\)`"):
        lift_kernel(_three_stores())


#: A count down from a named size, which nothing but the seed of the count reads.
_COUNTED_FROM_A_SIZE = """
sub f(p in 0..1) -> v:
  let i64 a = n - 1
  let i64 b = 1
  v = a + b
sub s(t in 0..2, p in 0..1) -> r seed f[]:
  q = recur(t - 1, 0)
  let i64 d = 1
  r = q - d
for a0 in 0..4:
  i64 x = load X[a0]
  y = call s[](1, 0)
  z = minimum(x, y)
  O[a0] = z
"""


def test_the_lift_reads_a_size_of_the_program_and_no_other_free_name(monkeypatch) -> None:
    """A piece of a cut may read a named size that no buffer and no loop of its own has: the last index of a range the
    rest of the kernel runs. The launch binds it, as a size of the program, so it is no fault. Any other name that
    nothing binds is one, beside a size of the program too."""
    counted = LoopOp(body=parse_body(_COUNTED_FROM_A_SIZE), outputs={"O": Tensor("O", (4,), "i64")})
    assert "n" not in counted.body.free, "the seed of the count reads it, inside a subroutine"
    with binding_extents({"n"}):
        assert "n" in {name for _, name in lift_kernel(counted).stored_body.unbound_reads()}
    late = parse_body("for m in 0..6:\n  let i64 v = n - 1\n  y = exp(other)\n  C[m] = y")
    monkeypatch.setattr(TileOp, "stored_body", late)
    with binding_extents({"n"}), pytest.raises(RuntimeError, match=r"stores C reads 'other' where nothing ahead binds it"):
        lift_kernel(_three_stores())
    with pytest.raises(RuntimeError, match=r"stores C reads 'n' where nothing ahead binds it"):
        lift_kernel(_three_stores())


def test_loops_named_apart_lift_to_one_kernel() -> None:
    shared = LoopOp(body=parse_body(dedent(_KERNELS["the-next-name-is-taken-inside-the-loop"])))
    apart = LoopOp(body=loops_apart(shared.body))
    assert _extents_by_name(shared.body) != _extents_by_name(apart.body)
    assert lift_loop_op(shared).identity_key(with_io=True) == lift_loop_op(apart).identity_key(with_io=True)


def test_the_host_runner_binds_two_sizes_under_one_name() -> None:
    first, second = parse_body(
        dedent(
            """
            for a in 0..7:
              x = load X[a]
              u = x * x
              O[a] = u
            for a in 0..5:
              y = load Y[a]
              v = y * y
              P[a] = v
            """
        )
    )
    loops = (loop.replace(axis=Axis("a", Dim(size))) for loop, size in ((first, "wide"), (second, "narrow")))
    kernel = LoopOp(body=Body(tuple(loops)))
    x, y = np.arange(7, dtype=np.float32), np.arange(5, dtype=np.float32)
    got = kernel.forward(*({"X": x, "Y": y}[name] for name in kernel.inputs))
    for output, array in zip(kernel.outputs, got, strict=True):
        np.testing.assert_array_equal(array, {"O": x * x, "P": y * y}[output])
