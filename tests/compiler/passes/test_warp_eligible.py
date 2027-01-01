"""Warp eligibility is computed from the kernel wherever a schedule row is featurized.

Whether a kernel's schedule space holds a warp plan used to be a stamp the schedule pass minted onto the rows it
offered. When the classic scheduler's materialization dropped it, one op's rows fractured into two ``S_*``
signatures (fork rows stamped, leaf rows not), the deploy's evidence index never joined the measured -O3 rows, and
greedy shipped the prior's unbenched per-cell extrapolation (the 2026-07-07 RTX 5090 gate: 1157 µs per-cell b256 vs
the 3.5 µs mma golden, ~330x). Nothing carries it now: the featurizer asks the scheduling problem
(``Featurizer.warp_eligible``), so the fork's candidates and the op a candidate materializes to read one answer.
"""

from __future__ import annotations

import math

import pytest

from emmy.compiler import dtype as _dt
from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.ir.frontend.ir import MatmulOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import Placement, TileOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, TILE_PASSES, Pipeline
from emmy.compiler.pipeline.fork import Fork, leaf_knobs
from emmy.compiler.pipeline.pipeline import Run
from emmy.compiler.pipeline.search.features import Featurizer
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.terms import contraction, projection, slab


def _matmul_graph(M: int, N: int, K: int, dtype: str) -> Graph:
    graph = Graph()
    dt = _dt.get({"fp16": "f16", "fp32": "f32"}.get(dtype, dtype))
    graph.add_node(InputOp(), [], Tensor("a", (M, K), dt), node_id="a")
    graph.add_node(InputOp(), [], Tensor("b", (K, N), dt), node_id="b")
    graph.add_node(MatmulOp(), ["a", "b"], Tensor("o", (M, N), dt), node_id="o")
    graph.inputs, graph.outputs = ["a", "b"], ["o"]
    return graph


def _resolve_option0(graph, ctx):
    """Option-0 resolution; returns the terminal graph and, per schedule fork, the offered kernel and the row taken."""
    offered = []

    def decide(fp):
        option = fp.options[0]
        while isinstance(option, Fork) and not option.is_leaf:
            option = option.expand()[0]
        if isinstance(fp.root_op, TileOp) and any(key.split("@")[0] == "WORK" for key in leaf_knobs(option)):
            offered.append((fp.root_op, leaf_knobs(option)))
        return option

    resolved, _ = Run(pipeline=Pipeline.build(TILE_PASSES), ctx=ctx).resolve(graph, decide)
    return resolved, offered


def test_a_fork_and_the_op_it_materializes_read_one_eligibility():
    """An fp16 matmul on a tensor-core-capable target is warp-eligible at its schedule fork and on the scheduled op
    the fork's pick materializes to: one kernel, one answer, and the row's features agree. No op carries a stamp.

    A split row may also mint a distinct f32 finalize reduction; that kernel is not itself warp-eligible."""
    ctx = Context.from_target((12, 0))
    featurizer = Featurizer.of(ctx)
    resolved, offered = _resolve_option0(_matmul_graph(512, 512, 512, "fp16"), ctx)
    assert offered, "no schedule fork was offered"
    scheduled = [node.op for node in resolved.nodes.values() if isinstance(node.op, TileOp) and node.op.schedule is not None]
    assert scheduled, "no tile-scheduled op in the resolved graph"
    assert any(featurizer.warp_eligible(kernel) for kernel, _row in offered)
    for kernel, row in offered:
        eligible = featurizer.warp_eligible(kernel)
        assert featurizer.features(kernel, row).get("S_warp_eligible", 0.0) == float(eligible)
        materialized = [op for op in scheduled if kernel in tuple(op.source_chain())]
        assert all(featurizer.warp_eligible(op) == eligible for op in materialized)
        assert all(featurizer.features(op, row) == featurizer.features(kernel, row) for op in materialized)
    assert not any(str(key).startswith("S_") for op in scheduled for key in op.knobs)


def test_an_fp32_matmul_is_not_warp_eligible():
    ctx = Context.from_target((12, 0))
    _resolved, offered = _resolve_option0(_matmul_graph(64, 64, 64, "fp32"), ctx)
    assert offered and not any(Featurizer.of(ctx).warp_eligible(kernel) for kernel, _row in offered)


def test_typed_literal_operands_preserve_the_tensor_core_feature():
    """The declared dtype reaches both computed operands without any input dtype fallback."""
    m, n, k = Axis("m", 32), Axis("n", 32), Axis("k", 32)

    def operand(name, *axes):
        constant = projection((), parse_body(f"let f16 {name}_scale = 2.0"), (f"{name}_scale",))
        return projection(
            (slab(name, name, *axes), constant),
            parse_body(f"{name}_scaled = multiply({name}, {name}_scale)"),
            (f"{name}_scaled",),
        )

    tile = TileOp(
        op=contraction(k, operand("a", "m", "k"), (operand("b", "k", "n"), "acc")),
        place=Placement(free=(m, n)),
        axes=(m, n, k),
        inputs={name: Tensor(name, (32, 32), "f16") for name in ("a", "b")},
        outputs={"out": Tensor("out", (32, 32), "f16")},
    )
    featurizer = Featurizer.of(Context.from_target((8, 0)))
    assert featurizer.warp_eligible(tile)
    assert featurizer.features(tile)["S_warp_eligible"] == 1.0


def test_the_register_fill_counts_every_product_of_the_kernel() -> None:
    """One tile on two kernels: the sum of one product, and the sums of two that share an operand. Both sums' fragments
    are live together, so the second fills the registers nearly twice as far; the operand they share counts once. A cell
    that sums at f16 holds its f32 sum beside the f16 one, so it fills more than the cell that sums at f32."""
    from emmy.commands.trace import graph_from_code

    matrix = "torch.randn(64, 64, dtype=torch.float16)"
    rows = [{"WORK": "w4x2", "TILE": f"mma_m8n8k4_f16_{sums}/f4x4/k8"} for sums in ("f32", "f16")]
    ctx = Context.from_target((7, 0), gpu_name="Tesla V100-SXM2-16GB")
    fills = []
    for value in ("x @ a", "(x @ a) * (x @ b)"):
        code = (
            "import torch, torch.nn as nn\nclass M(nn.Module):\n    def forward(self, x, a, b):\n"
            f"        return {value}\nM()({matrix}, {matrix}, {matrix})"
        )
        with pinned_knobs({"PLACE": "fuse"}):
            graph = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph_from_code(code)[0], ctx=ctx)
        (node,) = [node for node in graph.nodes.values() if isinstance(node.op, TileOp)]
        fills += [Featurizer.of(ctx).features(node.op.with_io(graph, node), row)["D_register_fill"] for row in rows]
    # Of 255 registers: 4 fragments of 2 for the shared operand, and for each product 4 of 2 and 16 sums, of 8 at f32 and
    # of 4 more at f16.
    assert fills == [(8 + n * (8 + 16 * held)) / 255 for n in (1, 2) for held in (8, 8 + 4)]


def test_the_block_count_of_a_row_is_the_launchs() -> None:
    """The occupancy columns count the blocks the kernel is launched with, each side rounded up: 80 rows under a tile of 48
    take two blocks, not 1.67. A count without the rounding takes a tile that overhangs the output for a fuller wave."""
    ctx = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")
    for tile, blocks in (("f3x2", 2 * 4), ("f3x4", 2 * 2), ("f1x1", 5 * 8)):
        row = {"WORK": "w1x1", "TILE": f"mma_m16n8k16_f16_f32/{tile}", "STAGE": "", "REDUCE": "", "RASTER": ""}
        with pinned_knobs({"PLACE": "fuse", **row}):
            (kernel,) = [
                n.op
                for n in Pipeline.build(CUDA_PASSES).run(_matmul_graph(80, 64, 64, "fp16"), ctx=ctx).nodes.values()
                if isinstance(n.op, CudaOp)
            ]
            tiled = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(_matmul_graph(80, 64, 64, "fp16"), ctx=ctx)
        (node,) = [node for node in tiled.nodes.values() if isinstance(node.op, TileOp)]
        columns = Featurizer.of(ctx).features(node.op.with_io(tiled, node), row)
        assert math.prod(math.prod(side) for side in kernel.grid) == blocks == round(2 ** columns["D_log2_ctas"])


@pytest.mark.parametrize(
    "value, row, launch",
    [
        (
            "(x / (x * x).sum(-1, keepdim=True)) @ a",
            {"WORK": "w2x2", "TILE": "mma_m16n8k16_f16_f32/f2x2/k4", "STAGE": "d1/smem"},
            (32, 128),
        ),
        ("x @ a", {"WORK": "", "TILE": "f2x2"}, (64, 256)),
        ("x @ a", {"WORK": "t16x8", "TILE": "f2x4", "STAGE": "d1/smem"}, (64, 128)),
        ("x.sum(0)", {"WORK": "t32", "REDUCE": "coop-t/v4"}, (2, 32)),
        ("x.sum(1)", {"WORK": "t4x32", "REDUCE": "coop/v2"}, (8, 128)),
        ("x.sum(1)", {"WORK": "", "REDUCE": "r2"}, (1, 256)),
    ],
    ids=["a tile beside two sums", "no threads named", "a scalar tile", "a transposed sum", "packed cells", "no tile"],
)
def test_the_columns_of_a_row_are_its_launchs(value: str, row: dict, launch: tuple[int, int]) -> None:
    """The blocks and the threads of a schedule row are those the kernel is launched with. The first is a normalized row
    times a matrix: two places of the same sum have no tile and run in the blocks of the tiled product. Counted once
    for each place, a sum had a block for every output cell, and the three counts were multiplied."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.autotune import kernel_set

    matrix = "torch.randn(256, 256, dtype=torch.float16)"
    code = (
        f"import torch, torch.nn as nn\nclass M(nn.Module):\n    def forward(self, x, a):\n        return {value}\nM()({matrix}, {matrix})"
    )
    ctx = Context.from_target((9, 0), gpu_name="NVIDIA H100 80GB")
    row = {"RASTER": "", **row}
    with pinned_knobs({"PLACE": "fuse", **row}):
        ((scheduled, _),) = kernel_set(graph_from_code(code)[0], ctx).kernels
        compiled = Pipeline.build(CUDA_PASSES).run(graph_from_code(code)[0], ctx=ctx)
    (kernel,) = [node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    assert tuple(math.prod(math.prod(side) for side in sides) for sides in (kernel.grid, kernel.block)) == launch
    columns = Featurizer.of(ctx).features(scheduled, row)
    assert (round(2 ** columns["D_log2_ctas"]), columns["D_threads"]) == launch


def test_each_thread_width_of_a_block_has_its_share_of_the_steps() -> None:
    """A row over its sum is stored by a loop the block runs: the grid has one cell, and the threads that share the loop
    are a choice no tile and no sum says. With none named one thread has all of it, though 256 are launched. Without a
    column for it every width had one feature row, and the first of them, the single thread, was taken."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.autotune import schedule_space

    code = (
        "import torch, torch.nn as nn\nclass M(nn.Module):\n    def forward(self, x):\n        return x / x.sum()\nM()(torch.randn(4096))"
    )
    ctx = Context.from_target((9, 0), gpu_name="NVIDIA H100 80GB")
    with pinned_knobs({"PLACE": "fuse"}):
        kernel, rows = schedule_space(graph_from_code(code)[0], ctx)
    columns = {row["WORK"]: Featurizer.of(ctx).features(kernel, row) for row in rows if not any(row[key] for key in row if key != "WORK")}
    assert {width: row["D_threads"] for width, row in columns.items()} == {"": 1, **{f"t{2**n}": 2**n for n in range(2, 10)}}
    alone = columns[""]["D_thread_work"]
    assert all(row["D_thread_work"] == pytest.approx(alone - math.log2(row["D_threads"]), abs=0.05) for row in columns.values())
