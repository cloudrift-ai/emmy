"""CPU backend: cut the fused graph into kernels, compile each to native code through LLVM, run them on the Rust runtime.

``compile`` runs the Loop passes and the tile cut under the host CPU's context with every cuttable seam pinned to
``cut``, then the schedule pass, which gives each piece its CPU schedule. Every piece is translated from its
``TileOp.loop_body`` and that schedule by :func:`~emmy.compiler.backend.cpu.codegen.generate`, and the program is
built for the Rust runtime (:mod:`~emmy.compiler.backend.cpu.runtime`). A piece the generator cannot express fails the
compile.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from emmy.compiler.backend import Backend, RunResult
from emmy.compiler.backend.base import resolve_tune_db
from emmy.compiler.backend.cpu.codegen import PAIR_TABLE, Unsupported, generate
from emmy.compiler.backend.cpu.runtime import CpuKernel, NativeProgram, default_threads
from emmy.compiler.context import Context
from emmy.compiler.ir.base import ConstantOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.tile.ir import TileOp
from emmy.compiler.loader.binder import is_f4_pair_table
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph

CUT_PASSES = [*LOOP_PASSES, "tile/lift", "tile/cut"]


@dataclass
class CpuProgram:
    graph: Graph
    kernels: dict[str, CpuKernel]
    native: NativeProgram
    # Each kernel's scheduled tile by node id: the kernel a measurement of it is filed under.
    tiles: dict[str, TileOp]
    ctx: Context


class CpuBackend(Backend):
    name = "cpu"

    def __init__(self, threads: int | None = None, *, tune_db: Path | str | None = None) -> None:
        self.threads = threads or default_threads()
        # The measured rows the schedule picks from, as ``CudaBackend`` resolves them (``resolve_tune_db``); the CPU's
        # are filed under its own context, so they never meet a card's.
        self.tune_db = resolve_tune_db(tune_db)

    def compile(self, graph: Graph) -> CpuProgram:
        from emmy.compiler.pipeline.search.db import SearchDB  # noqa: PLC0415

        ctx = Context.for_cpu(self.threads)
        db = SearchDB.for_compile(self.tune_db) if self.tune_db is not None else None
        cut = Pipeline.build(["tile/schedule"]).run(_cut_everywhere(graph, ctx), ctx=ctx, db=db)
        kernels, unsupported, tiles = {}, {}, {}
        for nid, node in cut.nodes.items():
            schedule = None
            if isinstance(node.op, TileOp):
                if node.op.loop_body is None:
                    raise ValueError(f"{nid}: TileOp without a loop body")
                schedule = node.op.schedule.kernel if node.op.schedule is not None else None
                tiles[nid] = node.op
                node.op = LoopOp(body=node.op.loop_body)
            if not isinstance(node.op, LoopOp):
                continue
            # The generator translates every operation: it reads the kernel written out.
            node.op = node.op.written_out()
            try:
                kernels[nid] = _build(cut, node, schedule)
            except Unsupported as exc:
                unsupported[nid] = str(exc)
        if unsupported:
            raise Unsupported("; ".join(f"{nid}: {reason}" for nid, reason in unsupported.items()))
        return CpuProgram(cut, kernels, NativeProgram(cut, kernels, self.threads), tiles, ctx)

    def run(
        self,
        compiled: CpuProgram,
        *,
        input_data: dict[str, np.ndarray] | None = None,
        pre_run: Callable[[], Any] | None = None,
    ) -> tuple[RunResult, Any]:
        pre_result = pre_run() if pre_run is not None else None
        t0 = time.perf_counter()
        compiled.native.bind(input_data or {})
        compiled.native.run_once()
        outputs = compiled.native.outputs()
        return RunResult(outputs=outputs, time_ms=(time.perf_counter() - t0) * 1000), pre_result


def _placed(fork):
    """The CPU's pick at a fork of the cut pipeline: at a placement fork the arm of the kernel's decision
    (:func:`placement`), and the first arm at any other. Every piece a cut leaves is a kernel of its own and is decided
    the same way at its own fork, so every seam of the program is placed in one pass."""
    from emmy.compiler.pipeline.passes.tile._subroutine import arm  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import _structural_domain  # noqa: PLC0415

    if _structural_domain(fork.options) != ("PLACE",):
        return next(fork.leaves())
    return arm(fork.match.root, placement(fork.match.graph, fork.match.root.op))


def placement(graph: Graph, tile: TileOp) -> dict[str, str]:
    """The CPU's decision on ``tile``, a kernel of ``graph``, at its seams (:func:`kernel_seams`). Every seam a cut
    takes is cut, none joined, but a subroutine that reads constants alone, a weight's decode, which stays inside its
    consumer, so the weight streams once at its stored width. A value the kernel could keep stays computed where it
    is read. A kernel that runs no state of its own and stores several output regions is cut at them alone, each
    piece deciding its own subroutines at its own fork: a cut holds the subroutines of one content in one piece, so
    cut beside the regions that store them they would leave the kernel as it was, to be cut again. A kernel that
    runs states is cut at every seam, since a cut at its regions alone leaves a piece the state's port under the
    parent's name, which the CPU does not build."""
    from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams  # noqa: PLC0415

    constants = {nid for nid, node in graph.nodes.items() if isinstance(node.op, ConstantOp)}
    cut = [seam for seam in kernel_seams(tile) if "cut" in seam.values and not (seam.target is not None and seam.outputs)]
    regions = [seam for seam in cut if seam.target is None] if not tile.own_buffers else []
    return {seam.spelling: "cut" for seam in (regions or cut) if seam.target is None or not set(seam.target.buffers) <= constants}


def _cut_everywhere(graph: Graph, ctx: Context) -> Graph:
    """``graph`` through the cut pipeline, every seam placed (:func:`_placed`) and the other kernel-set forks decided
    the plain way, since no CPU evidence ranks them: every reduction whole (a cross-CTA split leaves one kernel adding
    atomically into a single cell, which the CPU runs on one thread) and every constant in its source layout — a
    checkpoint's [out, in] weight, its reduce axis contiguous, as a tiled projection streams it and a serving path
    lends it."""
    from emmy.compiler.pipeline.pipeline import Run  # noqa: PLC0415

    with pinned_knobs({"REDUCE": "", "LAYOUT": "source"}):
        cut, _ = Run(pipeline=Pipeline.build(CUT_PASSES), ctx=ctx).resolve(graph.copy(), _placed)
    return cut


def _static_or_name(dim) -> int | str:  # noqa: ANN001
    try:
        return dim.value
    except (TypeError, ValueError) as exc:
        raise Unsupported(f"composite dim {dim.expression}") from exc


def _build(graph: Graph, node, schedule) -> CpuKernel:  # noqa: ANN001
    op: LoopOp = node.op
    buffers = (*op.inputs, *op.outputs)
    if set(op.outputs) != set(node.buffer_names()):
        raise Unsupported(f"outputs {list(op.outputs)} are not the node's buffers {list(node.buffer_names())}")
    tensors = {b: graph.buffer(b) for b in buffers}
    if any(t is None for t in tensors.values()):
        raise Unsupported("a buffer missing from the graph")
    shapes = {b: tuple(_static_or_name(d) for d in t.shape) for b, t in tensors.items()}
    dtypes = {b: PAIR_TABLE if is_f4_pair_table(graph.nodes.get(b)) else str(t.dtype) for b, t in tensors.items()}
    try:
        ir_text, plan = generate(op, shapes, dtypes, schedule)
    except (TypeError, ValueError, KeyError) as exc:
        raise Unsupported(f"{type(exc).__name__}: {exc}") from exc
    return CpuKernel(ir_text, plan, buffers)
