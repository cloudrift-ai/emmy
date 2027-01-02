"""Kernel-placement forks over the subroutines of a fused kernel."""

from __future__ import annotations

import math
from dataclasses import replace
from importlib import import_module
from itertools import permutations

import numpy as np
import pytest

from emmy.compiler.backend.cuda.backend import CudaBackend
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.context import Context
from emmy.compiler.dtype import F16
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.axis import Window
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.ir.expression import Literal
from emmy.compiler.ir.frontend.ir import SdpaOp, SoftmaxOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import clamped, cut_subroutines, definitions
from emmy.compiler.ir.stmt import Body, Call, Load, Loop, expand_calls, parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, TILE_PASSES, Match, Pipeline, Rule
from emmy.compiler.pipeline.fork import Fork
from emmy.compiler.pipeline.passes.tile._subroutine import (
    Seam,
    cuttable_seams,
    join_pairs,
    joined_spelling,
    realize,
    reduction,
    region_seams,
    stored_as,
)
from emmy.compiler.pipeline.pipeline import Run, _is_structural_option
from emmy.compiler.pipeline.search.db import RoutingRow, SearchDB
from emmy.compiler.pipeline.search.golden import Measurements, Row, evidence_scope, import_rows, mint, restamp
from emmy.compiler.pipeline.search.pins import pinned_knobs
from emmy.compiler.wire import kernel_tile
from tests.compiler.helpers import case_target_tile, direct_classic_leaf, inventory_document, requires_cuda
from tests.compiler.passes.test_kept_value import _KEPT, _TWO_KEPT, _keeps, _mixed, _walk

_CTX = Context.from_target((12, 0))
_CUT = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut")


def _input(graph: Graph, name: str, shape, dtype="f16") -> None:
    graph.add_node(InputOp(), [], Tensor(name, shape, dtype), node_id=name)


def _traced(code: str) -> Graph:
    """The graph of the torch expression ``code``."""
    from emmy.commands.trace import graph_from_code

    return graph_from_code(code)[0]


def _lifted(graph: Graph) -> tuple[Graph, Node]:
    """``graph`` lowered to its one fused kernel as the cut pass first sees it: the lifted graph and the kernel's node."""
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph.copy(), ctx=_CTX, db=None)
    (node,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    node.op = node.op.with_io(lifted, node)
    return lifted, node


def _match(graph: Graph, node: Node) -> Match:
    """The one-node match the cut pass rewrites ``node`` under."""
    return Match(graph=graph, root_node_id=node.id, rule=Rule(name="test", pattern=[]))


def _reduces(seam: Seam) -> bool:
    """Whether ``seam`` is a subroutine whose value is a reduction, as it is folded or as its reader rounds it."""
    return seam.target is not None and reduction(seam.target) is not None


def _products(tile: TileOp) -> list[Seam]:
    """The seams of ``tile`` that reduce what they load and call no subroutine that reduces: its matrix products."""

    def calls_a_reduction(body: Body) -> bool:
        called = [call.target for call in body.iter_of_type(Call)]
        return any(reduction(target) is not None or calls_a_reduction(target.body) for target in called)

    return [seam for seam in cuttable_seams(tile) if _reduces(seam) and not calls_a_reduction(seam.target.body)]


def _extents(seam: Seam) -> tuple[int, ...]:
    """The extents of the parameters ``seam``'s subroutine is stored over, the least first: which parameter comes
    first is the subroutine's content, and no test of a seam's cells guards it."""
    return tuple(sorted(axis.extent.as_static() for axis in seam.target.axes))


def _seam(tile: TileOp, *, reads: set[str], reduces: bool, extents: tuple[int, ...] | None = None) -> Seam:
    """The one subroutine seam of ``tile`` that reads the buffers ``reads`` and is a reduction, or is none; over
    parameters of ``extents`` when given."""
    found = [
        seam
        for seam in cuttable_seams(tile)
        if seam.target is not None
        and set(seam.target.buffers) == reads
        and _reduces(seam) == reduces
        and (extents is None or tuple(sorted(extents)) == _extents(seam))
    ]
    assert len(found) == 1, [seam.spelling for seam in found]
    return found[0]


def _shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(dim.as_static() for dim in tensor.shape)


def _pieces(fragment: Graph) -> list[Node]:
    return [node for node in fragment.nodes.values() if isinstance(node.op, TileOp)]


def _producers(fragment: Graph) -> list[Node]:
    """The pieces of a cut that write a workspace."""
    return [node for node in _pieces(fragment) if "__place_" in node.id]


def _host_outputs(program: Graph, inputs: dict) -> list[np.ndarray]:
    """What ``program`` computes on the host from ``inputs``, every kernel run as its Loop body, in output order."""
    program = program.copy()
    for node in program.nodes.values():
        if isinstance(node.op, TileOp):
            node.op = LoopOp(body=node.op.loop_body)
            # A piece lists inputs it no longer reads; the graph's user index follows the edges it keeps.
            for name in set(node.inputs) - set(node.op.inputs):
                program._users[name].discard(node.id)
            node.inputs = [name for name in node.inputs if name in node.op.inputs]
    backend = NumpyBackend()
    return list(backend.run(backend.compile(program), input_data=inputs)[0].outputs.values())


def _assert_cut_computes_the_kernel(lifted: Graph, fragment: Graph, *, seed: int, rtol: float = 1e-5, atol: float = 1e-5) -> None:
    """The pieces of ``fragment`` compute what the kernel of ``lifted`` they were cut from does, on random inputs."""
    # The fragment takes the parent's constants (a norm's count and epsilon) as inputs.
    constants = {node.id: node.op.value for node in lifted.nodes.values() if isinstance(node.op, ConstantOp)}
    fragment.inputs = [*lifted.inputs, *constants]
    rng = np.random.default_rng(seed)
    shapes = {name: tuple(d.as_static() for d in lifted.buffer(name).shape) for name in fragment.inputs}
    inputs = {name: rng.standard_normal(shapes[name]).astype(np.float32) for name in lifted.inputs}
    inputs.update({name: np.full(shapes[name], value, dtype=np.float32) for name, value in constants.items()})
    for got, want in zip(_host_outputs(fragment, inputs), _host_outputs(lifted, inputs), strict=True):
        np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


def test_cut_and_schedule_passes_share_the_generic_schedule_driver() -> None:
    from emmy.compiler.ir.schedule import schedule

    assert _CUT.schedule is schedule
    assert import_module("emmy.compiler.pipeline.fork").schedule is schedule


def _computed_operand_graph(side: str) -> Graph:
    """A matrix product one of whose operands is computed: the square of ``computed``, on side ``side``."""
    half = "dtype=torch.float16"
    product = "torch.matmul(c * c, d)" if side == "a" else "torch.matmul(d, (c * c).t())"
    direct = "16, 8" if side == "a" else "8, 16"
    return _traced(f"(lambda c, d: {product})(torch.randn(8, 16, {half}), torch.randn({direct}, {half}))")


def _computed_operand(tile: TileOp) -> Seam:
    """The seam of a computed-operand kernel that is the operand: the one value that is no reduction."""
    (seam,) = [seam for seam in cuttable_seams(tile) if seam.target is not None and not _reduces(seam)]
    return seam


def _twin_norm_graph() -> Graph:
    """``k = x @ wk`` and ``v = x @ wv`` over one input, with ``k`` normed: the k/v projection pair of a fused
    pre-attention half. The norm's statistic reads ``k`` under its reduce, the output reads it again."""
    return _traced(
        "(lambda x, wk, wv: (lambda k, v: k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) + v)"
        "(torch.matmul(x, wk), torch.matmul(x, wv)))"
        "(torch.randn(16, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16))"
    )


@pytest.mark.parametrize("sizes", [(4096, 131072), (131072, 4096)])
def test_a_piece_keeps_the_size_its_kernel_is_compiled_for(sizes: tuple[int, int]) -> None:
    """Two sizes of one symbolic kernel are equal graphs, and one process cuts both: each piece is its own kernel's at
    that size, whichever came first. Its features follow, and the row it finds in the DB is the one of its size."""
    import torch

    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    from emmy.compiler.pipeline.search.dataset.kernel import KernelKey
    from emmy.compiler.pipeline.search.features import stamps
    from emmy.compiler.pipeline.search.policy.greedy import _kernel_rows
    from emmy.compiler.specialize import rehint_program
    from emmy.compiler.wire import kernel_bindings

    code = "(lambda x, w: (lambda k: k * torch.rsqrt(k.pow(2).mean(0, keepdim=True) + 1e-6))(torch.matmul(x, w)))"
    code += "(torch.randn(16, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16))"
    program = graph_from_code(code, dynamic_shapes={"x0": {0: torch.export.Dim("seq_len", min=2, max=1 << 20)}, "x1": {}})[0]
    db = SearchDB()
    for size in sizes:
        lifted, root = _lifted(rehint_program(program, {"seq_len": size}))
        pieces = [
            piece.op.with_io(fragment, piece)
            for arm in _CUT.rewrite(_match(lifted, root), root)
            if arm.structural
            for fragment in [arm.expand()[0]]
            for piece in _pieces(fragment)
        ]
        sized = [piece for piece in pieces if kernel_bindings(piece)]
        assert sized and all(kernel_bindings(piece) == {"seq_len": size} for piece in sized)
        extents = {loop.axis.hint_extent for piece in sized for loop in piece.loop_body.loops if not loop.axis.extent.is_static}
        assert extents == {size}
        assert all(size in (stamps(piece)["S_ext_free_max"], stamps(piece)["S_ext_reduce_max"]) for piece in sized)
        for piece in sized:
            # A piece stored outside its program: its wire does not read back, so the row takes the live kernel's key.
            db.record_kernel(kernel_row(piece).keyed(piece.identity_key(with_io=True), KernelKey.of(piece)))
            for rows in sizes:
                db.record_perf(_CTX, piece.identity_key(with_io=True), bindings={"seq_len": rows}, knobs={}, status="ok", us=float(rows))
            assert _kernel_rows(db, _CTX, piece) == [({}, float(size))]


@pytest.mark.parametrize("sizes", [(4096, 131072), (131072, 4096)])
def test_a_loop_nest_is_lifted_at_its_own_size(sizes: tuple[int, int]) -> None:
    """A cut and a split lift each nest once a process, and two nests that differ in the expected size alone are equal."""
    from emmy.compiler.dim import Dim
    from emmy.compiler.ir.axis import Axis
    from emmy.compiler.pipeline.passes.tile._row import lift_nest

    written = parse_body("for s in 0..seq_len:\n  for k in 0..64:\n    x = load a[s, k]\n    acc <- add(acc, x)\n  o[s] = acc")

    def lifted_at(rows: Dim) -> TileOp:
        at = [
            stmt.rewrite(lambda name: name, axis_fn=lambda axis: axis if axis.extent.is_static else Axis(axis.name, rows))
            for stmt in written
        ]
        return lift_nest(Body(at), {"a": (rows, Dim(64)), "o": (rows,)})

    for size in sizes:
        kernel = lifted_at(Dim("seq_len", hint=size))
        assert [loop.axis.hint_extent for loop in kernel.loop_body.loops] == [size, 64]


@pytest.mark.parametrize("siblings", [False, True])
def test_placement_cut_preserves_a_cross_cta_split_receipt(siblings: bool) -> None:
    """A split piece can re-enter placement; cutting it must not make REDUCE pending again. With ``siblings`` the cut
    takes two products over one input, whose producers are one kernel writing both workspaces."""
    from emmy.compiler.pipeline.passes.tile._split import split_pending

    _, root = _lifted(_twin_norm_graph() if siblings else _computed_operand_graph("a"))
    tile = root.op
    # The partition receipt is the reduce axis's window in the kernel's axis table; the term names it only.
    root.op = replace(tile, axes=tuple(replace(axis, window=Window(parent=axis, partition=True)) for axis in tile.axes))
    assert root.op.split_taken

    fragment = realize(root, tuple(_products(root.op)) if siblings else (_computed_operand(root.op),))

    pieces = [node.op for node in _pieces(fragment)]
    if siblings:
        assert any(len(piece.output_specs) > 1 for piece in pieces)
    assert pieces and all(piece.split_consumed for piece in pieces)
    assert not any(split_pending(piece) for piece in pieces)


def test_a_typed_literal_operand_keeps_its_cut_arm_and_workspace_dtype() -> None:
    """An operand scaled by a typed literal, in place of a scalar it loads, is the same seam: its cut is offered, and
    its workspace holds the dtype the literal and the load it scales share."""
    graph = Graph()
    _input(graph, "computed", (8, 16))
    _input(graph, "direct", (16, 8))
    body = parse_body(
        """
        for m in 0..8:
            for n in 0..8:
                for k in 0..16:
                    raw = load computed[m, k]
                    let f16 scale = 2.0
                    scaled = multiply(raw, scale)
                    weight = load direct[k, n]
                    product = multiply(scaled, weight)
                    acc <- add(acc, product) over k
                out[m, n] = acc
        """
    )
    graph.add_node(LoopOp(body=body), ["computed", "direct"], Tensor("out", (8, 8), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["computed", "direct"], ["out"]
    lifted, root = _lifted(graph)
    seam = _computed_operand(root.op)
    assert seam.target.buffers == ("computed",)
    assert stored_as(root.op, (seam,))[seam][0] == "f16"

    arm = next(arm for arm in _CUT.rewrite(_match(lifted, root), root) if dict(arm.knobs) == {seam.spelling: "cut"})
    pieces = _pieces(arm.materialize())
    assert len(pieces) == 2
    assert all(tensor.dtype == F16 for node in pieces for tensor in node.outputs)


@pytest.mark.parametrize(("second", "stored"), [("bf16", "bf16"), ("f32", "f32")], ids=["one-type", "two-types"])
def test_a_choice_is_stored_at_the_type_of_its_branches(second: str, stored: str) -> None:
    """A choice returns one of its branches as it is, so where all have one type a cut stores it at that type, and the
    product that reads it reads 16-bit cells. A choice of two types is stored at the wider one, as a sum of them."""
    graph = Graph()
    _input(graph, "head", (8, 16), "bf16")
    _input(graph, "tail", (8, 16), second)
    _input(graph, "weight", (16, 8), "bf16")
    body = parse_body(
        f"""
        for m in 0..8:
            for n in 0..8:
                for k in 0..16:
                    a = load head[m, k]
                    b = load tail[m, k]
                    aa = multiply(a, a)
                    bf16 x = copy(aa)
                    bb = multiply(b, b)
                    {second} y = copy(bb)
                    v = select:
                        x when k < 7
                        y when true
                    w = load weight[k, n]
                    product = multiply(v, w)
                    acc <- add(acc, product) over k
                out[m, n] = acc
        """
    )
    graph.add_node(LoopOp(body=body), ["head", "tail", "weight"], Tensor("out", (8, 8), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["head", "tail", "weight"], ["out"]
    lifted, root = _lifted(graph)
    (seam,) = [seam for seam in cuttable_seams(root.op) if seam.target is not None and set(seam.target.buffers) == {"head", "tail"}]
    assert stored_as(root.op, (seam,))[seam][0] == stored

    fragment = realize(root, (seam,))
    [producer] = _producers(fragment)
    assert [tensor.dtype.name for tensor in producer.outputs] == [stored]
    # The host runs a kernel in f32 and rounds what it stores, so squares that bf16 holds compare exactly.
    fragment.inputs = list(lifted.inputs)
    rng = np.random.default_rng(0)
    inputs = {name: rng.integers(-11, 12, _shape(lifted.buffer(name))).astype(np.float32) for name in lifted.inputs}
    np.testing.assert_array_equal(_host_outputs(fragment, inputs)[0], _host_outputs(lifted, inputs)[0])


def _sdpa_graph() -> Graph:
    graph = Graph()
    for name in ("q", "k", "v"):
        _input(graph, name, (1, 2, 8, 16))
    graph.add_node(SdpaOp(), ["q", "k", "v"], Tensor("out", (1, 2, 8, 16), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["q", "k", "v"], ["out"]
    return graph


def _softmax_graph() -> Graph:
    graph = Graph()
    _input(graph, "x", (4, 32))
    graph.add_node(SoftmaxOp(axis=-1), ["x"], Tensor("out", (4, 32), "f16"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    return graph


@pytest.mark.parametrize(
    ("product", "shape"),
    [("torch.matmul(act, w.t())", (8, 32)), ("torch.matmul(w, act.t())", (32, 8))],
    ids=["tokens-outer", "features-outer"],
)
def test_a_product_workspace_is_laid_out_in_its_readers_nest_order(product: str, shape: tuple) -> None:
    """The workspace a cut product writes takes the nest order of the loops that read it, the coordinate the reader
    varies fastest last: a square sweeping features inside tokens stores the projection tokens-first, and one
    sweeping tokens inside features stores it features-first. Laid out in one order under both nests, an FP8
    attention input's q and k projections were stored features-first, their norms reading the rows strided: three
    pieces 2.8x to 8.5x slower on an RTX 5090."""
    half = "dtype=torch.float16"
    lifted, root = _lifted(_traced(f"(lambda act, w: {product}.pow(2))(torch.randn(8, 16, {half}), torch.randn(32, 16, {half}))"))
    (seam,) = _products(root.op)
    arm = next(arm for arm in _CUT.rewrite(_match(lifted, root), root) if dict(arm.knobs) == {seam.spelling: "cut"})
    (producer,) = _producers(arm.materialize())
    assert _shape(producer.output) == shape, producer.output


def _offered(graph: Graph) -> list[dict]:
    """The arms of every placement fork ``graph``'s kernels take, each fork resolved to fuse."""
    offered: list[dict] = []

    def decide(fork):
        place = [option for option in fork.options if any(str(key).startswith("PLACE") for key in option.knobs)]
        if place:
            offered.extend(dict(option.knobs) for option in place)
            return next(option for option in place if not _is_structural_option(option))
        option = fork.options[0]
        while isinstance(option, Fork) and not option.is_leaf:
            option = option.expand()[0]
        return option

    Run(Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]), _CTX).resolve(graph, decide)
    return offered


def _lower(graph: Graph, placement: dict[str, str], ctx: Context = _CTX) -> Graph:
    """``graph`` lowered under ``placement`` for ``ctx``'s card: a test that runs the kernels names the card it runs
    on."""
    with pinned_knobs(placement):
        lowered, _ = Run(Pipeline.build(CUDA_PASSES), ctx).resolve(graph, direct_classic_leaf)
    lowered.validate()
    return lowered


def _lower_cut(graph: Graph, spelling: str, ctx: Context = _CTX) -> Graph:
    return _lower(graph, {spelling: "cut"}, ctx)


def _kernels(lowered: Graph) -> list[Node]:
    return [node for node in lowered.nodes.values() if isinstance(node.op, CudaOp)]


def _case_match(case: str) -> tuple[Match, Graph]:
    """A one-node match on a corpus case's lifted target — the fork point the cut pass rewrites."""
    tile = case_target_tile(case)
    graph = Graph()
    for name, tensor in tile.inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    primary = next(iter(tile.outputs))  # addressed by its primary output, as a graph node is
    graph.add_node(tile, list(tile.inputs), tile.outputs[primary], node_id=primary)
    return Match(graph=graph, root_node_id=primary, rule=Rule(name="test", pattern=[])), graph


def test_a_pipeline_that_stops_at_the_cut_pass_decides_the_kernel_set_and_schedules_nothing(monkeypatch) -> None:
    """``compile --passes dolfstp``: a kernel-set fork is decided from what its arms are, never by scheduling
    them, so a greedy compile that never reaches ``tile/schedule`` decides the offered cuts the way a full compile
    does — and scores no schedule row and leaves every kernel unscheduled."""
    from emmy.compiler.pipeline.search.policy import greedy as policy

    class NoSchedule:
        def mean_scores_features(self, rows):
            raise AssertionError("a kernel-set fork must not score a schedule row")

    monkeypatch.setattr(policy, "_load_prior_safe", NoSchedule)
    assert any(value == "cut" for offer in _offered(_softmax_graph()) for value in offer.values())
    result = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(_softmax_graph(), ctx=_CTX, db=SearchDB())
    kernels = [node.op for node in result.nodes.values() if isinstance(node.op, TileOp)]
    assert kernels and all(kernel.schedule is None for kernel in kernels)


@pytest.mark.parametrize("second_divisor", [8, 2, 1])
def test_a_cut_of_an_operand_read_at_a_divided_row_computes_the_kernel(second_divisor):
    """An operand that reads its row only as ``m / 4`` and ``m / second_divisor``, the last group partial, is a seam. It
    may be stored over the rows or over what it reads of them, never over more cells than the rows have, and the piece
    loads inside its buffers there. The pieces compute the fused kernel's outputs."""
    y = f"y.repeat_interleave({second_divisor}, 0)[:10]" if second_divisor > 1 else "y"
    lifted, root = _lifted(
        _traced(
            f"(lambda x, y, w: torch.matmul(x.repeat_interleave(4, 0)[:10] * {y}, w))"
            f"(torch.randn(3, 7), torch.randn({-(-10 // second_divisor)}, 7), torch.randn(7, 3))"
        )
    )
    fragment = realize(root, (_computed_operand(root.op),))
    _assert_cut_computes_the_kernel(lifted, fragment, seed=1, rtol=1e-6, atol=1e-6)
    (producer,) = _producers(fragment)
    *rows, columns = _shape(producer.output)
    assert columns == 7 and len({row // 4 * 10 + row // second_divisor for row in range(10)}) <= math.prod(rows) <= 10
    for name in root.op.inputs:
        rows = _shape(lifted.buffer(name))[0]
        assert _rows_loaded(producer.op.loop_body, name) == (set(range(rows)) if name in producer.op.inputs else set()), name


#: A block's first two rows and its last, no three rows in turn inside a block: the forms case
#: ``box_of_three_rows_across_blocks``, one value over the rows as they are.
_THREE_ROWS = """\
for b in 0..8:
  for k in 0..8:
    x = load A[64 * b, k]
    a <- add(a, x) over k
    y = load A[64 * b + 1, k]
    c <- add(c, y) over k
    z = load A[64 * b + 63, k]
    d <- add(d, z) over k
  p = a * c
  q = p * d
  out[b] = q
"""


def _program(*kernels: tuple[Body, dict[str, tuple[int, ...]]], inputs: dict[str, tuple[int, ...]]) -> Graph:
    """The program of ``kernels`` in order, each a Loop body and the buffers it stores, over buffers ``inputs``: the
    last kernel's buffers are its outputs."""
    graph = Graph()
    for name, held in inputs.items():
        graph.add_node(InputOp(), [], Tensor(name, held), node_id=name)
    for body, stored in kernels:
        op = LoopOp(body=body)
        graph.add_node(op, list(op.inputs), outputs=[Tensor(name, held) for name, held in stored.items()], node_id=next(iter(stored)))
    graph.inputs, graph.outputs = list(inputs), list(kernels[-1][1])
    return graph


def _hand_written(body: str, inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]]) -> Graph:
    """The graph of the one kernel ``body`` spells in Loop IR, which stores ``outputs``."""
    return _program((parse_body(body), outputs), inputs=inputs)


def _each_statement(body: Body):
    """Every statement of ``body`` that is no loop, with the coordinates of the loops around it, at every round."""

    def walk(stmts, at: dict[str, int]):
        for stmt in stmts:
            if isinstance(stmt, Loop):
                for value in range(stmt.axis.extent.as_static()):
                    yield from walk(stmt.body, {**at, stmt.axis.name: value})
            else:
                yield stmt, at

    return walk(body, {})


def _rows_loaded(body: Body, buffer: str) -> set[int]:
    """Every row of ``buffer`` the loads of ``body`` read, over the loops around them."""
    return {
        int(stmt.index[0].eval(at)) for stmt, at in _each_statement(expand_calls(body)) if isinstance(stmt, Load) and stmt.input == buffer
    }


def test_a_piece_loads_inside_its_buffer_at_the_cells_no_call_reads() -> None:
    """The value is stored over the 512 rows of the buffer, and the kernel's calls read three of every 64. At the
    cells no call reads the piece loads a row of the buffer too, it loads every row the kernel's calls do, and the
    pieces compute the kernel."""
    graph = _hand_written(_THREE_ROWS, {"A": (512, 8)}, {"out": (8,)})
    lifted, root = _lifted(graph)
    (seam,) = (seam for seam in cuttable_seams(root.op) if seam.target is not None)
    assert sorted(axis.extent.as_static() for axis in seam.target.axes) == [512]
    fragment = realize(root, (seam,))
    (producer,) = _producers(fragment)
    read = {64 * block + row for block in range(8) for row in (0, 1, 63)}
    assert read <= _rows_loaded(producer.op.loop_body, "A") <= set(range(512))
    _assert_cut_computes_the_kernel(lifted, fragment, seed=0)
    assert len(_kernels(_lower_cut(graph, seam.spelling))) == 2, "the piece and its reader lower to kernels"


#: The forms case ``flat_index_of_no_whole_rows``: one value over a flat index of 31 cells, read at its rows and
#: columns too.
_FLAT = """\
for i in 0..3:
  for j in 0..8:
    for k in 0..8:
      a = load A[8 * i + j, k]
      b = load B[i, k]
      p = a * b
      s <- add(s, p) over k
    out[i, j] = s
for n in 0..3:
  for m in 0..31:
    for k in 0..8:
      c = load A[m, k]
      d = load B[m / 8, k]
      q = c * d
      t <- add(t, q) over k
    e = load C[n, m]
    f = t * e
    r <- add(r, f) over m
  out2[n] = r
"""


def _loaded(target) -> set[str]:
    """The buffers the body of the subroutine ``target`` loads itself."""
    return {stmt.input for stmt in target.body.iter() if isinstance(stmt, Load)}


#: A projection of 32 rows whose weight has a scale for every four rows, stored whole, beside eight rows of it from row
#: ``{first}`` on, in two heads of four columns, with the scale of their block in ``{scale}``.
_BLOCK_SCALED = """\
for p in 0..32:
  for k in 0..8:
    a = load X[k]
    b = load W[p, k]
    c = load S[p / 4, k / 2]
    d = b * c
    e = a * d
    s <- add(s, e) over k
  out[p] = s
for h in 0..2:
  for q in 0..4:
    for j in 0..8:
      a1 = load X[j]
      b1 = load W[4 * h + q + {first}, j]
      c1 = load S[{scale}, j / 2]
      d1 = b1 * c1
      e1 = a1 * d1
      t <- add(t, e1) over j
    u = t * t
    out2[h, q] = u
"""


def _block_scaled(first: int, scale: str) -> tuple[Graph, Node, Seam, Seam]:
    """The kernel :data:`_BLOCK_SCALED`, with the seam of the whole projection and the one of its eight rows."""
    inputs = {"X": (8,), "W": (32, 8), "S": (8, 4)}
    lifted, root = _lifted(_hand_written(_BLOCK_SCALED.format(first=first, scale=scale), inputs, {"out": (32,), "out2": (2, 4)}))
    sums = [seam for seam in cuttable_seams(root.op) if seam.target is not None and "W" in _loaded(seam.target)]
    whole, part = sorted(sums, key=lambda seam: len(seam.target.axes))
    return lifted, root, whole, part


@pytest.mark.parametrize("both", [False, True], ids=["the-whole-alone", "the-whole-and-the-part"])
def test_a_part_of_a_block_scaled_projection_is_read_from_the_stored_whole(both: bool) -> None:
    """Rows 16 to 23 of a projection whose weight has a scale for each block of rows are a cut of their own, and a cut that
    stores the whole projection reads them from it: one kernel reads the weight, whether the decision names the part too
    or not."""
    lifted, root, whole, part = _block_scaled(16, "h + 4")
    fragment = realize(root, (whole, part) if both else (whole,))
    assert [_shape(node.output) for node in _producers(fragment)] == [(32,)]
    assert sum("W" in node.inputs for node in fragment.nodes.values()) == 1
    _assert_cut_computes_the_kernel(lifted, fragment, seed=0)
    # The part alone is a cut too: its rows are all it computes.
    alone = realize(root, (part,))
    assert [_shape(node.output) for node in _producers(alone)] == [(2, 4)]
    _assert_cut_computes_the_kernel(lifted, alone, seed=0)


@pytest.mark.parametrize("first, scale", [(18, "h + 4"), (16, "h + 3")], ids=["rows-across-two-blocks", "the-scale-of-another-block"])
def test_rows_with_the_scale_of_another_block_are_computed_by_themselves(first: int, scale: str) -> None:
    lifted, root, whole, part = _block_scaled(first, scale)
    fragment = realize(root, (whole, part))
    assert sorted(_shape(port) for node in _producers(fragment) for port in node.outputs) == [(2, 4), (32,)]
    _assert_cut_computes_the_kernel(lifted, fragment, seed=0)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "known gap (#1710, value-twice): a value the kernel reads at some of the cells of another one is a cut of its "
        "own, where main offered one for both. It waits for the owner: one cut "
        "for both takes away the choice to cut the narrow one alone"
    ),
)
def test_a_piece_of_a_flat_index_loads_the_rows_the_calls_read() -> None:
    """Whether the value is over the 31 cells or over four rows of eight, called at the quotient and the remainder of
    the flat index, the piece loads the 31 rows of the buffer the kernel's calls read, and the pieces compute the
    kernel. Over four rows of eight, the last cell of the last row is past the buffer, no call is at it, and its load
    is clamped to the last row."""
    graph = _hand_written(_FLAT, {"A": (31, 8), "B": (4, 8), "C": (3, 31)}, {"out": (3, 8), "out2": (3,)})
    lifted, root = _lifted(graph)
    (seam,) = (seam for seam in cuttable_seams(root.op) if seam.target is not None and "A" in _loaded(seam.target))
    fragment = realize(root, (seam,))
    (producer,) = _producers(fragment)
    assert _rows_loaded(producer.op.loop_body, "A") == set(range(31))
    _assert_cut_computes_the_kernel(lifted, fragment, seed=0)


#: Six heads in groups of two over three groups of four keys: a head's products with its own group's keys, each times the
#: state, for a reader that has head and column in one loop.
_ONE_LOOP = """\
for c in 0..24:
  for k in 0..4:
    for v in 0..5:
      a = load A[c / 4, v]
      b = load K[4 * (c / 8) + k, v]
      p = a * b
      y <- add(y, p) over v
    s = load S[c / 4, k, c % 4]
    q = y * s
    z <- add(z, q) over k
  out[c] = z
"""
#: The same value for a second reader that has head and column in two loops.
_TWO_LOOPS = """\
for h in 0..6:
  for j in 0..4:
    for k2 in 0..4:
      for v2 in 0..5:
        a2 = load A[h, v2]
        b2 = load K[4 * (h / 2) + k2, v2]
        p2 = a2 * b2
        y2 <- add(y2, p2) over v2
      s2 = load S[h, k2, j]
      q2 = y2 * s2
      z2 <- add(z2, q2) over k2
    e = exp(z2)
    out2[h, j] = e
"""
#: A second reader of every key at each head.
_EVERY_KEY = """\
for h in 0..6:
  for w in 0..12:
    for v2 in 0..5:
      a2 = load A[h, v2]
      b2 = load K[w, v2]
      p2 = a2 * b2
      y2 <- add(y2, p2) over v2
    e = exp(y2)
    out2[h, w] = e
"""


@pytest.mark.parametrize(
    ("second", "out2", "cells"),
    [("", None, [(4, 6)]), (_TWO_LOOPS, (6, 4), [(4, 6)]), (_EVERY_KEY, (6, 12), [(4, 6), (6, 12)])],
    ids=["one reader", "a second reader of the same cells", "a second reader of every key"],
)
@pytest.mark.parametrize("groups", [3, 4], ids=["every group read", "a group nobody reads"])
def test_a_value_read_at_its_own_groups_keys_is_stored_over_those(second: str, out2, cells, groups: int) -> None:
    """The value depends on the head and on a key column, and a reader loads four columns a head: those of its group.
    Stored over head and column it would hold every group's, three times the cells anyone loads. Where another reader
    loads every column, that one's value is stored over all of them."""
    outputs = {"out": (24,), **({"out2": out2} if out2 else {})}
    lifted, root = _lifted(_hand_written(_ONE_LOOP + second, {"A": (6, 5), "K": (4 * groups, 5), "S": (6, 4, 4)}, outputs))
    seams = [seam for seam in cuttable_seams(root.op) if seam.target is not None and _loaded(seam.target) == {"A", "K"}]
    assert sorted(_extents(seam) for seam in seams if _reduces(seam)) == cells
    fragment = realize(root, tuple(seam for seam in seams if _reduces(seam)))
    for producer in _producers(fragment):
        assert _rows_loaded(producer.op.loop_body, "K") == set(range(12))
    _assert_cut_computes_the_kernel(lifted, fragment, seed=0)


#: A value over four rows of eight, called at the quotient and the remainder of a flat index of 31 cells and at its
#: rows: no call is at the last cell, which loads the row past a buffer of 31 rows.
_FLAT_FORM = """\
sub s(p0 in 0..4, p1 in 0..8) -> acc0:
  for a0 in 0..8:
    f32 in0 = load A[8 * p0 + p1, a0]
    f32 in1 = load B[p0, a0]
    v0 = in0 * in1
    acc0 <- add(acc0, v0) over a0
for a0 in 0..3:
  for a1 in 0..31:
    v0 = call s[A, B](a1 / 8, a1 % 8)
    f32 in0 = load C[a0, a1]
    v1 = in0 * v0
    acc0 <- add(acc0, v1) over a1
  for a2 in 0..8:
    v2 = call s[A, B](a0, a2)
    out[a0, a2] = v2
  out2[a0] = acc0
"""
#: A value over two blocks of eight rows of eight, called at the digits of a flat index of 100 cells by 64 and by 8:
#: the first block whole, then four rows, then four cells of the fifth row.
_NESTED_FORM = """\
sub s(p0 in 0..2, p1 in 0..8, p2 in 0..8) -> acc0:
  for a0 in 0..8:
    f32 in0 = load A[64 * p0 + 8 * p1 + p2, a0]
    f32 in1 = load B[p0, a0]
    v0 = in0 * in1
    acc0 <- add(acc0, v0) over a0
for a0 in 0..3:
  for a1 in 0..100:
    v0 = call s[A, B](a1 / 64, a1 / 8 % 8, a1 % 8)
    f32 in0 = load C[a0, a1]
    v1 = in0 * v0
    acc0 <- add(acc0, v1) over a1
  out[a0] = acc0
"""


#: The kernel of #1685 with the subroutine rule's box check deleted: one value over four rows by four, called at
#: ``(m, m)`` and at ``(j, i)``. No call is at 10 of its 16 cells, and there it reads rows -2 to 4 of a buffer of 3.
_DIAGONAL_FORM = """\
sub s(p0 in 0..4, p1 in 0..4) -> acc0:
  for a0 in 0..8:
    f32 in0 = load A[p1 - p0 + 1, a0]
    f32 in1 = load B[p1, a0]
    v0 = in0 * in1
    f32 in2 = load C[p0, a0]
    v1 = v0 * in2
    acc0 <- add(acc0, v1) over a0
for a0 in 0..2:
  for a1 in 0..2:
    v0 = call s[A, B, C](a1, a0)
    out[a0, a1] = v0
for a2 in 0..4:
  v1 = call s[A, B, C](a2, a2)
  out2[a2] = v1
"""
#: A join of #1685 with the box check in place: one value over seven rows by four, called at ``(i + j, j)`` and at
#: ``(u, v)``. The kernel reads rows 0 to 4 of ``Z``, and the box rows -2 to 7.
_SHIFTED_FORM = """\
sub s(p0 in 0..7, p1 in 0..4) -> acc0:
  for a0 in 0..8:
    f32 in0 = load X[p0, a0]
    f32 in1 = load Y[p1, a0]
    v0 = in0 * in1
    f32 in2 = load Z[p0 - p1 + 1, a0]
    v1 = v0 * in2
    acc0 <- add(acc0, v1) over a0
for a0 in 0..4:
  for a1 in 0..4:
    v0 = call s[X, Y, Z](a0 + a1, a1)
    out[a0, a1] = v0
for a2 in 0..2:
  for a3 in 0..2:
    v1 = call s[X, Y, Z](a2, a3)
    out2[a2, a3] = v1
"""


@pytest.mark.parametrize(
    ("form", "inputs", "outputs", "leaves"),
    [
        (_FLAT_FORM, {"A": (31, 8), "B": (4, 8), "C": (3, 31)}, {"out": (3, 8), "out2": (3,)}, True),
        (_FLAT_FORM, {"A": (32, 8), "B": (4, 8), "C": (3, 31)}, {"out": (3, 8), "out2": (3,)}, False),
        (_NESTED_FORM, {"A": (100, 8), "B": (2, 8), "C": (3, 100)}, {"out": (3,)}, True),
        (_DIAGONAL_FORM, {"A": (3, 8), "B": (4, 8), "C": (4, 8)}, {"out": (2, 2), "out2": (4,)}, True),
        (_SHIFTED_FORM, {"X": (7, 8), "Y": (4, 8), "Z": (5, 8)}, {"out": (4, 4), "out2": (2, 2)}, True),
    ],
    ids=["flat index", "flat index inside", "nested division", "diagonal", "shifted"],
)
def test_a_piece_over_a_box_loads_inside_its_buffers(form, inputs, outputs, leaves) -> None:
    """A value stored over its box loads, at a cell no call is at, wherever its index says: the last cell of four rows
    of eight past a buffer of 31 rows, the cells of two blocks of eight rows of eight past one of 100, of a value
    called at ``(m, m)`` and ``(j, i)`` ten of sixteen cells from row -2 to row 4 of a buffer of 3, and of one called
    at ``(i + j, j)`` and ``(u, v)`` rows -2 to 7 of a buffer of 5. Clamped, every row the piece loads is a row of its
    buffer, it loads every row the kernel's calls do, and the pieces compute the kernel. A piece whose loads stay
    inside its buffers is left as it is."""
    body = parse_body(form)
    (target,) = definitions(body)
    pieces, rest = cut_subroutines(body, {target: "w"})
    stored = {"w": tuple(axis.extent.as_static() for axis in target.axes)}
    shapes = {name: tuple(Literal(extent, "int") for extent in held) for name, held in {**inputs, **stored}.items()}
    piece = clamped(pieces["w"], shapes, ("w",))
    assert (piece != pieces["w"]) == leaves
    for name in target.buffers:
        assert _rows_loaded(body, name) <= _rows_loaded(piece, name) <= set(range(inputs[name][0])), name
    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(held).astype(np.float32) for name, held in inputs.items()}
    want = _host_outputs(_program((body, outputs), inputs=inputs), data)
    got = _host_outputs(_program((piece, stored), (rest, outputs), inputs=inputs), data)
    for each, kernel in zip(got, want, strict=True):
        np.testing.assert_allclose(each, kernel, rtol=1e-5, atol=1e-5)


#: A reduction over ``j`` in a range that starts at the row, of sums over ``k`` at row ``j - i``. The calls read rows 0
#: to 3, and the subroutine's box spans what the argument takes over the whole extent of ``j``: seven rows from row -3.
_RANGE_FROM_THE_ROW = """\
for i in 0..4:
  for j in i..4:
    for k in 0..8:
      x = load A[j - i, k]
      s <- add(s, x) over k
    y = load B[i, j]
    p = s * y
    t <- add(t, p) over j
  out[i] = t
"""
#: The causal form: over ``j`` in ``0..i + 1``, sums over ``k`` at row ``i - j``. The calls read rows 0 to 3, and the
#: subroutine's box spans what the argument takes over the whole extent of ``j``: seven rows from row -3.
_RANGE_TO_THE_ROW = """\
for i in 0..4:
  for j in 0..i + 1 of 4:
    for k in 0..8:
      x = load A[i - j, k]
      s <- add(s, x) over k
    y = load B[i, j]
    p = s * y
    t <- add(t, p) over j
  out[i] = t
"""


@pytest.mark.parametrize("body", [_RANGE_FROM_THE_ROW, _RANGE_TO_THE_ROW], ids=["from the row", "to the row"])
def test_a_piece_of_a_reduction_called_under_a_range_loads_inside_its_buffer(body: str) -> None:
    """A sum the kernel calls under a loop over a range of a row is stored over a box that spans its argument over the
    loop's whole extent. From the row or to it that is seven rows from three before the buffer, which the piece loads at
    the cells no call is at unless they are clamped; clamped, every row it loads is a row of the buffer, and the
    pieces compute the kernel."""
    graph = _hand_written(body, {"A": (4, 8), "B": (4, 4)}, {"out": (4,)})
    lifted, root = _lifted(graph)
    (seam,) = (seam for seam in cuttable_seams(root.op) if seam.target is not None and _loaded(seam.target) == {"A"})
    assert [axis.extent.as_static() for axis in seam.target.axes] == [7]
    fragment = realize(root, (seam,))
    (producer,) = _producers(fragment)
    assert _rows_loaded(producer.op.loop_body, "A") == set(range(4))
    _assert_cut_computes_the_kernel(lifted, fragment, seed=0)


def _norm_residual_graph(m: int = 16) -> Graph:
    """``y = x @ w`` read twice: under the norm's statistic reduce and at the residual add — the shape of a fused
    decoder half, whose o_proj result feeds the post-attention norm and the residual stream."""
    return _traced(
        "(lambda y: y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) + y)"
        f"(torch.matmul(torch.randn({m}, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16)))"
    )


def test_a_composed_cut_orders_a_chain_of_workspaces_whichever_order_its_seams_are_named_in() -> None:
    """The norm's scale reads the statistic's workspace and the statistic the product's: each piece follows the piece that
    writes what it reads, in whichever order the composed decision names the seams."""
    _, root = _lifted(_norm_residual_graph())
    seams = cuttable_seams(root.op)
    assert len(seams) == 3
    for order in permutations(seams):
        fragment = realize(root, order)
        fragment.validate()
        position = {node_id: at for at, node_id in enumerate(fragment.topological_order())}
        producers = _producers(fragment)
        assert len(producers) == 3
        chain = sorted(producers, key=lambda node: position[node.id])
        assert [len(set(node.inputs) & {other.id for other in producers}) for node in chain] == [0, 1, 1]


@pytest.mark.parametrize(
    ("operands", "seams"),
    [
        ("x[:, None] * y[None, :]", 0),
        ("torch.sigmoid(x)[:, None] * y[None, :]", 1),
        ("x[:, None] * torch.tanh(y)[None, :]", 1),
        ("torch.sigmoid(x)[:, None] * torch.tanh(y)[None, :]", 2),
    ],
    ids=["loads", "row-computed", "column-computed", "both-computed"],
)
def test_a_value_that_only_loads_is_no_seam(operands: str, seams: int) -> None:
    """An operand of an outer product is computed again at every cell of the other: it is repeated work, and a seam
    where it computes, the row operand as the column's. The kernel is one loop over its cells, so a row's value is
    repeated over its columns as a column's is over the rows. One that only loads copies global memory, and storing
    it removes no work."""
    _, root = _lifted(_traced(f"(lambda x, y: {operands})(torch.randn(8, dtype=torch.float16), torch.randn(16, dtype=torch.float16))"))
    assert len(cuttable_seams(root.op)) == seams


def test_pinned_fusion_lowers_one_computed_operand_kernel() -> None:
    lowered = _lower(_computed_operand_graph("a"), {"PLACE": "fuse"})
    assert len(_kernels(lowered)) == 1


@pytest.mark.parametrize("side", ("a", "b"))
def test_computed_operand_offers_fused_and_cut_and_pinned_cut_lowers(side: str) -> None:
    _, root = _lifted(_computed_operand_graph(side))
    seam = _computed_operand(root.op)
    cuda = _kernels(_lower_cut(_computed_operand_graph(side), seam.spelling))
    assert len(cuda) == 2
    assert len(cuda[1].inputs) == 2 and any("__place_" in name for name in cuda[1].inputs)
    assert {frozenset(row.items()) for row in _offered(_computed_operand_graph(side))} == {
        frozenset({("PLACE", "fuse")}),
        frozenset({(seam.spelling, "cut")}),
    }


def _sdpa_score() -> str:
    """The key of the sdpa kernel's score product: the one reduction that loads ``q`` and ``k`` and calls nothing."""
    _, root = _lifted(_sdpa_graph())
    (seam,) = _products(root.op)
    assert set(seam.target.buffers) == {"q", "k"}
    return seam.spelling


def test_sdpa_score_cut_is_offered_and_pinned_cut_lowers() -> None:
    score = _sdpa_score()
    offered = _offered(_sdpa_graph())
    assert {"PLACE": "fuse"} in offered
    assert {score: "cut"} in offered
    cuda = _kernels(_lower_cut(_sdpa_graph(), score))
    assert len(cuda) == 2  # the two pieces of the cut
    workspace = next(node.output for node in cuda if "__place_" in node.id)
    assert workspace.dtype.name == "f32"


def _sdpa_document(gpu_name: str | None = None):
    """The sdpa program's inventory on a 12.0 card: one target kernel, one traced-only row."""
    return inventory_document(_sdpa_graph(), (12, 0), gpu_name=gpu_name)


def _routed(document, arm: dict, *, measured: bool = True, target=None):
    """``document`` with the decision ``arm`` taken on its target and recorded as the DB holds it: the routing row, the
    pieces it minted, and a row per piece (measured at one microsecond when ``measured``)."""
    if target is None:
        [target] = document.targets()
    probe = RoutingRow(target.ref, arm, ("a piece",))
    ctx = Context.from_target((12, 0), gpu_name=document.gpu_name or None)
    taken = [kernels for route, _same, kernels in mint(target, [probe], ctx) if route is probe]
    if not taken:
        return document, None
    pieces = [document.add_kernel(piece) for piece in taken[0]]
    route = RoutingRow(target.ref, dict(arm), tuple(piece.ref for piece in pieces))
    document.add_routing(route)
    stand_in = Measurements(emmy_us=1.0, reference_us=2.0, reference_backend="torch") if measured else None
    for piece in pieces:
        document.rows.append(Row(name=f"sdpa.{piece.exact_identity[:12]}", kernel=piece.ref, knobs={}, measurements=stand_in))
    return document, route


#: A well-formed key of a subroutine no kernel here holds: the key a seam had before a change to how its value is
#: written moved it.
_STALE = "PLACE@s_0123456789ab"


def test_every_kernel_of_a_cut_is_named_by_its_own_identity() -> None:
    """Every piece of a cut is a kernel of its own: each is named by its exact identity, never by its
    parent's name, so a pin or a recorded route addresses each of them alone."""
    document, route = _routed(_sdpa_document(), {_sdpa_score(): "cut"})
    assert route is not None
    [target] = document.targets()
    names = [document.kernel(ref).name for ref in route.children]
    assert all(name == f"k_{document.kernel(ref).exact_identity[:12]}" for name, ref in zip(names, route.children, strict=True))
    assert len({target.name, *names}) == 1 + len(names)


def test_a_recorded_cut_is_taken_again_and_a_stale_route_mints_nothing() -> None:
    """A routing row's arm is taken again on the fresh parent by the restamp's mint: a seam the parent offers mints
    the pieces; a key that names no subroutine of the parent decides nothing, and so does a route naming one beside a
    real seam: a route is one decision of its kernel, and that one names a seam the parent does not have."""
    score = _sdpa_score()
    document, route = _routed(_sdpa_document(), {score: "cut"})
    assert route is not None and len(route.children) >= 2
    fresh, report = restamp(document)
    assert fresh == document and not report.changed

    document, route = _routed(_sdpa_document(), {_STALE: "cut"})
    assert route is None, "a key that names no subroutine of the kernel decides nothing"
    document, route = _routed(_sdpa_document(), {score: "cut", _STALE: "cut"})
    assert route is None, "a decision of seams the parent does not all have is another kernel's"


def test_a_moved_seam_is_re_spelled_by_the_pieces_it_minted() -> None:
    """A route stored under a name no seam has any more is taken again at the seam whose value its stored piece stores:
    the piece's key gives the name. The arm is re-spelled, and the pieces and their measured rows stand."""
    score = _sdpa_score()
    document, route = _routed(_sdpa_document(), {score: "cut"})
    moved = replace(document, routing=[replace(route, arm={_STALE: "cut"})])
    fresh, report = restamp(moved)
    assert fresh == document
    assert report.respelled == [f"{document.kernel(route.parent).name} { {_STALE: 'cut'} } -> { {score: 'cut'} }"]
    assert not report.dropped_routes and not report.rekeyed and not report.demoted


@pytest.mark.parametrize("position", range(2))
def test_a_moved_keep_is_re_spelled_by_the_kernel_it_left(position: int) -> None:
    """A decision that keeps a value mints no piece to find it by: it leaves one kernel, the parent that keeps the
    value. The restamp tries each value the fresh parent can keep in the place of the key it no longer offers, takes
    the one whose kernel is the stored one, and keeps that kernel and its measured row. The kernel here can keep a
    value of each of its two states' steps, and the two are one content, so the stored kernel alone says which."""
    graph = _traced(_TWO_KEPT)
    seams = _keeps(_walk(graph.copy()).op)
    names = [seam.target.name for seam in seams]
    keeps = [seam.spelling for seam in seams if names.count(seam.target.name) > 1]
    assert len(keeps) == 2 and len(set(names)) == 1
    document, route = _routed(inventory_document(graph, (12, 0)), {keeps[position]: "keep"})
    moved = replace(document, routing=[replace(route, arm={_STALE: "keep"})])
    fresh, report = restamp(moved)
    assert fresh == document
    assert report.respelled == [f"{document.kernel(route.parent).name} { {_STALE: 'keep'} } -> { {keeps[position]: 'keep'} }"]
    assert not report.dropped_routes and not report.rekeyed and not report.demoted


def test_a_moved_keep_is_re_spelled_beside_the_cut_its_decision_takes() -> None:
    """A decision that cuts a seam and keeps a value beside it names both. Where the key of the kept value moved and
    the cut's did not, the cut stands as it is named and the value is found by the kernels the decision left."""
    graph = _traced(_KEPT)
    arm = _mixed(_walk(graph.copy()))
    document, route = _routed(inventory_document(graph, (12, 0)), arm)
    stale = {**{key: value for key, value in arm.items() if value == "cut"}, _STALE: "keep"}
    fresh, report = restamp(replace(document, routing=[replace(route, arm=stale)]))
    assert fresh == document
    assert report.respelled == [f"{document.kernel(route.parent).name} {stale} -> {arm}"]
    assert not report.dropped_routes


def test_a_respell_that_stops_at_its_bound_says_so(monkeypatch) -> None:
    """Where a re-keyed piece stores another value, its key names no cut, and the respell realizes a bounded number of
    cuts of the fresh parent. A decision it drops because it stopped at that bound is named for it, apart from one
    that no cut of the parent takes the same way."""
    import json

    score = _sdpa_score()
    document, route = _routed(_sdpa_document(), {score: "cut"})
    moved = replace(
        document,
        kernels=[
            replace(kernel, loop_ir=json.loads(json.dumps(kernel.loop_ir).replace(" * ", " - ")))
            if kernel.ref in route.children
            else kernel
            for kernel in document.kernels
        ],
        routing=[replace(route, arm={_STALE: "cut"})],
    )
    monkeypatch.setattr(import_module("emmy.compiler.pipeline.search.golden.restamp"), "RESPELL_TRIES", 0)
    _fresh, report = restamp(moved)
    stale = moved.routing[0]
    assert report.dropped_routes[0] == f"{document.kernel(route.parent).name} {stale.arm}: the respell stopped at 0 cuts"
    assert not report.respelled


def test_a_decision_the_restamp_drops_says_which_kind_it_is() -> None:
    """A cut is found by the values its pieces store. One of a size the parent offers no cut of is told apart from one
    of a size it does offer, which can be a fault of the search, and what stood on the dropped pieces says the same."""
    module = import_module("emmy.compiler.pipeline.search.golden.restamp")
    score = _sdpa_score()
    document, route = _routed(_sdpa_document(), {score: "cut"})
    tile = document.kernel(route.parent).lifted
    assert module._untaken(document, route, tile) == "the parent offers a cut of that size and none gives these pieces"
    outputs = set(document.kernel(route.parent).loop_ir["outputs"])
    piece = next(document.kernel(ref) for ref in route.children if not outputs & set(document.kernel(ref).loop_ir["outputs"]))
    nodes = [
        {**node, "outputs": [[name, dtype, [7], *rest] for name, dtype, _dims, *rest in node["outputs"]]} for node in piece.loop_ir["nodes"]
    ]
    small = replace(piece, loop_ir={**piece.loop_ir, "nodes": nodes})
    other = replace(document, kernels=[small if kernel.ref == piece.ref else kernel for kernel in document.kernels])
    assert module._untaken(other, route, tile) == "the parent offers no cut of a value of that size now"


def test_two_stored_decisions_the_fresh_parent_spells_as_one_are_stored_once() -> None:
    """Two routes that once named two seams can be re-spelled to the one seam that holds both now. The restamp keeps
    the decision once: an import files one route per parent and arm, so a second copy would be a row that never lands."""
    score = _sdpa_score()
    document, route = _routed(_sdpa_document(), {score: "cut"})
    twice = replace(document, routing=[route, replace(route, arm={_STALE: "cut"})])
    fresh, report = restamp(twice)
    assert fresh.routing == [route] and fresh.kernels == document.kernels and fresh.rows == document.rows
    assert len(report.dropped_routes) == 1 and "already" in report.dropped_routes[0]


def test_a_joined_key_that_moved_is_re_spelled_as_a_joined_key() -> None:
    """A joined cut's key names a subroutine and an output region, and a change to how the subroutine's value is
    written moves it. The stored piece that writes a workspace beside the parent's output says the two were joined:
    the route is taken again at the joined key whose cut mints the stored pieces, never at the two seams apart."""
    from emmy.compiler.pipeline.passes.tile._subroutine import JOIN
    from emmy.compiler.pipeline.search.golden import GoldenFile
    from tests.compiler.realization.helpers import CASES_DIR

    document = GoldenFile.load(CASES_DIR / "fused" / "gdn-recurrence-join.json")
    [route] = document.routing
    [(key, _)] = route.arm.items()
    region = key.partition(JOIN)[2]
    assert region.startswith("store.")
    stale = {f"{_STALE}{JOIN}{region}": "cut"}
    moved = replace(document, routing=[replace(route, arm=stale)])
    fresh, report = restamp(moved)
    # The key is the one the fresh parent offers the cut under, whatever the file named it by.
    [respelled] = fresh.routing
    [(taken, value)] = respelled.arm.items()
    assert JOIN in taken and value == "cut"
    assert report.respelled == [f"{document.kernel(route.parent).name} {stale} -> {dict(respelled.arm)}"]
    assert not report.dropped_routes and respelled.children == route.children


def test_a_moved_seam_over_a_re_keyed_piece_is_re_spelled_by_what_its_pieces_read_and_write() -> None:
    """The change that moves a seam's key can also re-key a piece its cut mints. The stored pieces are then not what
    any cut of the fresh parent mints, yet the route is the same decision, so it is taken again at the cut whose
    pieces read the same program inputs and write the same outputs, one to one; the re-keyed piece loses its
    measurement, as under a seam that did not move."""
    import json

    score = _sdpa_score()
    document, route = _routed(_sdpa_document(), {score: "cut"})
    reader = document.kernel(route.children[-1])
    stale = replace(reader, loop_ir=json.loads(json.dumps(reader.loop_ir).replace("= 0.25", "= 0.5")))
    assert stale.exact_identity != reader.exact_identity
    moved = replace(
        document,
        kernels=[stale if kernel.ref == reader.ref else kernel for kernel in document.kernels],
        routing=[replace(route, arm={_STALE: "cut"})],
    )
    fresh, report = restamp(moved)
    assert report.respelled == [f"{document.kernel(route.parent).name} { {_STALE: 'cut'} } -> { {score: 'cut'} }"]
    assert not report.dropped_routes and fresh.routing == document.routing
    assert fresh.kernel(reader.ref).exact_identity == reader.exact_identity
    assert any(row.kernel == reader.ref and row.measurements is None for row in fresh.rows)


def _target_seams(document) -> tuple[Seam, ...]:
    """The seams the one target kernel of ``document`` offers."""
    [target] = document.targets()
    lifted = Pipeline.build(["tile/lift"]).run(target.program({}), ctx=_CTX, db=None)
    [node] = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    return cuttable_seams(node.op.with_io(lifted, node))


def test_a_moved_seam_over_a_re_keyed_piece_keeps_the_cut_whose_other_pieces_it_minted() -> None:
    """Two computed operands of an outer product of one input with itself, each computed again at every row above
    it, cut into pieces that read and write alike, so that match alone cannot tell their cuts apart. Of the matching
    cuts, the one that mints the most stored pieces again is the decision: here the producer, whose stored body did
    not change, keeps its identity and its measured row."""
    import json

    half = "dtype=torch.float16"
    document = inventory_document(
        _traced(
            "(lambda x, y: y[:, None, None] * torch.exp(x)[None, :, None] * torch.tanh(x)[None, None, :])"
            f"(torch.randn(64, {half}), torch.randn(2, {half}))"
        ),
        (12, 0),
    )
    seams = _target_seams(document)
    # A third seam is the product of two of the operands, which stands over the exponential.
    recorded = min((seam for seam in seams if "exp" in str(seam.target.body)), key=lambda seam: len(seam.target.axes)).spelling
    assert len(seams) == 3
    document, route = _routed(document, {recorded: "cut"})
    producer, consumer = (document.kernel(ref) for ref in route.children)
    stale = replace(consumer, loop_ir=json.loads(json.dumps(consumer.loop_ir).replace("tanh(", "sin(")))
    assert stale.exact_identity != consumer.exact_identity
    moved = replace(
        document,
        kernels=[stale if kernel.ref == consumer.ref else kernel for kernel in document.kernels],
        routing=[replace(route, arm={_STALE: "cut"})],
    )
    fresh, report = restamp(moved)
    assert report.respelled == [f"{document.kernel(route.parent).name} { {_STALE: 'cut'} } -> { {recorded: 'cut'} }"]
    assert fresh.routing == document.routing
    assert fresh.kernel(producer.ref).exact_identity == producer.exact_identity
    assert all(row.measured for row in fresh.rows if row.kernel == producer.ref)

    # With both pieces re-keyed nothing tells the cuts apart, and no decision is better than another value's.
    both = replace(producer, loop_ir=json.loads(json.dumps(producer.loop_ir).replace("exp(", "sin(")))
    assert both.exact_identity != producer.exact_identity
    kernels = [both if kernel.ref == producer.ref else kernel for kernel in moved.kernels]
    fresh, report = restamp(replace(moved, kernels=kernels))
    assert not fresh.routing and "nothing says which" in report.dropped_routes[0]
    assert all(seam.spelling in report.dropped_routes[0] for seam in seams if len(seam.target.axes) == 1)


def test_a_seam_the_re_keyed_parent_still_offers_but_that_cuts_other_pieces_is_re_spelled() -> None:
    """Two subroutines of one content are told apart by a number, which follows where the kernel's body first names
    the buffers each reads: a change of that order moves which product each key cuts. The stored key is still offered
    on the re-keyed parent, yet its pieces are neither the stored ones nor read and write as they do. Such an arm is
    re-spelled like a lost one, at the cut whose pieces stand for the stored ones, instead of filing the stored rows
    under the other product."""
    import json

    code = (
        "(lambda x, wq, wk, gq, gk: (lambda h: ((h @ wq) * gq, (h @ wk) + gk))(x * torch.rsqrt((x * x).mean(-1, keepdim=True))))"
        "(torch.randn(4, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16),"
        " torch.randn(64, 32, dtype=torch.float16), torch.randn(32, dtype=torch.float16), torch.randn(32, dtype=torch.float16))"
    )
    document = inventory_document(_traced(code), (12, 0))
    recorded, other = sorted(seam.spelling for seam in _target_seams(document) if _reduces(seam) and len(seam.target.params) == 2)
    assert recorded.partition(".")[0] == other.partition(".")[0], "one content, numbered"
    document, route = _routed(document, {recorded: "cut"})
    [target] = document.targets()
    assert _pieces_minted(target, {other: "cut"}) != _pieces_minted(target, {recorded: "cut"})
    stale = {
        ref: replace(document.kernel(ref), loop_ir=json.loads(json.dumps(document.kernel(ref).loop_ir).replace(" * ", " + ")))
        for ref in route.children
    }
    assert all(stale[ref].exact_identity != document.kernel(ref).exact_identity for ref in stale)
    moved = replace(
        document,
        kernels=[stale.get(kernel.ref, kernel) for kernel in document.kernels],
        routing=[replace(route, arm={other: "cut"})],
    )
    fresh, report = restamp(moved)
    assert report.respelled == [f"{document.kernel(route.parent).name} { {other: 'cut'} } -> { {recorded: 'cut'} }"]
    assert not report.dropped_routes and fresh.routing == document.routing
    assert {fresh.kernel(ref).exact_identity for ref in route.children} == {document.kernel(ref).exact_identity for ref in route.children}


@pytest.mark.parametrize("elsewhere", [False, True], ids=["named-here", "named-elsewhere"])
def test_a_seam_whose_parent_kept_its_identity_and_whose_pieces_did_not_is_re_spelled(elsewhere: bool) -> None:
    """A cut of one kernel at one seam mints one set of pieces. So when the parent is the stored kernel and the
    stored spelling mints other pieces, the name moved: the region is numbered another way. Three projections of one
    input by one weight are three regions that read and write alike, so the pieces of any one stand for those of any
    other and only their identities say which cut the route took. The route is re-spelled at that cut, its pieces
    kept. A piece the file holds once for several places names its outputs as another place does (``elsewhere``): a
    route of regions alone stores no workspace, so those are outputs of the parent all the same."""
    import json

    code = (
        "(lambda x, w: (lambda h: (h @ w, torch.relu(h) @ w, torch.tanh(h) @ w))(x * torch.rsqrt((x * x).mean(-1, keepdim=True))))"
        "(torch.randn(4, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16))"
    )
    document = inventory_document(_traced(code), (12, 0))
    regions = {seam.spelling: seam.outputs for seam in _target_seams(document) if seam.outputs}
    _, recorded, other = regions
    document, route = _routed(document, {recorded: "cut"})
    [target] = document.targets()
    assert _pieces_minted(target, {other: "cut"}) != _pieces_minted(target, {recorded: "cut"})

    def held(kernel):
        wire = json.dumps(kernel.loop_ir)
        for (name,) in regions.values():
            wire = wire.replace(f'"{name}"', f'"{name}_there"').replace(f"{name}[", f"{name}_there[")
        return replace(kernel, loop_ir=json.loads(wire))

    there = {ref: held(document.kernel(ref)) for ref in route.children} if elsewhere else {}
    assert all(there[ref].exact_identity == document.kernel(ref).exact_identity for ref in there), "a name is no identity"
    moved = replace(
        document,
        kernels=[there.get(kernel.ref, kernel) for kernel in document.kernels],
        routing=[replace(route, arm={other: "cut"})],
    )
    fresh, report = restamp(moved)
    assert report.respelled == [f"{document.kernel(route.parent).name} { {other: 'cut'} } -> { {recorded: 'cut'} }"]
    assert not report.dropped_routes and not report.rekeyed and fresh.routing == document.routing


def test_a_piece_stored_for_two_cuts_is_re_spelled_by_what_it_writes() -> None:
    """Two projections of one shape cut into pieces of one identity, which the file stores once, under the buffer
    names of the cut recorded first. Those names say nothing of the other cut, so when a change re-keys its pieces
    and moves its key, the restamp re-spells it at the cut whose other piece reads and writes as the stored one."""
    import json

    code = (
        "(lambda x, wq, wk, gq, gk: (lambda h: ((h @ wq) * gq, (h @ wk) + gk))(x * torch.rsqrt((x * x).mean(-1, keepdim=True))))"
        "(torch.randn(4, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16),"
        " torch.randn(64, 32, dtype=torch.float16), torch.randn(32, dtype=torch.float16), torch.randn(32, dtype=torch.float16))"
    )
    document = inventory_document(_traced(code), (12, 0))
    first, recorded = sorted(seam.spelling for seam in _target_seams(document) if _reduces(seam) and len(seam.target.params) == 2)
    document, _ = _routed(document, {first: "cut"})
    document, route = _routed(document, {recorded: "cut"})
    held = [ref for ref in route.children if sum(ref in other.children for other in document.routing) == 2]
    assert len(held) == 1, "the two projections' pieces are one stored kernel"
    stale = {
        ref: replace(document.kernel(ref), loop_ir=json.loads(json.dumps(document.kernel(ref).loop_ir).replace(" * ", " + ")))
        for ref in route.children
    }
    moved = replace(
        document,
        kernels=[stale.get(kernel.ref, kernel) for kernel in document.kernels],
        routing=[*document.routing[:-1], replace(route, arm={_STALE: "cut"})],
    )
    fresh, report = restamp(moved)
    assert report.respelled == [f"{document.kernel(route.parent).name} { {_STALE: 'cut'} } -> { {recorded: 'cut'} }"]
    assert not report.dropped_routes and fresh.routing[-1] == route


_TWO_PROJECTIONS = (
    "(lambda x, wq, wk, gq, gk: (lambda h: ((h @ wq) * gq, (h @ wk) + gk))(x * torch.rsqrt((x * x).mean(-1, keepdim=True))))"
    "(torch.randn(4, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16),"
    " torch.randn(64, 32, dtype=torch.float16), torch.randn(32, dtype=torch.float16), torch.randn(32, dtype=torch.float16))"
)


def test_a_cut_of_two_moved_seams_is_re_spelled_at_both() -> None:
    """A change to how subroutines are named moves every key of an arm at once. The arm is found again whole: each
    stored workspace takes the subroutine that stores it, and the cut that mints the stored pieces is the decision."""
    document = inventory_document(_traced(_TWO_PROJECTIONS), (12, 0))
    arm = {seam.spelling: "cut" for seam in _target_seams(document) if _reduces(seam) and len(seam.target.params) == 2}
    assert len(arm) == 2
    document, route = _routed(document, arm)
    stale = {_STALE: "cut", "PLACE@s_ba9876543210": "cut"}
    fresh, report = restamp(replace(document, routing=[replace(route, arm=stale)]))
    assert not report.dropped_routes and not report.rekeyed and fresh == document
    assert len(report.respelled) == 1


@pytest.mark.parametrize("places", [1, 2])
def test_a_cut_of_two_sizes_over_re_keyed_pieces_is_re_spelled_whole(places: int) -> None:
    """A feed-forward layer cut into its projection, its norm and its gated product. Its other values of those sizes are
    offered too, and with every piece re-keyed no part of the cut matches alone: the value of one size and those of the
    other are right together or not at all, so the restamp tries every combination. Pieces the file holds for two
    ``places`` say no more by the names of what they read, and any cut of those sizes writes alike: the decision is the
    one whose pieces compute what the stored ones do, not a factor of the gated product in the place of the product."""
    import json

    half = "dtype=torch.float16"
    document = inventory_document(
        _traced(
            "(lambda r, a, w, n, g, u, d: (lambda h: (lambda m: h + (torch.nn.functional.silu(m @ g) * (m @ u)) @ d)"
            "(h * torch.rsqrt((h * h).mean(-1, keepdim=True)) * n))(r + a @ w))"
            f"(torch.randn(4, 32, {half}), torch.randn(4, 32, {half}), torch.randn(32, 32, {half}), torch.randn(32, {half}),"
            f" torch.randn(32, 64, {half}), torch.randn(32, 64, {half}), torch.randn(64, 32, {half}))"
        ),
        (12, 0),
    )
    offered = [seam for seam in _target_seams(document) if seam.target is not None and len(seam.target.axes) == 2]
    projection = next(seam for seam in offered if _reduces(seam) and not definitions(seam.target.body))
    norm = next(seam for seam in offered if seam.target.axes[1].extent == 32 and not _reduces(seam) and "rsqrt" in str(seam.target.body))
    gated = next(seam for seam in offered if not _reduces(seam) and seam.target.axes[1].extent == 64)
    document, route = _routed(document, {seam.spelling: "cut" for seam in (projection, norm, gated)})
    stale = {
        ref: replace(document.kernel(ref), loop_ir=json.loads(json.dumps(document.kernel(ref).loop_ir).replace(" * ", " - ")))
        for ref in route.children
    }
    assert all(stale[ref].exact_identity != document.kernel(ref).exact_identity for ref in stale)
    moved = replace(
        document,
        kernels=[stale.get(kernel.ref, kernel) for kernel in document.kernels],
        routing=[replace(route, arm={f"PLACE@s_{place}{n}": "cut" for n in range(3)}) for place in range(places)],
    )
    fresh, _ = restamp(moved)
    assert fresh.routing == document.routing


def test_a_moved_seam_is_re_spelled_when_its_pieces_name_the_outputs_as_another_place_does() -> None:
    """A piece the file holds once for several places has the buffer names of one of them, so the parent's outputs
    can go by other names in it. The arm cuts one subroutine and so stores one workspace: the piece's other writes
    are outputs of the parent, and the moved seam is found by the pieces' identities all the same."""
    import json

    document = inventory_document(_traced(_TWO_PROJECTIONS), (12, 0))
    [target] = document.targets()
    recorded, _ = sorted(seam.spelling for seam in _target_seams(document) if _reduces(seam) and len(seam.target.params) == 2)
    document, route = _routed(document, {recorded: "cut"})

    def held(kernel):
        wire = json.dumps(kernel.loop_ir)
        for name in target.loop_ir["outputs"]:
            wire = wire.replace(f'"{name}"', f'"{name}_there"').replace(f"{name}[", f"{name}_there[")
        return replace(kernel, loop_ir=json.loads(wire))

    there = {ref: held(document.kernel(ref)) for ref in route.children}
    assert all(there[ref].exact_identity == document.kernel(ref).exact_identity for ref in there), "a name is no identity"
    assert any(there[ref] != document.kernel(ref) for ref in there)
    moved = replace(
        document,
        kernels=[there.get(kernel.ref, kernel) for kernel in document.kernels],
        routing=[replace(route, arm={_STALE: "cut"})],
    )
    fresh, report = restamp(moved)
    assert report.respelled == [f"{document.kernel(route.parent).name} { {_STALE: 'cut'} } -> { {recorded: 'cut'} }"]
    assert not report.dropped_routes and not report.rekeyed and fresh.routing == document.routing


def test_a_target_stored_as_another_programs_piece_stays_the_target_when_the_cut_mints_another_kernel() -> None:
    """One stored kernel can be one program's target and the piece of another program's cut. When the fresh cut mints
    a piece of another identity, the decision points at that piece and the target keeps its own body, so a restamp of
    the whole file and a restamp of each program agree."""
    from emmy.compiler.pipeline.search.golden.working import _append

    x = "torch.randn(4, 64, dtype=torch.float16)"
    fused = f"(lambda x, w: (x * torch.rsqrt((x * x).mean(-1, keepdim=True))) @ w)({x}, torch.randn(64, 32, dtype=torch.float16))"
    document = inventory_document(_traced(fused), (12, 0))
    (normed,) = [seam.spelling for seam in _target_seams(document) if not _reduces(seam) and len(seam.target.params) == 2]
    document, route = _routed(document, {normed: "cut"})
    [target] = document.targets()
    _append(_traced(f"(lambda x: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6))({x})"), ctx=_CTX, document=document)
    [other] = [kernel for kernel in document.targets() if kernel.ref != target.ref]
    [piece] = [ref for ref in route.children if not set(document.kernel(ref).loop_ir["outputs"]) & set(target.loop_ir["outputs"])]
    held = replace(
        document,
        kernels=[kernel for kernel in document.kernels if kernel.ref != piece],
        rows=[row for row in document.rows if row.kernel != piece],
        routing=[replace(route, children=tuple(other.ref if ref == piece else ref for ref in route.children))],
    )
    fresh, _ = restamp(held)
    assert fresh.kernel(other.ref) == other and other.ref not in fresh.routing[0].children
    for kernel in fresh.targets():
        assert not restamp(fresh, traced=kernel.traced)[1].changed


def _pieces_minted(target, arm: dict) -> set[str]:
    """The identities of the pieces cutting ``target`` at ``arm`` mints."""
    probe = RoutingRow(target.ref, arm, ("a piece",))
    return {
        kernel.exact_identity
        for route, _same, kernels in mint(target, [probe], Context.from_target((12, 0)))
        if route is probe
        for kernel in kernels
    }


@requires_cuda
def test_softmax_statistic_cut_is_offered_and_pinned_cut_lowers() -> None:
    _, root = _lifted(_softmax_graph())
    # The row's maximum, which every exponent of the row reads; the exponent, which the sum and the quotient both
    # read; and the sum, a reduction read once.
    maximum, exponent, denominator = cuttable_seams(root.op)
    assert _reduces(maximum) and not _reduces(exponent) and _reduces(denominator)
    assert [call.target for call in denominator.target.body.iter_of_type(Call)] == [exponent.target]
    offered = _offered(_softmax_graph())
    assert {"PLACE": "fuse"} in offered and all({seam.spelling: "cut"} in offered for seam in (maximum, exponent, denominator))
    lowered = _lower_cut(_softmax_graph(), exponent.spelling, Context.probe())
    cuda = _kernels(lowered)
    assert len(cuda) == 2
    values = np.linspace(-3, 3, 128, dtype=np.float16).reshape(4, 32)
    got = CudaBackend().run(lowered, input_data={"x": values})[0].outputs["out"]
    shifted = values.astype(np.float32) - values.max(axis=-1, keepdims=True).astype(np.float32)
    expected = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(got, expected, rtol=2e-3, atol=2e-3)


def _two_output_graph() -> Graph:
    """One product stored through two activations: a kernel with two outputs that compute nothing in common but the
    product they both call."""
    half = "dtype=torch.float16"
    return _traced(
        f"(lambda a, b: (lambda h: (h.relu(), h.sigmoid()))(torch.matmul(a, b)))(torch.randn(8, 16, {half}), torch.randn(16, 8, {half}))"
    )


def test_an_output_region_cut_preserves_both_outputs_and_lowers_both_pieces() -> None:
    """Each output of the kernel is a region. Cutting either leaves the same two pieces, so one arm is offered for
    the two, beside the product's; the pinned cut keeps the program's outputs and lowers a kernel per output."""
    graph = _two_output_graph()
    _, root = _lifted(graph)
    (product,) = _products(root.op)
    regions = [seam for seam in cuttable_seams(root.op) if seam.outputs]
    assert len(regions) == 2 and all(seam.spelling.startswith("PLACE@store.b") for seam in regions)
    cuts = [next(iter(row)) for row in _offered(_two_output_graph()) if next(iter(row.values())) == "cut"]
    assert cuts == [product.spelling, regions[0].spelling]
    lowered = _lower_cut(_two_output_graph(), regions[0].spelling)
    assert lowered.outputs == graph.outputs and len(graph.outputs) == 2
    assert len(_kernels(lowered)) == 2


_GQA = "attention/rmsnorm-gqa-b-cut.json"
#: The buffers the normalized key of the GQA case reads: the key and its norm's weight. The norm's scalars are
#: literals of the body.
_GQA_KEY = {"x1", "x4"}


def _nested_attention_cut(pins: dict[str, str]) -> Graph:
    match, graph = _case_match(_GQA)
    with pinned_knobs(pins):
        result = _CUT.rewrite(match, graph.nodes[match.root_node_id])
    options = result if isinstance(result, list) else [result]
    cut = next(option for option in options if "cut" in option.knobs.values())
    return cut.expand()[0]


def _piece_with_seam(fragment: Graph):
    return next(node for node in _pieces(fragment) if cuttable_seams(node.op))


def test_scoped_place_cut_is_consumed_once_by_both_pieces() -> None:
    key = _seam(case_target_tile(_GQA), reads=_GQA_KEY, reduces=False).spelling
    fragment = _nested_attention_cut({key: "cut"})
    pieces = _pieces(fragment)

    assert len(pieces) == 2 and not any(node.op.placement_decided for node in pieces)
    node = _piece_with_seam(fragment)
    # The pin is consumed by the parent's cut: the piece takes its own fork, as an unpinned compile's piece does.
    with pinned_knobs({key: "cut"}):
        options = _CUT.rewrite(_match(fragment, node), node)
    assert {"fuse", "cut"} <= {value for option in options for value in option.knobs.values()}


def test_unpinned_place_keeps_offering_fuse_and_recursive_cuts() -> None:
    fragment = _nested_attention_cut({})
    node = _piece_with_seam(fragment)

    assert not node.op.placement_decided
    options = _CUT.rewrite(_match(fragment, node), node)
    assert {"fuse", "cut"} <= {value for option in options for value in option.knobs.values()}


_COMPOSED = "attention/rmsnorm-qk-sdpa-composed-cut.json"


def test_composed_scoped_place_pins_cut_together_and_foreign_pins_are_skipped() -> None:
    """Scoped cuts compose; the producers that read no other workspace are one kernel, while their reader stays
    cut."""
    match, graph = _case_match(_COMPOSED)
    tile = graph.nodes[match.root_node_id].op
    normed_q = _seam(tile, reads={"q", "qw"}, reduces=False)
    normed_k = _seam(tile, reads={"k", "kw"}, reduces=False)
    statistic_k = _seam(tile, reads={"k"}, reduces=True)  # nested inside the normalized key
    pins = {
        normed_q.spelling: "cut",
        normed_k.spelling: "cut",
        statistic_k.spelling: "cut",
        _STALE: "cut",  # no such subroutine here — another kernel's pin
    }
    with pinned_knobs(pins):
        fork = _CUT.rewrite(match, graph.nodes[match.root_node_id])
    assert set(fork.knobs) == {normed_q.spelling, normed_k.spelling, statistic_k.spelling}
    (fragment,) = fork.expand()
    pieces = _pieces(fragment)
    producers = _producers(fragment)
    assert len(producers) == 2 and len(pieces) == 3
    fused = next(node for node in producers if len(node.outputs) == 2)
    assert len([seam for seam in cuttable_seams(fused.op) if seam.outputs]) == 2
    assert not fused.op.placement_decided, "a later output cut must still be offered"
    assert not any(node.op.placement_decided for node in pieces)
    workspaces = {tensor.name for producer in producers for tensor in producer.outputs}
    assert any(set(node.inputs) & workspaces for node in producers)


def test_a_joined_pin_whose_region_reads_the_subroutine_is_refused_by_name() -> None:
    """A joined cut hands one piece a subroutine and an output region that does not read it. Both outputs here read
    the normalized row, so a key that joins it with either region names two seams no joined cut offers."""
    lifted, root = _lifted(
        _traced(
            "(lambda x, a, b: (lambda h: (h @ a, h + b))(x * torch.rsqrt((x * x).mean(-1, keepdim=True))))"
            "(torch.randn(4, 64), torch.randn(64, 8), torch.randn(64))"
        )
    )
    seams = cuttable_seams(root.op)
    normed = next(seam for seam in seams if seam.target is not None)
    region = region_seams(root.op, (normed.target,))[0]
    assert not join_pairs(root.op, seams)
    with pinned_knobs({joined_spelling(normed, region): "cut"}), pytest.raises(ValueError, match="joins two seams no joined cut offers"):
        _CUT.rewrite(_match(lifted, root), root)


def test_import_files_each_row_under_the_kernel_it_decides(monkeypatch) -> None:
    """Golden evidence is per kernel, in the DB as in the file: the decision is a routing row on the parent, and
    each piece's row is that piece's perf row, under the golden's source. The parent ran as no kernel and has none."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    document, route = _routed(_sdpa_document(), {_sdpa_score(): "cut"})
    db = SearchDB()
    assert import_rows(db, Context.from_target((12, 0)), document, document.rows, source="golden:test") == len(route.children)
    assert [stored.arm for stored in db.iter_routing()] == [route.arm]
    rows = list(db.iter_perf_rows())
    identity = document.identities()
    assert {row.kernel for row in rows} == {identity[child] for child in route.children}
    assert all((row.us, row.source) == (1.0, "golden:test") for row in rows)


def test_an_import_names_a_decision_by_the_values_its_pieces_store(caplog) -> None:
    """A file stores the names an earlier compiler gave the cuts. The import reads each decision off its pieces, so the
    DB holds the name the parent's fork offers, in the decision and in the mark that the file took it, and a compile
    prices the cut from its pieces' rows. The file keeps what it says. A decision whose pieces are not the parent's keeps
    its name, which no fork offers, and the log says so."""
    document, route = _routed(_sdpa_document(), {_sdpa_score(): "cut"})
    ctx = Context.from_target((12, 0))
    stale = replace(document, routing=[replace(route, arm={_STALE: "cut"})])
    db = SearchDB()
    import_rows(db, ctx, stale, stale.rows, source="golden:test")
    parent = document.identities()[route.parent]
    assert [stored.arm for stored in db.iter_routing()] == [route.arm]
    assert [taken[4] for taken in db.iter_taken()] == [route.arm] * len(list(db.iter_taken())) != []
    assert [arm for arm, _us in db.priced_arms(ctx, parent, bindings={})] == [route.arm]
    assert stale.routing[0].arm == {_STALE: "cut"}

    other = replace(stale, routing=[replace(stale.routing[0], children=route.children[1:])])
    db = SearchDB()
    with caplog.at_level("INFO", logger="emmy.compiler.pipeline"):
        import_rows(db, ctx, other, other.rows, source="golden:test")
    assert [stored.arm for stored in db.iter_routing()] == [{_STALE: "cut"}]
    assert "1 decision(s) have no name by key" in caplog.text


def test_a_multi_output_kernels_entry_carries_the_identity_its_live_fork_carries() -> None:
    """A kernel that writes SEVERAL output buffers is stored under the identity its live fork carries. Every evidence
    row a golden contributes is keyed by that identity, so an entry derived from one output slot alone would key the
    rows off a fingerprint no fork can produce and the deploy would read none of them."""

    graph = Graph()
    _input(graph, "x", (8,))
    graph.add_node(ElementwiseOp("relu"), ["x"], Tensor("hot", (8,), "f16"), node_id="hot")
    graph.add_node(ElementwiseOp("negative"), ["hot"], Tensor("cold", (8,), "f16"), node_id="cold")
    graph.inputs, graph.outputs = ["x"], ["hot", "cold"]
    document = inventory_document(graph, (12, 0))
    [kernel] = document.kernels
    assert set(kernel.loop_ir["outputs"]) == {"hot", "cold"}, "the fused target is ONE kernel writing two buffers"
    with evidence_scope([]):
        lowered = Pipeline.build(CUDA_PASSES).run(kernel.program({}), ctx=_CTX, db=None)
    [op] = [node.op for node in lowered.nodes.values() if isinstance(node.op, CudaOp)]
    assert kernel_tile(op).identity_key(with_io=True) == kernel.exact_identity


# ---------------------------------------------------------------------------
# The routing lane: a recorded ROUTING row decides a placement fork.
# ---------------------------------------------------------------------------

#: A card in the ``emmy.gpu`` registry, so the record's context reconstructs without a live device.
_ROUTING_CARD = "NVIDIA GeForce RTX 5090"


def _deploy_kernels(document) -> list[str]:
    """Resolve the sdpa program through the deploy policy with ``document`` as the card's golden scope — imported into
    the compile's DB, as every compile imports its golden scope — and return the resolved kernel set. ``prior=None``
    pins the non-recorded forks to emission order, so the recorded evidence is the only thing that can move the
    answer."""
    from emmy.compiler.pipeline.search.golden.evidence import evidence_db
    from emmy.compiler.pipeline.search.policy.greedy import greedy_decide

    ctx = Context.from_target((12, 0), gpu_name=_ROUTING_CARD)
    lowered = Pipeline.build(LOOP_PASSES).run(_sdpa_graph(), ctx=ctx)
    with evidence_scope([document] if document is not None else []):
        db = evidence_db(None, ctx)
        terminal, _trace = Run(pipeline=Pipeline.build(TILE_PASSES), ctx=ctx).resolve(lowered, greedy_decide(prior=None, db=db))
    return sorted(node.id for node in terminal.nodes.values() if isinstance(node.op, TileOp))


def test_a_recorded_kernel_set_deploys_the_cut_its_routing_row_records(monkeypatch) -> None:
    """A routing row on the target's kernel, priced from the rows of the pieces it minted, is what makes the deploy
    take the cut: with no rows the fork falls to emission order (fuse), a routing row whose pieces carry no row prices
    nothing, and the routing row beside its pieces' rows deploys the one seam it records."""
    monkeypatch.setenv("EMMY_FAST_MATH", "0")
    fused = _deploy_kernels(None)
    assert len(fused) == 1, f"with no recorded route the fork falls to emission order (fuse): {fused}"

    score = _sdpa_score()
    unpriced, route = _routed(_sdpa_document(_ROUTING_CARD), {score: "cut"}, measured=False)
    assert route is not None and _deploy_kernels(unpriced) == fused, "a routing row alone prices nothing: its pieces have no row"

    routed, _route = _routed(_sdpa_document(_ROUTING_CARD), {score: "cut"})
    deployed = _deploy_kernels(routed)
    assert sum(1 for name in deployed if "__place_" in name) == 1, f"the routing row deploys its one seam: {deployed}"


def test_cut_value_identity_keeps_updates_of_carried_state_read_before_the_update() -> None:
    from emmy.compiler.ir.stmt import Accum, canonicalize_identity

    body = parse_body(
        """
        for k in 0..8:
            x = load x[k]
            shift = subtract(x, maximum)
            total <- add(total, shift) over k
            maximum <- maximum(maximum, x) over k
            unused <- add(unused, x) over k
        """
    )
    pruned = body.pruned(("total",))
    assert {stmt.name for stmt in pruned.iter_of_type(Accum)} == {"total", "maximum"}
    renamed = Body(stmt.rename({"maximum": "another_maximum", "total": "another_total"}) for stmt in body)
    assert canonicalize_identity(pruned).key == canonicalize_identity(renamed.pruned(("another_total",))).key


def _assert_one_producer_serves_every_reader(root: Node, seam: Seam) -> Graph:
    """Cutting ``seam`` leaves one piece that computes its value, and no other piece reads what it is computed from:
    every reader loads the workspace. The fragment."""
    fragment = realize(root, (seam,))
    (producer,) = _producers(fragment)
    readers = [node for node in _pieces(fragment) if node is not producer]
    assert readers and all(producer.id in node.inputs for node in readers)
    assert not any(set(seam.target.buffers) & set(node.inputs) for node in readers)
    return fragment


def _projection_views_graph() -> Graph:
    """One matrix result read as flat rows, adjacent pairs, and blocks of sixteen."""
    return _traced(
        "(lambda x,w: (lambda y: (y.reshape(2,2,16).abs().amax(-1), "
        "y.reshape(2,16,2)[:,:,0] + y.reshape(2,16,2)[:,:,1], y))(torch.matmul(x,w)))"
        "(torch.randn(2,32,dtype=torch.float16), torch.randn(32,32,dtype=torch.float16))"
    )


def _block_pair_projection_graph() -> Graph:
    """One matrix result read as packed pairs and blocks, with no flat-row reader."""
    return _traced(
        "(lambda x,w: (lambda y: (y.reshape(2,2,16).abs().amax(-1), "
        "y.reshape(2,16,2)[:,:,0] + y.reshape(2,16,2)[:,:,1]))(torch.matmul(x,w)))"
        "(torch.randn(2,32,dtype=torch.float16), torch.randn(32,32,dtype=torch.float16))"
    )


def _flat_projection(tile: TileOp) -> Seam:
    """The seam that is the projection over its own 32 columns."""
    return _seam(tile, reads={"x0", "x1"}, reduces=True, extents=(2, 32))


def test_block_projection_cut_reuses_one_producer_for_packed_pairs() -> None:
    """The block view and both lanes of a packed pair read one projection at other columns: one seam over the
    projection's own columns, whose workspace serves all three."""
    _, root = _lifted(_block_pair_projection_graph())
    products = _products(root.op)
    assert [_extents(seam) for seam in products] == [(2, 32)], [seam.spelling for seam in products]
    _assert_one_producer_serves_every_reader(root, products[0])


@requires_cuda
def test_block_projection_cut_matches_packed_pair_and_block_oracles() -> None:
    graph = _block_pair_projection_graph()
    cut = _lower_cut(graph, _flat_projection(_lifted(graph)[1].op).spelling, Context.probe())
    rng = np.random.default_rng(31)
    x = rng.standard_normal((2, 32)).astype(np.float16)
    w = rng.standard_normal((32, 32)).astype(np.float16)
    result = CudaBackend().run(cut, input_data=dict(zip(cut.inputs, (x, w), strict=True)))[0].outputs
    y = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(result["add"], y.reshape(2, 16, 2).astype(np.float32).sum(-1).astype(np.float16), rtol=2e-2, atol=3e-2)
    np.testing.assert_allclose(result["amax"], np.abs(y).reshape(2, 2, 16).max(-1), rtol=2e-2, atol=3e-2)


def test_flat_projection_cut_reuses_one_producer_for_pair_and_block_views() -> None:
    """The flat, pair and block views read one projection: one seam over its own columns, whose workspace serves
    them all."""
    _, root = _lifted(_projection_views_graph())
    products = _products(root.op)
    assert [_extents(seam) for seam in products] == [(2, 32)], [seam.spelling for seam in products]
    _assert_one_producer_serves_every_reader(root, products[0])


@requires_cuda
def test_reindexed_projection_cut_matches_pair_and_block_oracles() -> None:
    """Workspace reads preserve each original channel's row, including the two packed-pair lanes."""
    graph = _projection_views_graph()
    cut = _lower_cut(graph, _flat_projection(_lifted(graph)[1].op).spelling, Context.probe())
    rng = np.random.default_rng(21)
    x = rng.standard_normal((2, 32)).astype(np.float16)
    w = rng.standard_normal((32, 32)).astype(np.float16)
    result = CudaBackend().run(cut, input_data=dict(zip(cut.inputs, (x, w), strict=True)))[0].outputs
    y = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
    expected = {
        "matmul": y,
        "add": y.reshape(2, 16, 2).astype(np.float32).sum(-1).astype(np.float16),
        "amax": np.abs(y).reshape(2, 2, 16).max(-1),
    }
    for name, value in expected.items():
        np.testing.assert_allclose(result[name], value, rtol=2e-2, atol=3e-2)


def _wider_buffer_views_graph() -> Graph:
    """A per-head contraction whose operand reads a buffer head-major at an offset, ``z[64 + 32·h + v]``, as a GDN
    layer's recurrence output reads the value channels of its fused projection; the result is read flat (a norm's
    statistic), by blocks of sixteen and by packed pairs (an NVFP4 encode). The block and pair copies read the offset
    buffer at ``64 + 32·h + 16·b + l``, which holds no subterm equal to their row ``16·b + l``."""
    return _traced(
        "(lambda S,q,z: (lambda o: (o.reshape(4,2,16).abs().amax(-1), o.reshape(4,16,2)[:,:,0]+o.reshape(4,16,2)[:,:,1], "
        "o.pow(2).sum(-1)))(((S + z.reshape(-1)[64:].reshape(4,1,32)) * q.reshape(2,16).repeat_interleave(2,0)[:,:,None]).sum(1)))"
        "(torch.randn(4,16,32), torch.randn(32), torch.randn(1,192))"
    )


def test_flat_view_serves_block_and_pair_views_read_inside_a_wider_buffer() -> None:
    """One seam stands for the flat, block and pair copies, and cutting it leaves one producer in the kernel set. It is
    stored over the four heads by the 32 channels, the head one parameter or its two digits."""
    _, root = _lifted(_wider_buffer_views_graph())
    products = _products(root.op)
    assert [math.prod(_extents(seam)) for seam in products] == [4 * 32], [seam.spelling for seam in products]
    _assert_one_producer_serves_every_reader(root, products[0])


@pytest.mark.parametrize("m", [16, 1])
def test_a_value_read_under_a_reduce_and_at_the_free_axis_is_one_seam(m: int) -> None:
    """The product is read under the statistic's reduce and at the kernel's free axis. It is one value: one seam,
    and cutting it once stores it once, with both readers loading the workspace."""
    _, root = _lifted(_norm_residual_graph(m))
    products = _products(root.op)
    assert len(products) == 1, [seam.spelling for seam in cuttable_seams(root.op)]
    _assert_one_producer_serves_every_reader(root, products[0])
    assert len(_kernels(_lower_cut(_norm_residual_graph(m), products[0].spelling))) == 2


@requires_cuda
@pytest.mark.parametrize("m", [16, 1])
def test_a_value_read_twice_and_cut_once_computes_the_right_answer(m: int) -> None:
    graph = _norm_residual_graph(m)
    (seam,) = _products(_lifted(graph)[1].op)
    cut = _lower_cut(graph, seam.spelling, Context.probe())
    rng = np.random.default_rng(0)
    x = rng.standard_normal((m, 64)).astype(np.float16)
    w = rng.standard_normal((64, 32)).astype(np.float16)
    inputs = dict(zip(cut.inputs, (x, w), strict=True))
    (out_name,) = cut.outputs
    got = CudaBackend().run(cut, input_data=inputs)[0].outputs[out_name].astype(np.float32)
    y = x.astype(np.float32) @ w.astype(np.float32)
    expected = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) + y
    np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-1)


def _stream_statistic_graph(gated: bool) -> Graph:
    """A per-(row, stream) statistic read under two scopes, the shape of a hyper-connection's norm: inside the
    contraction over the flattened ``streams * width`` axis, where the stream is ``k // 16``, and over the stream axis
    itself. A per-stream gate is read at the stream, so neither copy reads that coordinate through one expression;
    without it, both read the stream only as ``stream * 16``."""
    g, x, gate = ("g, ", "(x.view(8, 4, 16) * g[..., None])", "torch.randn(8, 4), ") if gated else ("", "x.view(8, 4, 16)", "")
    return _traced(
        f"(lambda x, {g}w1, w2: (lambda s: (x.view(8, 4, 16) * s[..., None]).reshape(8, 64) @ w1 + s @ w2)({x}.pow(2).sum(-1)))"
        f"(torch.randn(8, 64), {gate}torch.randn(64, 3), torch.randn(4, 3))"
    )


@pytest.mark.parametrize("gated", [True, False])
def test_a_value_stored_once_per_group_of_a_flattened_axis_is_one_seam_with_its_stream_axis_copy(gated: bool) -> None:
    """The flattened copy reads the statistic only at ``k // 16``, so its workspace stores one cell per stream; it is
    the copy over the stream axis. Cut once, both read one workspace and the values stay."""
    lifted, root = _lifted(_stream_statistic_graph(gated))
    statistics = _products(root.op)
    assert [_extents(seam) for seam in statistics] == [(4, 8)], [seam.spelling for seam in statistics]
    fragment = realize(root, tuple(statistics))
    (producer,) = _producers(fragment)
    assert all(producer.id in node.inputs for node in _pieces(fragment) if node is not producer)
    _assert_cut_computes_the_kernel(lifted, fragment, seed=3)


def test_a_piece_formed_again_keeps_every_output_it_owns(monkeypatch) -> None:
    """A piece that writes an output beside its workspace, formed again as a closed nest at one row, lost that
    output's store: the region that does not read the row sat outside the row loop. The formed kernel then declared
    an output nothing wrote, and a Gemma-3 layer's first half had no kernel once a prior picked that cut and the
    weight's source layout. A formed kernel that owns fewer outputs is not taken; the piece stays as minted."""
    from emmy.compiler.pipeline.passes.tile import _row

    tile = _lifted(_two_output_graph())[1].op
    owned = [spec.write.output for spec in tile.output_specs]
    assert len(owned) == 2
    lift = _row.lift_nest

    def one_output(body, shapes):
        formed = lift(body, shapes)
        return replace(formed, output_specs=formed.output_specs[:1])

    monkeypatch.setattr(_row, "lift_nest", one_output)
    assert [spec.write.output for spec in _row.reformed(tile, _row.io_shapes(tile)).output_specs] == owned


def _head_norm_graph() -> Graph:
    """A product normalized over each head of a flat (head, head-dim) width that a projection then reads: the shape of
    a Gated DeltaNet readout. The statistic reads the product under its own reduce over the head dim; the normalized
    value reads it at the flat coordinate's head and remainder. The product's operand is stacked and selected by the
    chunk."""
    return _traced(
        "(lambda q, s0, s1, w: (lambda y: (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6))"
        ".permute(0, 2, 1, 3).reshape(8, 48) @ w)(torch.matmul(q, torch.stack([s0, s1]))))"
        "(torch.randn(2, 4, 4, 12), torch.randn(4, 12, 12), torch.randn(4, 12, 12), torch.randn(48, 5))"
    )


def test_a_value_read_at_a_flat_coordinates_remainder_is_one_seam_with_its_copy_over_that_axis() -> None:
    """The copy at the flat coordinate reads ``(i / 12, i % 12)`` where the copy under the statistic reads
    ``(i / 12, j)``. They are one value: one seam, and cut once the product is computed once and both read its
    workspace, the flat copy at the remainder. Two seams ran the product twice (a Gated DeltaNet layer's readout, 87
    of 315 microseconds)."""
    lifted, root = _lifted(_head_norm_graph())
    products = _products(root.op)
    _assert_cut_computes_the_kernel(lifted, realize(root, tuple(products)), seed=3)
    # One cell per row, head and column: the row is read as its chunk and its place in the chunk, two parameters.
    assert [math.prod(_extents(seam)) for seam in products] == [8 * 4 * 12], [seam.spelling for seam in products]
    _assert_one_producer_serves_every_reader(root, products[0])


def _block_scaled_norm_residual_graph() -> Graph:
    """The norm-and-residual readers of ``_norm_residual_graph`` over a block-scaled linear: weight
    row ``n`` times its scale row ``n // 8``, the shape of an FP8 linear with a per-block scale."""
    return _traced(
        "(lambda x,w,s: (lambda y: y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) + y)"
        "(torch.matmul(x, (w * s.repeat_interleave(8, 0)).t())))"
        "(torch.randn(16,64,dtype=torch.float16), torch.randn(32,64,dtype=torch.float16), torch.randn(4,64,dtype=torch.float16))"
    )


def _scaled_products(tile: TileOp) -> list[Seam]:
    """The seams of a block-scaled linear that are its product: the reductions over the scaled weight, a value they
    call. The norm's statistic calls the product alone."""
    return [
        seam
        for seam in cuttable_seams(tile)
        if _reduces(seam) and any(reduction(call.target) is None for call in seam.target.body.iter_of_type(Call))
    ]


def test_a_block_scale_read_at_a_row_divided_by_the_block_reads_through_the_weight_row() -> None:
    """The scale index ``n // 8`` is a function of the weight row ``n``, not a second coordinate beside it: the
    product, which the statistic and the residual both read, is one seam stored once per ``[m, n]`` instead of over
    ``[m, n // 8, n]``."""
    _, root = _lifted(_block_scaled_norm_residual_graph())
    products = _scaled_products(root.op)
    assert [math.prod(_extents(seam)) for seam in products] == [16 * 32], [seam.spelling for seam in products]
    fragment = _assert_one_producer_serves_every_reader(root, products[0])
    (producer,) = _producers(fragment)
    assert math.prod(_shape(producer.output)) == 16 * 32


_PER_HEAD_NORM = "(lambda q: q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6))"


def _head_major_block_scaled_graph(reader: str) -> Graph:
    """``reader`` over a block-scaled linear whose block is the head: weight row ``n`` times its scale row ``n // 8``,
    the result ``y`` read head-major. The reader addresses the weight at ``8*h + d`` (or ``16*h + d`` and
    ``16*h + d + 8``, the two halves of each 16-row head) and the scale at the head, which the simplifier spells ``h``
    (``2*h`` and ``2*h + 1``), not as a division of the row."""
    return _traced(
        f"(lambda x,w,s: (lambda y: {reader})(torch.matmul(x, (w * s.repeat_interleave(8, 0)).t())))"
        "(torch.randn(16,64,dtype=torch.float16), torch.randn(32,64,dtype=torch.float16), torch.randn(4,64,dtype=torch.float16))"
    )


@pytest.mark.parametrize(
    ("reader", "rows"),
    [
        (f"{_PER_HEAD_NORM}(y.view(16, 4, 8))", 32),
        (f"{_PER_HEAD_NORM}(y.view(16, 2, 16)[..., :8])", 16),
        (f"{_PER_HEAD_NORM}(y.view(16, 2, 16)[..., :8]) * torch.sigmoid(y.view(16, 2, 16)[..., 8:])", 32),
    ],
    ids=["heads", "first-halves", "both-halves"],
)
def test_a_block_scale_read_at_the_head_of_a_head_major_row_reads_through_the_weight_row(reader: str, rows: int) -> None:
    """The scale's head is a function of the weight row (its row divided by the block), not a second coordinate: the
    product is stored over the ``rows`` rows its readers read, once each, instead of sweeping ``[m, heads, rows]``.
    The two halves of a head are a product each, over the rows that half reads, and the cut computes what the fused
    kernel does."""
    lifted, root = _lifted(_head_major_block_scaled_graph(reader))
    products = _scaled_products(root.op)
    fragment = realize(root, tuple(products))
    # The fused kernel and the cut round the f16 result differently, by up to one f16 ulp.
    _assert_cut_computes_the_kernel(lifted, fragment, seed=5, rtol=2e-3, atol=2e-3)
    assert sum(math.prod(_extents(seam)) for seam in products) == 16 * rows, [seam.spelling for seam in products]


def _padded_token_projection_graph() -> Graph:
    """A normed projection of 4 tokens padded to a 64-row chunk and contracted over the chunk: the projection reads
    its token clamped, ``(t < 4) ? t : 0`` over ``t < 64``, while the norm's statistic is read at the bare ``t``."""
    return _traced(
        "(lambda x,w,v: torch.nn.functional.pad(torch.sigmoid((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) @ w.t()),"
        " (0, 0, 0, 60)).t().matmul(v))(torch.randn(4,64), torch.randn(4,64), torch.randn(64,8))"
    )


def test_a_statistic_cut_read_at_the_bare_token_beside_a_clamped_product_reads_at_the_address() -> None:
    """The projection's piece reads the statistic's own workspace at the token the address stands for, and the cut
    computes what the fused kernel does."""
    lifted, root = _lifted(_padded_token_projection_graph())
    _assert_cut_computes_the_kernel(lifted, realize(root, cuttable_seams(root.op)), seed=7, atol=1e-6)


def _history_window_projection_graph() -> Graph:
    """Two rows of a causal window over 3 history rows and 2 normed projected tokens, each row's window contracted
    with a kernel: row 0 reads its token clamped, ``(w < 3) ? 0 : w - 3``, and row 1 ``(w < 2) ? 0 : w - 2``, over
    the window position ``w < 4``, while the norm's statistic is read at the bare token."""
    return _traced(
        "(lambda x,w,h,k,v: (lambda p: (torch.stack([torch.cat([h, p[:1]]), torch.cat([h[1:], p])]) * k).sum(1).matmul(v))"
        "(torch.sigmoid((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) @ w.t())))"
        "(torch.randn(2,64), torch.randn(16,64), torch.randn(3,16), torch.randn(4,16), torch.randn(16,8))"
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, value-twice): a value the kernel reads at some of the cells of another one is a cut of its "
        "own, where main offered one for both. It waits for the owner: one cut "
        "for both takes away the choice to cut the narrow one alone"
    ),
)
def test_a_product_read_through_a_window_clamp_is_stored_over_its_tokens() -> None:
    """Row 1 reads token 0 at window positions 0 to 2 and token 1 at position 3: the projection is stored over its
    two tokens, each window position loads the token it clamps to, and the cut computes what the fused kernel does."""
    lifted, root = _lifted(_history_window_projection_graph())
    _assert_cut_computes_the_kernel(lifted, realize(root, cuttable_seams(root.op)), seed=11, atol=1e-6)
    assert _extents(_seam(root.op, reads={"x0", "x1"}, reduces=True)) == (2, 16)


def _flat_row_mix_graph() -> Graph:
    """Rows 8..23 of a normed vector's projection read as a 4x4 block under a softmax, which reads it three times:
    one product whose copies address the weight at the flat row ``4*i + j + 8``."""
    return _traced(
        "(lambda x,w: torch.softmax(((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) @ w.float().t())"
        "[:, 8:24].reshape(1,4,4), -1))(torch.randn(1,64), torch.randn(24,64,dtype=torch.float16))"
    )


def test_a_flat_row_product_reads_a_nested_cut_at_its_own_coordinate() -> None:
    """The softmax's maximum, its denominator and its output read one product at the flat row: one seam, stored over
    the 16 rows read, counted from the first of them. The normed vector cut inside it keeps its workspace
    over its own 64 elements, in the size-one row the kernel holds; the product, a contraction over its own
    coordinates, keeps none. The product's piece loads the vector there, and the cut computes what the fused kernel
    does."""
    lifted, root = _lifted(_flat_row_mix_graph())
    product = _seam(root.op, reads={"x0", "x1"}, reduces=True, extents=(16,))
    normed = _seam(root.op, reads={"x0"}, reduces=False, extents=(64,))
    assert normed.target in {call.target for call in product.target.body.iter_of_type(Call)}
    fragment = realize(root, (product, normed))
    assert sorted(_shape(node.output) for node in _producers(fragment)) == [(1, 64), (16,)]
    _assert_cut_computes_the_kernel(lifted, fragment, seed=3, atol=1e-6)


_DECODE_NORM = "(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) * g"


def test_a_cut_piece_is_the_kernel_its_value_lifts_to_as_a_program_of_its_own(monkeypatch) -> None:
    """A one-row decode norm feeding a projection, cut at the normed vector: the piece stores the vector in the
    size-one row the kernel holds, as the program that computes the norm alone stores it, so the piece is that
    program's kernel, whatever its workspace is called. Stored without the row, it is another kernel."""
    _, root = _lifted(_traced(f"(lambda x,g,w: ({_DECODE_NORM}) @ w.t())(torch.randn(1,64), torch.randn(64), torch.randn(32,64))"))
    _, alone = _lifted(_traced(f"(lambda x,g: {_DECODE_NORM})(torch.randn(1,64), torch.randn(64))"))
    normed = next(seam for seam in cuttable_seams(root.op) if seam.target is not None and not _reduces(seam) and _extents(seam) == (64,))
    want = alone.op.identity_key(with_io=True)

    def piece() -> TileOp:
        fragment = realize(root, (normed,))
        (producer,) = _producers(fragment)
        assert producer.outputs[0].name not in alone.op.outputs, "the workspace is not named as the program's output"
        return producer.op.with_io(fragment, producer)

    kept = piece()
    assert _shape(next(iter(kept.outputs.values()))) == (1, 64)
    assert kept.identity_key(with_io=True) == want
    module = import_module(realize.__module__)
    orders = module.workspace_orders
    monkeypatch.setattr(module, "workspace_orders", lambda body, targets, units=(): orders(body, targets))
    rowless = piece()
    assert _shape(next(iter(rowless.outputs.values()))) == (64,)
    assert rowless.identity_key(with_io=True) != want


def test_re_keyed_pieces_pair_with_the_stored_pieces_that_read_the_same_inputs() -> None:
    """When every piece of a cut is re-keyed, no exact identity tells the stored pieces apart, and the fresh
    pieces need not come in the stored order. Each stored piece then takes the fresh piece that reads the same
    inputs of the target and writes outputs of the same type and size: the inputs keep their program names, so a q
    and a k projection piece of one shape stay apart. Here the product alone reads an input, and the norm's
    statistic and the residual differ in what they write."""
    import json

    from emmy.compiler.pipeline.search.golden.restamp import _writes

    _, root = _lifted(_norm_residual_graph())
    (product,) = _products(root.op)
    (statistic,) = [seam for seam in cuttable_seams(root.op) if seam.spelling != product.spelling and "rsqrt" not in str(seam.target.body)]
    document, route = _routed(inventory_document(_norm_residual_graph()), {product.spelling: "cut", statistic.spelling: "cut"})
    [target] = document.targets()
    inputs = set(target.loop_ir["inputs"])

    def signature(kernel) -> tuple:
        return frozenset(set(kernel.loop_ir["inputs"]) & inputs), _writes(kernel)

    assert len({signature(document.kernel(ref)) for ref in route.children}) == len(route.children) == 3
    stale = {
        ref: replace(document.kernel(ref), loop_ir=json.loads(json.dumps(document.kernel(ref).loop_ir).replace(" * ", " - ")))
        for ref in route.children
    }
    assert all(stale[ref].exact_identity != document.kernel(ref).exact_identity for ref in stale)
    reordered = replace(route, children=route.children[::-1])
    changed = replace(document, kernels=[stale.get(kernel.ref, kernel) for kernel in document.kernels], routing=[reordered])

    fresh, report = restamp(changed)

    assert fresh.routing == [reordered]
    assert {stale[ref].name for ref in route.children} <= {line.split()[0] for line in report.rekeyed}
    assert {ref: fresh.kernel(ref).exact_identity for ref in route.children} == {
        ref: document.kernel(ref).exact_identity for ref in route.children
    }


def test_a_product_read_under_a_statistic_is_one_seam_beside_its_sibling_product() -> None:
    """``k = x @ wk`` is read under the norm's statistic and at the output, ``v = x @ wv`` at the output alone: two
    products of one content, each one seam, told apart by a number. Cutting ``k`` stores it once for both its
    readers and leaves ``v`` where it was."""
    _, root = _lifted(_twin_norm_graph())
    normed, plain = sorted(_products(root.op), key=lambda seam: seam.spelling)
    assert normed.named.name == plain.named.name and [normed.spelling, plain.spelling] == [f"PLACE@{normed.named.name}.{n}" for n in (1, 2)]
    (statistic,) = [seam for seam in cuttable_seams(root.op) if _reduces(seam) and seam.target.body.iter_of_type(Call)]
    if statistic.target.body.iter_of_type(Call)[0].target == plain.target:  # which is the first is the key's to say
        normed, plain = plain, normed
    assert [call.target for call in statistic.target.body.iter_of_type(Call)] == [normed.target]
    fragment = realize(root, (normed,))
    (producer,) = _producers(fragment)
    (reader,) = [node for node in _pieces(fragment) if node is not producer]
    assert set(producer.inputs) == set(normed.target.buffers)
    assert producer.id in reader.inputs and set(plain.target.buffers) <= set(reader.inputs)
    assert len(_kernels(_lower_cut(_twin_norm_graph(), normed.spelling))) == 2


@requires_cuda
def test_a_product_cut_beside_its_sibling_computes_the_right_answer() -> None:
    graph = _twin_norm_graph()
    normed, _plain = sorted(_products(_lifted(graph)[1].op), key=lambda seam: seam.spelling)
    cut = _lower_cut(graph, normed.spelling, Context.probe())
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 64)).astype(np.float16)
    wk = rng.standard_normal((64, 32)).astype(np.float16)
    wv = rng.standard_normal((64, 32)).astype(np.float16)
    inputs = dict(zip(cut.inputs, (x, wk, wv), strict=True))
    (out_name,) = cut.outputs
    got = CudaBackend().run(cut, input_data=inputs)[0].outputs[out_name].astype(np.float32)
    k = x.astype(np.float32) @ wk.astype(np.float32)
    v = x.astype(np.float32) @ wv.astype(np.float32)
    expected = k / np.sqrt((k * k).mean(-1, keepdims=True) + 1e-6) + v
    np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-1)


def _rope_graph() -> Graph:
    """RoPE over ``q = x @ wq`` (four heads of eight) and ``k = x @ wk`` (two heads, each read by two):
    ``t * cos + rotate_half(t) * sin`` for each. Each projection is read at its own column and at the two
    half-shifted ones."""
    return _traced(
        "(lambda x, wq, wk, c, s: (lambda q, k: q * c + torch.cat((-q[..., 4:], q[..., :4]), -1) * s"
        " + k * c + torch.cat((-k[..., 4:], k[..., :4]), -1) * s)"
        "(torch.matmul(x, wq).view(1, 4, 8), torch.matmul(x, wk).view(1, 2, 8).repeat_interleave(2, 1)))"
        "(torch.randn(1, 64, dtype=torch.float16), torch.randn(64, 32, dtype=torch.float16), torch.randn(64, 16, dtype=torch.float16),"
        " torch.randn(1, 1, 8, dtype=torch.float16), torch.randn(1, 1, 8, dtype=torch.float16))"
    )


def _rope_cut() -> dict[str, str]:
    """The pins that cut both projections of the RoPE kernel."""
    return {seam.spelling: "cut" for seam in _products(_lifted(_rope_graph())[1].op)}


def test_a_projection_read_at_shifted_columns_is_one_seam_whose_workspace_its_copies_read() -> None:
    """RoPE's rotate-half reads each projection at its own column and at the two half-shifted ones, and the repeated
    k head reads its weight once per q head. Each projection is one seam: cut there, each weight is read once, the q
    workspace stores four heads, the k workspace two, and the reader loads each workspace at the three columns a
    copy reads."""
    pins = _rope_cut()
    assert len(pins) == 2
    with pinned_knobs(pins):
        lowered = Pipeline.build(LOOP_PASSES).run(_rope_graph(), ctx=_CTX)
        cut, _ = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=_CTX).resolve(lowered, lambda fork: fork.options[0])

    def loads(node) -> list[tuple[str, str]]:
        return [(stmt.input, str(stmt.index[-1])) for stmt in node.op.loop_body.iter() if isinstance(stmt, Load)]

    *producers, consumer = (cut.nodes[nid] for nid in cut.topological_order() if isinstance(cut.nodes[nid].op, TileOp))
    workspaces = [tensor for node in producers for tensor in node.outputs]
    assert sorted(_shape(tensor) for tensor in workspaces) == [(16,), (32,)], "k keeps its two heads, q its four"
    assert sorted(name for node in producers for name, _ in loads(node) if name in ("x1", "x2")) == ["x1", "x2"], "each weight is read once"
    for node in producers:
        for buffer in node.buffer_names():
            assert len({column for name, column in loads(consumer) if name == buffer}) == 3, "the reader loads a workspace at three columns"


@requires_cuda
def test_a_rope_projection_cut_once_computes_the_right_answer() -> None:
    cut = _lower(_rope_graph(), _rope_cut(), Context.probe())
    rng = np.random.default_rng(0)
    x, wq, wk = (rng.standard_normal(shape).astype(np.float16) for shape in ((1, 64), (64, 32), (64, 16)))
    c, s = (rng.standard_normal((1, 1, 8)).astype(np.float16) for _ in range(2))
    inputs = dict(zip(cut.inputs, (x, wq, wk, c, s), strict=True))
    (out_name,) = cut.outputs
    got = CudaBackend().run(cut, input_data=inputs)[0].outputs[out_name].astype(np.float32)

    def rope(t):
        return t * c.astype(np.float32) + np.concatenate((-t[..., 4:], t[..., :4]), -1) * s.astype(np.float32)

    q = (x.astype(np.float32) @ wq.astype(np.float32)).reshape(1, 4, 8)
    k = np.repeat((x.astype(np.float32) @ wk.astype(np.float32)).reshape(1, 2, 8), 2, axis=1)
    np.testing.assert_allclose(got, rope(q) + rope(k), rtol=2e-2, atol=2e-1)


def _gqa_value_graph() -> Graph:
    """``v = x @ w`` over two heads of eight, each head repeated for two query heads and contracted at the
    flattened (head, head-dim) channel, as the output projection reads a GQA value."""
    return _traced(
        "(lambda x, w, y: torch.matmul(torch.matmul(x, w).view(1, 2, 8).repeat_interleave(2, 1).reshape(1, 32), y))"
        "(torch.randn(1, 64, dtype=torch.float16), torch.randn(64, 16, dtype=torch.float16), torch.randn(32, 16, dtype=torch.float16))"
    )


def _gqa_value(graph: Graph) -> str:
    """The key of the GQA value's projection: the product that loads the activation and the value weight."""
    return _seam(_lifted(graph)[1].op, reads={"x0", "x1"}, reduces=True).spelling


def test_a_gqa_value_read_at_its_flat_channel_is_stored_once_per_kv_head() -> None:
    """The value's head is read as ``(i // 8) // 2`` beside its head-dim ``i % 8``: the piece stores 16
    cells, not 32, and reads its weight at the plain column instead of through the repeat. The reader
    loads it at ``(i // 16) * 8 + i % 8``."""
    graph = _gqa_value_graph()
    with pinned_knobs({_gqa_value(graph): "cut"}):
        lowered = Pipeline.build(LOOP_PASSES).run(graph, ctx=_CTX)
        cut, _ = Run(pipeline=Pipeline.build(["tile/lift", "tile/cut"]), ctx=_CTX).resolve(lowered, lambda fork: fork.options[0])
    producer, _consumer = _pieces(cut)
    assert _shape(producer.output) == (16,)
    (weight,) = [stmt for stmt in producer.op.loop_body.iter() if isinstance(stmt, Load) and stmt.input == "x1"]
    assert "/" not in str(weight.index[-1]) and "%" not in str(weight.index[-1])


@requires_cuda
def test_a_gqa_value_stored_once_per_kv_head_computes_the_right_answer() -> None:
    graph = _gqa_value_graph()
    cut = _lower_cut(graph, _gqa_value(graph), Context.probe())
    rng = np.random.default_rng(0)
    x, w, y = (rng.standard_normal(shape).astype(np.float16) for shape in ((1, 64), (64, 16), (32, 16)))
    (out_name,) = cut.outputs
    got = CudaBackend().run(cut, input_data=dict(zip(cut.inputs, (x, w, y), strict=True)))[0].outputs[out_name].astype(np.float32)
    v = np.repeat((x.astype(np.float32) @ w.astype(np.float32)).reshape(1, 2, 8), 2, axis=1).reshape(1, 32)
    np.testing.assert_allclose(got, v @ y.astype(np.float32), rtol=2e-2, atol=5e-1)


def test_a_one_row_kernels_statistic_is_a_seam_stored_in_one_cell() -> None:
    """A norm over one row has a statistic with no parameter. It is a reduction all the same: the cut stores it in
    one cell and computes what the fused kernel does."""
    lifted, root = _lifted(
        _traced("(lambda x,w: (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) @ w.t())(torch.randn(1,64), torch.randn(16,64))")
    )
    statistics = [seam for seam in cuttable_seams(root.op) if seam.target is not None and not seam.target.axes]
    assert statistics, [seam.spelling for seam in cuttable_seams(root.op)]
    fragment = realize(root, (statistics[0],))
    cells = [tuple(dim.as_static() for dim in fragment.buffer(name).shape) for name in fragment.nodes if "__place_" in name]
    assert cells == [(1,)]
    _assert_cut_computes_the_kernel(lifted, fragment, seed=3, rtol=2e-3, atol=2e-3)


def test_the_two_halves_of_a_row_are_one_subroutine_over_the_row() -> None:
    """A projection read at its first eight features and at the eight right behind them is one product over the
    sixteen, not two: each weight row is computed in one kernel, and the cut computes what the fused kernel does."""
    lifted, root = _lifted(
        _traced("(lambda x,w: (lambda y: y[..., :8] * torch.sigmoid(y[..., 8:]))(x @ w.t()))(torch.randn(4,64), torch.randn(16,64))")
    )
    products = [seam for seam in cuttable_seams(root.op) if _reduces(seam)]
    assert [_extents(seam) for seam in products] == [(4, 16)], [seam.spelling for seam in products]
    _assert_cut_computes_the_kernel(lifted, realize(root, tuple(products)), seed=11, rtol=2e-3, atol=2e-3)
