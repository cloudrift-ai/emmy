"""A measured kernel's Loop IR wire — the definition a ``kernel`` row stores — re-lowers to the kernel it came
from.

The tune DB keys a kernel on its EXACT identity and stores :func:`kernel_wire`'s wire beside it: the body the
kernel was formed from, bound to its own buffers. An export lowers those wires again, so each has to come
back as the same kernel under the current compiler — the lift, the twist and the identity strategy giving it the
same exact identity, clustered identity and ``S_*`` stamps — for every kind of kernel the compiler mints, which is
what the realization corpus lets this assert without a GPU: a fused kernel, the pieces of a placement cut, a
cross-CTA split's pieces, the kernels of two recurrences a cut takes apart, a twisted attention kernel. The one kind
formed from no loop op — a piece carved from a twisted tree, whose derived body the lift does not take back — keeps
its derived body, whose buffers
still say which symbolic dims a measurement of it binds (what ``priced_arms`` projects a parent's sizes onto), and is
reached through its parent's program instead (``formed`` is false on its row)."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from emmy.compiler.graph import Graph
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.wire import formed_from, kernel_bindings, kernel_tile, kernel_wire, symbolic_vars
from tests.compiler.realization import helpers as corpus

CASES = (
    "fused/norm-linear-f16-scalar-reduce.json",
    "fused/linear-add-place-cut-sm70.json",
    "reduce/cross-cta-matmul-kernel.json",
    "reduce/sinkhorn-two-chains-sm70_xfail_realized.json",
    "matmul/f16-cut-splitk-unit-row.json",
    "attention/sdpa-hd128-softmax-v-mma.json",
    "attention/rmsnorm-qk-sdpa-stat-cut.json",
)
#: Pieces carved from a twisted attention tree: the decode split-KV pair. A cut piece is formed from the Loop
#: kernel the cut rewrote, so no cut mints one.
UNFORMED_CASES = ("attention/sdpa-gqa-decode-split-kv.json",)


def _relowered(wire: dict, ctx):
    """The wire alone through the lowering passes, every fork at its first leaf — the tile kernels it mints."""
    from emmy.compiler.pipeline import LOWERING_PASSES, Pipeline
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.pins import unpinned_decisions

    run = Run(pipeline=Pipeline.build(LOWERING_PASSES), ctx=ctx)
    with unpinned_decisions():
        graph, _trace = run.resolve(Graph.from_wire(wire), lambda fp: next(fp.leaves()))
    return [kernel_tile(node.op) for node in graph.nodes.values() if isinstance(node.op, CudaOp)]


def _stamps(tile) -> dict[str, float]:
    from emmy.compiler.pipeline.search.features import stamps

    return stamps(tile)


def _identities(op) -> tuple[str, str]:
    return op.identity_key(with_io=True), op.identity_key(with_io=True)


@pytest.mark.known_gap(
    "reduce/sinkhorn-two-chains-sm70_xfail_realized.json",
    reason=(
        "known gap (#1710, case-loses-its-row): the restamped corpus case is left with no row "
        "(sinkhorn-two-chains: the roll): its decision names nothing the fresh kernel offers; main realizes it"
    ),
)
@pytest.mark.parametrize("case_path", CASES)
def test_every_kernel_of_a_set_re_lowers_from_its_wire_to_itself(case_path):
    case = corpus.load_case(corpus.CASES_DIR / case_path)
    ctx = case.context()
    graph, taken = corpus.lowered(case, ctx)
    kernels = [node.op for node in graph.nodes.values() if isinstance(node.op, CudaOp)]
    assert kernels
    exact = set()
    for cuda in kernels:
        tile = kernel_tile(cuda)
        assert tile is not None and formed_from(tile) is not None, cuda.kernel_name
        wire = kernel_wire(tile)
        assert symbolic_vars(wire) == set(kernel_bindings(tile)), cuda.kernel_name
        [again] = _relowered(wire, ctx)
        assert _identities(again) == _identities(tile), cuda.kernel_name
        assert _stamps(again) == _stamps(tile) and _stamps(tile), cuda.kernel_name
        exact.add(_identities(tile)[0])
    # The identity read off the tile is the one each of the case's stored kernels computes from its own Loop IR.
    assert exact <= set(case.document.identities().values())
    if not any(taken):
        assert case.target.exact_identity in exact


@pytest.mark.parametrize("case_path", UNFORMED_CASES)
def test_a_piece_of_a_twisted_kernel_keeps_a_wire_that_names_its_symbolic_dims(case_path):
    case = corpus.load_case(corpus.CASES_DIR / case_path)
    graph, _taken = corpus.lowered(case, case.context())
    tiles = [kernel_tile(node.op) for node in graph.nodes.values() if isinstance(node.op, CudaOp)]
    unformed = [tile for tile in tiles if formed_from(tile) is None]
    assert unformed, "the case mints a piece the lift cannot form"
    for tile in unformed:
        assert symbolic_vars(kernel_wire(tile)) == set(kernel_bindings(tile)), tile.name


def test_bindings_are_the_hints_a_bench_sizes_a_symbolic_kernel_by():
    case = corpus.load_case(corpus.CASES_DIR / "reduce/combine-amax-ilp-symbolic.json")
    graph, _taken = corpus.lowered(case, case.context())
    [cuda] = [node.op for node in graph.nodes.values() if isinstance(node.op, CudaOp)]
    tile = kernel_tile(cuda)
    bindings = kernel_bindings(tile)
    assert bindings, "a symbolic case binds at least one dim"
    assert all(isinstance(size, int) and size > 0 for size in bindings.values())
    assert symbolic_vars(kernel_wire(tile)) == set(bindings)
    # A static kernel binds nothing: two rows of it never differ by size.
    static = corpus.load_case(corpus.CASES_DIR / "fused/norm-linear-f16-scalar-reduce.json")
    static_graph, _taken = corpus.lowered(static, static.context())
    assert all(kernel_bindings(kernel_tile(node.op)) == {} for node in static_graph.nodes.values() if isinstance(node.op, CudaOp))


@pytest.mark.parametrize("program", ["root", "under-an-outer-loop"])
def test_a_kernel_that_runs_a_recurrence_re_lowers_from_its_wire_to_itself(program):
    """A state reaches the lifted kernel as an extra port, the buffer of the kernel's own that the lift adds on its
    own. The wire spells only what the body writes, so lowering the wire alone adds that port once, as the kernel's
    own program did, and comes back as the same kernel."""
    from emmy.compiler.context import Context
    from emmy.compiler.ir.loop import LoopOp
    from emmy.compiler.ir.stmt import Body, Write
    from emmy.compiler.pipeline.passes.tile._row import one_step
    from tests.compiler.ir.test_carried_state import _batched_graph, _graph

    ctx = Context.from_target((12, 0))
    [tile] = _relowered((_graph() if program == "root" else _batched_graph()).to_wire(), ctx)
    assert tile.own_buffers and one_step(tile) is not None, "the kernel runs its steps itself and can be launched once a step"
    wire = kernel_wire(tile)
    [node] = (node for node in Graph.from_wire(wire).nodes.values() if isinstance(node.op, LoopOp))
    assert [tensor.name for tensor in node.outputs] == [write.output for write in Body(node.op.body).iter_of_type(Write)]
    [again] = _relowered(wire, ctx)
    assert _identities(again) == _identities(tile)
    assert _stamps(again) == _stamps(tile)
    # A restamp finds the stored kernel again by the same buffers: the ones its body writes.
    from emmy.compiler.pipeline.search.golden.restamp import lift_targets
    from emmy.compiler.wire import wire_writes

    program = _graph() if program == "root" else _batched_graph()
    assert wire_writes(wire) in lift_targets(program, ctx)


@pytest.mark.parametrize("case", ["attention/rmsnorm-qk-sdpa-composed-cut.json", "fused/norm-linear-f16-scalar-reduce.json"])
def test_a_kernels_identity_follows_no_name_of_a_value(case) -> None:
    """What a process lowered before decides how it spells the values of a kernel, so a name that decided the order of
    two operands or two statements of the lifted kernel would give one kernel two identities."""
    for kernel in corpus.load_case(corpus.CASES_DIR / case).document.kernels:
        for prefix in ("a", "z"):

            def renamed(text: str, prefix: str = prefix) -> str:
                values = sorted(set(re.findall(r"\b\w+__c\d+\b", text)), key=lambda name: name[::-1])
                spelled = {name: f"{prefix}{at:03}__c0" for at, name in enumerate(values)}
                return re.sub(r"\b\w+__c\d+\b", lambda name: spelled[name[0]], text)

            nodes = [
                {**node, "attrs": {**node["attrs"], "body": renamed(node["attrs"]["body"])}} if node["op"] == "loop" else node
                for node in kernel.loop_ir["nodes"]
            ]
            assert replace(kernel, loop_ir={**kernel.loop_ir, "nodes": nodes}).exact_identity == kernel.exact_identity
