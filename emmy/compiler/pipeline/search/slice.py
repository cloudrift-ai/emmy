"""Single-kernel structural slice: isolate one finalized kernel node into a
standalone graph.

Used by:

- the **dump** sink writes one ``<kname>.json`` reproducer per kernel
  (``CompilerDump._dump_kernel_subgraphs``),
- the greedy pick (``policy/greedy``) names the kernel a layout fork's folded arm leaves, and
- a bench or a tune of one kernel of a program runs it alone, on the values :func:`producers_graph` computes.

The slice keeps the root kernel node plus its transitive ``ConstantOp`` /
``InputOp`` producers (so scalar-constant inlining and load-op replay behave
identically), declares every retained ``InputOp`` as an external boundary, and
replaces every *compute* ancestor — another kernel feeding this one — with a
synthetic ``InputOp`` boundary, so the result is standalone.
The root op is shared **by reference**: its body (and therefore
:meth:`~emmy.compiler.ir.base.Op.identity_key`) is byte-for-byte the full-graph op's, which is what lets
inner-tuned ``perf`` rows transfer back to the assembled graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph, Node


@dataclass(frozen=True)
class KernelAlone:
    """One kernel of a program as a program of its own (``program``, :func:`single_node_graph`), and the programs that
    compute what it reads, in the order they run (``ahead``, :func:`producers_graph`)."""

    program: Graph
    ahead: tuple[Graph, ...] = ()

    @classmethod
    def of(cls, graph: Graph, node_id: str, ahead: tuple[Graph, ...] = ()) -> KernelAlone:
        """The kernel ``node_id`` of ``graph``, itself a program that reads what ``ahead`` computes."""
        producers = producers_graph(graph, node_id)
        return cls(single_node_graph(graph, node_id), ahead if producers is None else (*ahead, producers))


def _kernel_compute_types() -> tuple[type, ...]:
    from emmy.compiler.ir.cuda.ir import CudaOp  # noqa: PLC0415
    from emmy.compiler.ir.kernel.ir import KernelOp  # noqa: PLC0415
    from emmy.compiler.ir.loop import LoopOp  # noqa: PLC0415

    return (LoopOp, KernelOp, CudaOp)


def collect_kernel_ancestors(graph: Graph, root_id: str, compute_types: tuple[type, ...]) -> tuple[set[str], set[str]]:
    """Collect ``root_id`` + its transitive Loop / leaf ancestors.
    Compute-op ancestors (another kernel feeding this one) are
    returned in the ``synthetic`` set — they become synthetic ``InputOp``
    boundaries in the slice and their own producers are NOT walked."""
    from emmy.compiler.ir.base import ConstantOp, InputOp  # noqa: PLC0415

    keep: set[str] = {root_id}
    synthetic: set[str] = set()
    stack = list(graph.nodes[root_id].inputs)
    while stack:
        cur = stack.pop()
        # ``cur`` is a buffer name — canonicalize to its producing node id
        # (identity for primary outputs) so ``keep`` stays node-granular.
        node = graph.producer(cur)
        cur = node.id if node is not None else cur
        if cur in keep:
            continue
        keep.add(cur)
        if node is None:
            continue
        if isinstance(node.op, compute_types):
            synthetic.add(cur)
            continue
        if isinstance(node.op, (ConstantOp, InputOp)):
            stack.extend(node.inputs)
            continue
        # Cast/layout sentinels can deliberately survive between LoopOps (for
        # example a compact AWQ integer decode followed by a value cast). Loop
        # wire format intentionally carries only LoopOp compute, so such a
        # node becomes a synthetic boundary just like an upstream kernel.
        # Retaining it without marking it synthetic leaves its own input
        # unbound and produces an invalid slice.
        synthetic.add(cur)
    return keep, synthetic


def topo_order(graph: Graph, keep: set[str]) -> list[str]:
    """Topo-sorted node ids restricted to ``keep`` (producers first)."""
    return [nid for nid in graph.topological_order() if nid in keep]


def _given(graph: Graph, node: Node) -> tuple[str, ...]:
    """The first buffer of ``node``, and the others that ``graph`` takes: read by a node, or an output. A buffer nobody
    takes is the kernel's own, a port that keeps the states it runs. It is no data of a program: a schedule lays it out
    as it likes, with the last two states alone, in shared memory or in registers."""
    first, *rest = node.buffer_names()
    return (first, *(name for name in rest if name in graph.outputs or graph.buffer_users(name)))


def single_node_graph(graph: Graph, node_id: str) -> Graph:
    """Slice ``graph`` to the single kernel node ``node_id`` plus its
    leaf-op closure, with every compute-op input turned into a synthetic
    ``InputOp``. Returns a standalone :class:`Graph` whose sole output is
    ``node_id`` and whose ``inputs`` list every retained or synthetic
    ``InputOp`` boundary — sized identically to the full graph (partition
    enumeration depends on the producers' extents)."""
    from emmy.compiler.graph import Graph as _Graph  # noqa: PLC0415
    from emmy.compiler.ir.base import InputOp  # noqa: PLC0415

    keep, synthetic = collect_kernel_ancestors(graph, node_id, _kernel_compute_types())
    sub = _Graph()
    for kid in topo_order(graph, keep):
        src = graph.nodes[kid]
        if kid in synthetic:
            # A synthetic boundary mirrors every buffer the producer gives away, so a
            # consumer edge naming a non-primary buffer still resolves in-slice,
            # and each becomes a slice input (fed bench data by name).
            given = _given(graph, src)
            sub.add_node(InputOp(), [], outputs=(src.output, *(t for t in src.outputs[1:] if t.name in given)), node_id=src.id)
            sub.inputs.extend(given)
        else:
            sub.add_node(src.op, list(src.inputs), outputs=src.outputs, node_id=src.id)
            if isinstance(src.op, InputOp):
                sub.inputs.extend(src.buffer_names())
    # Every buffer the sliced node gives away is a slice output (a non-primary buffer
    # with no in-slice consumer must plan as an output, not dead scratch).
    sub.outputs.extend(_given(graph, graph.nodes[node_id]))
    # A paged buffer the slice reads stays paged: the paging decides which schedules the kernel can take.
    names = {getattr(node.op, "name", None) for node in sub.nodes.values()}
    if paged := tuple(e for e in graph.hints.get("cuda.paged_buffers", ()) if sub.buffer(e[0]) is not None or e[0] in names):
        sub.hints.set("cuda.paged_buffers", paged)
    return sub


def producers_graph(graph: Graph, node_id: str) -> Graph | None:
    """The kernels ahead of ``node_id`` as a program of their own: ``graph``'s inputs in, every buffer out that
    :func:`single_node_graph` of ``node_id`` reads from another kernel. A bench of the kernel alone reads what this
    program computes, so it runs on values its own program can give it. ``None`` where no kernel is ahead."""
    from emmy.compiler.graph import Graph as _Graph  # noqa: PLC0415
    from emmy.compiler.ir.base import InputOp  # noqa: PLC0415

    _, read = collect_kernel_ancestors(graph, node_id, _kernel_compute_types())
    if not read:
        return None
    keep: set[str] = set()
    stack = list(read)
    while stack:
        node = graph.producer(stack.pop())
        if node is not None and node.id not in keep:
            keep.add(node.id)
            stack.extend(node.inputs)
    sub = _Graph()
    for kid in topo_order(graph, keep):
        src = graph.nodes[kid]
        sub.add_node(src.op, list(src.inputs), outputs=src.outputs, node_id=src.id)
        if isinstance(src.op, InputOp):
            sub.inputs.extend(src.buffer_names())
        if kid in read:
            sub.outputs.extend(_given(graph, src))
    # A kernel further ahead may also store values for kernels that are not here. A program holds no buffer that nobody
    # takes, so they go out too.
    taken = {name for node in sub.nodes.values() for name in node.inputs}.union(sub.inputs, sub.outputs)
    sub.outputs.extend(name for kid in sub.nodes for name in _given(graph, graph.nodes[kid]) if name not in taken)
    return sub
