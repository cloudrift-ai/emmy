"""What the fusion rules share: a region's live buffers and its spliced body."""

from __future__ import annotations

from dataclasses import replace

from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import Load, LoopOp, splice_graph
from emmy.compiler.ir.loop.assembly import over_subroutines
from emmy.compiler.ir.stmt import Body, Call, Statement, Subroutine


def writes_in_place(node: Node) -> bool:
    """Whether an output of ``node`` is stored in another buffer's memory (``Tensor.alias``): a scatter,
    whose unstored cells are the destination's and so have no spelling a reader could inline."""
    return any(tensor.alias is not None for tensor in node.outputs)


def live_outputs_of(graph: Graph, region: set[str]) -> tuple[str, ...]:
    """The region's buffers read outside it or exported by the graph, in topological order."""
    live: list[str] = []
    for nid in graph.topological_order():
        if nid not in region:
            continue
        for buf in graph.nodes[nid].buffer_names():
            if buf in graph.outputs or graph.buffer_users(buf) - region:
                live.append(buf)
    return tuple(live)


def typed(body: Body, types: dict, done: dict[Subroutine, Subroutine] | None = None) -> Body:
    """``body`` with each load of a buffer of ``types`` that says no type saying that one, at any depth and in every
    subroutine it calls."""
    done = {} if done is None else done

    def over(target: Subroutine) -> Subroutine:
        if target not in done:
            inner = typed(target.body, types, done)
            seed = None if target.seed is None else over(target.seed)
            same = inner == target.body and seed is target.seed
            done[target] = target if same else Subroutine(target.name, target.axes, inner, target.result, seed)
        return done[target]

    def visit(stmt: Statement) -> Statement:
        if isinstance(stmt, Load) and stmt.input in types:
            if stmt.dtype not in (None, types[stmt.input]):
                raise ValueError(f"the load of {stmt.input!r} says {stmt.dtype}, and its buffer is {types[stmt.input]}")
            return stmt if stmt.dtype is not None else stmt.replace(dtype=types[stmt.input])
        if isinstance(stmt, Call):
            return over_subroutines(stmt, over)
        return stmt

    return body.map(visit)


def build_merged_region(graph: Graph, region: set[str], live_outputs: tuple[str, ...], *, close: bool = False) -> LoopOp | None:
    """Join one maximal region into a kernel (``assembly.joined``). With ``close`` a recurrence of the region reads
    what the region's other loops store by calls of their values, as a kernel that keeps no buffer between its loops
    must; without, it loads the buffers ``live_outputs`` keeps."""
    order = [nid for nid in graph.topological_order() if nid in region]
    sub = Graph()
    external: list[str] = []
    for nid in order:
        for inp in graph.nodes[nid].inputs:
            producer = graph.producer(inp)
            assert producer is not None
            if producer.id not in region and inp not in external:
                external.append(inp)
    types = {}
    for ext_id in external:
        ext_t = graph.buffer(ext_id)
        assert ext_t is not None
        sub.add_node(InputOp(), [], ext_t, node_id=ext_id)
        types[ext_id] = ext_t.dtype
    for nid in order:
        node = graph.nodes[nid]
        # A load of what the region does not compute says its buffer's type before the region is joined: the kernel
        # is formed once, from the whole computation.
        op = node.op
        if isinstance(op, LoopOp) and (body := typed(op.body, types)) != op.body:
            op = replace(op, body=body)
        sub.add_node(op, list(node.inputs), outputs=node.outputs, node_id=nid)
    sub.outputs = list(live_outputs)

    result = splice_graph(sub, close=close)
    return result[0] if result is not None else None


def wrap_multi_output_fragment(graph: Graph, merged: LoopOp, live_outputs: tuple[str, ...]) -> tuple[Graph, dict[str, str]]:
    """Wrap one merged LoopOp and map every old live buffer to its new port."""
    owner = graph.producer(live_outputs[0])
    assert owner is not None
    node_id = f"merged_{owner.id}"
    new_buffers = (node_id, *(f"{node_id}__out{i}" for i in range(1, len(live_outputs))))
    rename = dict(zip(live_outputs, new_buffers, strict=True))

    tensors: list[Tensor] = []
    for i, (old, new) in enumerate(zip(live_outputs, new_buffers, strict=True)):
        tensor = graph.buffer(old)
        assert tensor is not None
        tensors.append(Tensor(tensor.name if i == 0 else new, tensor.shape, tensor.dtype, alias=tensor.alias))
    merged = merged.rename_buffers(rename)
    # Root insertion may reorder sibling loop nests. Kernel ABI order follows
    # graph liveness, not incidental body order.
    merged = replace(merged, outputs=dict(zip(new_buffers, tensors, strict=True)))
    # A buffer an output is stored over is an edge the body never loads; it stays an input where the graph holds it.
    # A constant the kernel states in its body is no buffer any more, and an output stored over one names it still.
    stored_over = [t.alias for t in tensors if t.alias is not None and graph.buffer(t.alias) is not None]
    inputs = [*merged.inputs, *(alias for alias in stored_over if alias not in merged.inputs)]
    frag = Graph()
    for inp_id in inputs:
        ext_t = graph.buffer(inp_id)
        assert ext_t is not None
        frag.add_node(InputOp(), [], ext_t, node_id=inp_id)
    frag.add_node(merged, inputs, outputs=tensors, node_id=node_id)
    frag.outputs = list(new_buffers)
    return frag, rename


def join(graph: Graph, region: set[str], *, close: bool = False, inputs: tuple[str, ...] = ()) -> tuple[Graph, dict[str, str]] | None:
    """The one join: the fragment that replaces the nodes ``region`` of ``graph`` with one kernel, and the name each
    of the region's live buffers takes in it; ``None`` where the splicer cannot build the kernel. Fusion joins every
    region it decides this way, and a cut joins the pieces one kernel is to store.

    ``inputs`` orders the kernel's inputs where its members do not: the names it reads among them, in that order."""
    live = live_outputs_of(graph, region)
    merged = build_merged_region(graph, region, live, close=close) if live else None
    if merged is None:
        return None
    if inputs:
        merged = replace(merged, inputs={name: merged.inputs[name] for name in inputs if name in merged.inputs})
    return wrap_multi_output_fragment(graph, merged, live)
