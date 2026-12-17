"""Decompose LinearOp into transpose(weight) → matmul [→ add(bias)]. A one-dimensional weight is not transposed."""

from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.frontend.ir import LinearOp, TransposeOp
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.pipeline import Match, Pattern
from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import (
    broadcast_to,
    matmul_decompose,
    open_fragment,
)

PATTERN = [Pattern("root", LinearOp)]


def rewrite(match: Match, inp_x: Node, inp_w: Node, inp_b: Node | None, out: Tensor) -> Graph | None:
    graph = match.graph
    exts = [inp_x, inp_w] + ([inp_b] if inp_b else [])
    frag = open_fragment(graph, exts)

    wt = inp_w
    if len(w_shape := inp_w.output.shape) > 1:
        wt = frag.add_node(
            op=TransposeOp(axes=(-2, -1)),
            inputs=[inp_w],
            output=Tensor(f"{out.name}_wt", (w_shape[-1], w_shape[-2]), inp_w.output.dtype),
        )

    matmul_name = f"{out.name}_mm" if inp_b else out.name
    # The declared result dtype is the accumulation/output contract, as for a matmul: an output head's logits are
    # f32 over 16-bit operands.
    mm = matmul_decompose(frag, inp_x, wt, name=matmul_name, dtype=out.dtype.name)

    if inp_b:
        bias_bc = broadcast_to(frag, inp_b, out.shape)
        add_id = frag.add_node(
            op=ElementwiseOp(op="add"),
            inputs=[mm, bias_bc],
            output=Tensor(out.name, out.shape, out.dtype),
        )
        frag.outputs = [add_id]
    else:
        frag.outputs = [mm.id]

    return frag
