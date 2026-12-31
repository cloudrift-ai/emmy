"""Write an operation Loop IR does not hold as its text over the operations it does.

A value of a loop kernel holds a compact set of operations (``ElementwiseImpl.in_loop``). Every other one a model or
another rule writes is a text over those, and this table is the one place the texts are. The rules of this pass run
until none applies, so an operation another rule writes is replaced too.

One rule gives the types. A step inside a text is computed at f32 where the value is a half, and the last step has
the type of the operation, so a composite rounds once, as torch's does. A step over whole numbers or f64 has the
type of the operation, and a comparison gives a truth value.

- ``softplus`` is ``log(1 + exp(x))`` in the form that never raises a large number to the exponential. The tracer
  accepts PyTorch's default parameters alone.
- ``square`` states its type by a copy: Loop IR computes ``x * x`` of f16 values at f32 where no type is stated.
"""

from emmy.compiler.dtype import BOOL, I32
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.expression import Expression, Literal, Var, parse
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.frontend.decomposition._helpers import const_bc, open_fragment, opmath_dtype

PATTERN = [Pattern("root", ElementwiseOp)]

_TEXTS: dict[str, Expression] = {
    name: parse(text)
    for name, text in {
        "sigmoid": "1 / (1 + exp(-x))",
        "silu": "x / (1 + exp(-x))",
        "softplus": "maximum(x, 0) + log(1 + exp(-abs(x)))",
        "gelu": "x * 0.5 * (1 + erf(x * 0.7071067811865475))",
        "gelu_tanh": "x * 0.5 * (1 + tanh((x + x * x * x * 0.044715) * 0.7978845608028654))",
        "relu": "maximum(0, x)",
        "square": "copy(x * x)",
        "reciprocal": "1 / x",
        "ceil": "-floor(-x)",
        "fmod": "x - y * trunc_divide(x, y)",
        "bitwise_not": "-1 - x",
        "greater": "y < x",
        "greater_equal": "y <= x",
        "not_equal": "1 - (x == y)",
        "logical_and": "1 - maximum(x == 0, y == 0)",
        "logical_or": "1 - minimum(x == 0, y == 0)",
    }.items()
}
#: The texts over truth values that differ from the one over numbers.
_TRUTH_TEXTS: dict[str, Expression] = {
    name: parse(text) for name, text in {"bitwise_not": "1 - x", "logical_and": "minimum(x, y)", "logical_or": "maximum(x, y)"}.items()
}


def rewrite(match: Match, root: Node, out: Tensor) -> Graph | None:
    graph = match.graph
    inputs = [graph.nodes[name] for name in root.inputs]
    truth = all(node.output.dtype == BOOL for node in inputs)
    text = (_TRUTH_TEXTS if truth else {}).get(root.op.name) or _TEXTS.get(root.op.name)
    if text is None or (root.op.name == "bitwise_not" and out.dtype.name.startswith(("f", "bf"))):
        raise RuleSkipped(f"{root.op.name} at {out.dtype} has no text")
    frag = open_fragment(graph, inputs)
    inner = opmath_dtype(out.dtype)
    held: dict[str, Node] = {}

    def add(op: str, operands: list[Node], tensor: Tensor) -> Node:
        return frag.nodes[frag.add_node(op=ElementwiseOp(op=op), inputs=operands, output=tensor)]

    def fresh(op: str) -> str:
        return f"{out.name}_{op}{len(frag.nodes)}"

    def operand(node: Expression, dtype) -> Node:
        """``node`` as an operand of a step at ``dtype``."""
        if isinstance(node, Var):
            return held[node.name]
        if isinstance(node, Literal):
            # Arithmetic reads a truth value as a whole number.
            at = I32 if dtype == BOOL else dtype
            return const_bc(frag, name=fresh("c"), value=float(node.value), target_shape=out.shape, dtype=at)
        step = node.operation.name
        return add(step, operands(node, inner), Tensor(fresh(step), out.shape, BOOL if step == "equal" else inner))

    def operands(node: Expression, dtype) -> list[Node]:
        if node.operation.name == "equal":
            dtype = inputs[0].output.dtype
        return [operand(child, dtype) for child in node.operands]

    steps = [node for node in text.subterms() if node.operation is not None]
    for name, node in zip("xy", inputs, strict=False):
        widened = len(steps) > 1 and node.output.dtype != inner == opmath_dtype(node.output.dtype)
        held[name] = add("copy", [node], Tensor(fresh(name), out.shape, inner)) if widened else node
    result = add(text.operation.name, operands(text, out.dtype if len(steps) == 1 else inner), Tensor(out.name, out.shape, out.dtype))
    frag.outputs = [result.id]
    return frag
