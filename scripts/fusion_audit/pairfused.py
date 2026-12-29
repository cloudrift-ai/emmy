"""The pair of the first question as kernels of their own: what fusion makes of them on this tree."""
import sys
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import Pipeline
from nine import ask, say, fold
def fuse(kernels, inputs, outputs):
    g = Graph()
    for n, s in inputs.items(): g.add_node(InputOp(), [], Tensor(n, s), node_id=n)
    for text, reads, outs in kernels: g.add_node(LoopOp(body=parse_body(text)), reads, outputs=[Tensor(n, s) for n, s in outs], node_id=outs[0][0])
    g.inputs = list(inputs); g.outputs = outputs
    return [str(n.op.body) for n in Pipeline.build(["loop/fusion"]).run(g).nodes.values() if isinstance(n.op, LoopOp)]
for n in (9, 40):
    row = f"for a in 0..{n}:\n  for b in 0..{n}:\n    x = load s[b, a]\n    c <- add(c, x) over b\n  O[a] = c\n"
    tot = f"for a in 0..{n}:\n  y = load q[a]\n  d <- add(d, y) over a\nP[0] = d\n"
    I = dict(s=(n, n), q=(n,)); left, right = fold(n, n); O, P = ("O", (n,)), ("P", (1,))
    G = {"two kernels, the store first": fuse([(row, ["s"], [O]), (tot, ["q"], [P])], I, ["O", "P"]),
         "two kernels, the sum first": fuse([(tot, ["q"], [P]), (row, ["s"], [O])], I, ["O", "P"]),
         "the left one, as one kernel": fuse([(left, ["s", "q"], [O, P])], I, ["O", "P"]),
         "the right one, as one kernel": fuse([(right, ["s", "q"], [O, P])], I, ["O", "P"]),
         "the left one, joined with a reader": fuse([(left, ["s", "q"], [O, P]), (f"for a in 0..{n}:\n  o = load O[a]\n  Z[a] = o\n", ["O"], [("Z", (n,))])], I, ["O", "P", "Z"])}
    K0 = ask([left, right])
    for k, t in G.items():
        K = ask(t); print(n, f"{k:36} kernels {len(t)}  key of the", *["left" if x["key"] == K0[0]["key"] else "right" if x["key"] == K0[1]["key"] else x["key"][:60] for x in K])
        if n == 9: print(*t, sep="\n--\n")
