"""Two nests side by side whose loops have one name and two extents: the tile the lift makes, and the kernel lowered from it.
usage: python extents.py"""
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import KERNEL_PASSES, TILE_PASSES, Pipeline
def graph(kernels, inputs):
    g = Graph()
    for n, s in inputs.items(): g.add_node(InputOp(), [], Tensor(n, s), node_id=n)
    for text, reads, outs in kernels: g.add_node(LoopOp(body=parse_body(text)), reads, outputs=[Tensor(n, s) for n, s in outs], node_id=outs[0][0])
    g.inputs = list(inputs); g.outputs = [n for _, _, o in kernels for n, _ in o]; return g
def nest(o, x, n, v): return f"for a0 in 0..8:\n  for {v} in 0..{n}:\n    x = load {x}[a0, {v}]\n    h = load H[a0]\n    y = x * h\n    {o}[a0, {v}] = y\n"
CASES = {
 "one name, 40 then 12": (nest("O", "X", 40, "a2") + nest("P", "Y", 12, "a2"), 40, 12),
 "one name, 12 then 40": (nest("O", "X", 12, "a2") + nest("P", "Y", 40, "a2"), 12, 40),
 "two names": (nest("O", "X", 40, "a2") + nest("P", "Y", 12, "b2"), 40, 12)}
def show(name, g):
    print("=====", name)
    try:
        t = Pipeline.build(["tile/lift"]).run(g.copy())
        for n in t.nodes.values():
            b = getattr(n.op, "loop_body", None)
            if b is not None: print("axes", [(a.name, str(a.extent)) for a in n.op.axes]); print(b)
    except Exception as e: print("lift RAISES", type(e).__name__, str(e)[:300])
if __name__ == "__main__":
    for k, (text, n, m) in CASES.items():
        show(k + ", one kernel", graph([(text, ["X", "Y", "H"], [("O", (8, n)), ("P", (8, m))])], dict(X=(8, n), Y=(8, m), H=(8,))))
    g = graph([(nest("O", "X", 40, "a2"), ["X", "H"], [("O", (8, 40))]), (nest("P", "Y", 12, "a2"), ["Y", "H"], [("P", (8, 12))])], dict(X=(8, 40), Y=(8, 12), H=(8,)))
    f = Pipeline.build(["loop/fusion"]).run(g)
    print("===== two kernels, fused:"); [print(n.op.body) for n in f.nodes.values() if isinstance(n.op, LoopOp)]; show("two kernels, fused and lifted", f)
