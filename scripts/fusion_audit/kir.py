"""The ordinary graph of wrongval.py taken to Kernel IR for a card: the kernels, their launch grids and their loops."""
from wrongval import g
from emmy.compiler.context import Context
from emmy.compiler.pipeline import KERNEL_PASSES, TILE_PASSES, Pipeline
import inspect
ctx = Context.from_target((12, 0)); 
for name, P in (("tile", TILE_PASSES), ("kernel", KERNEL_PASSES)):
    try:
        out = Pipeline.build(P).run(g(40, 12), ctx=ctx) if "ctx" in inspect.signature(Pipeline.run).parameters else Pipeline.build(P).run(g(40, 12), ctx)
        for nid, n in out.nodes.items():
            if type(n.op).__name__ == "InputOp": continue
            print("==", name, nid, type(n.op).__name__, "outputs", [(o.name, [str(d) for d in o.shape]) for o in n.outputs])
            print("axes", [(a.name, str(a.extent)) for a in getattr(n.op, "axes", ())]) if name == "tile" else print(str(getattr(n.op, "body", n.op))[:2500])
    except Exception as e: print(name, "RAISES", type(e).__name__, str(e)[:300])
import re
b = str([n.op.body for n in out.nodes.values() if type(n.op).__name__ == "KernelOp"][0]); C = lambda o: sorted({(int(r), int(c) + i) for r, c, v in re.findall(o + r"\[(\d+), (\d+)\] = (\(.*?\)|\w+)", b) for i in range(v.count(",") + 1)})
for o, n in (("O", 320), ("P", 96)): c = C(o); print("CELLS", o, "stored", len(c), "of", n, "last column", max(x[1] for x in c))
print("loops left", re.findall(r"for .*", b)[:4])
