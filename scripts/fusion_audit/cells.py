"""The cells of O and P the kernel of the small graph stores, read off its Kernel IR on a tree that keeps a0 a launch coordinate."""
import re
from wrongval import g
from emmy.compiler.context import Context
from emmy.compiler.pipeline import KERNEL_PASSES, Pipeline
for n, m in ((40, 12), (12, 40)):
    out = Pipeline.build(KERNEL_PASSES).run(g(n, m), ctx=Context.from_target((12, 0))); K = [k.op for k in out.nodes.values() if type(k.op).__name__ == "KernelOp"]; b = "\n".join(str(k.body) for k in K)
    for o in "OP": c = {(r, int(c) + i) for r, c, v in re.findall(rf"\b{o}\[(\w+), (\d+)\] = (\(.*?\)|\w+)", b) for i in range(v.count(",") + 1)}; print((n, m), "kernels", len(K), o, "columns stored", len({x[1] for x in c}), "of", n if o == "O" else m, "| row index", {x[0] for x in c}, "| launch", re.findall(r"Tile\(axes=.*", b)[:2], "loops", len(re.findall(r"\bfor ", b)))
