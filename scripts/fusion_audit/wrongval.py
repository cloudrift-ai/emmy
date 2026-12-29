"""The two nests of extents.py compiled for the CPU and run, against numpy: how many cells of each output are right."""
import numpy as np, traceback
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.tensor.ir import ElementwiseOp
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.backend.cpu import CpuBackend
def g(n, m):
    g = Graph()
    for k, s in dict(X=(8, n), Y=(8, m), H=(8, 1)).items(): g.add_node(InputOp(), [], Tensor(k, s), node_id=k)
    g.add_node(ElementwiseOp("silu"), ["H"], Tensor("S", (8, 1)), node_id="S")
    g.add_node(ElementwiseOp("multiply"), ["X", "S"], Tensor("O", (8, n)), node_id="O")
    g.add_node(ElementwiseOp("multiply"), ["Y", "S"], Tensor("P", (8, m)), node_id="P")
    g.inputs, g.outputs = ["X", "Y", "H"], ["O", "P"]; return g
def run(b, graph, feed):
    c = b.compile(graph) if hasattr(b, "compile") else None
    return b.run(c, input_data=feed)[0].outputs
if __name__ == "__main__":
  for n, m in ((40, 12), (12, 40), (40, 40)):
      rng = np.random.default_rng(0); feed = {k: rng.standard_normal(s).astype("f4") for k, s in dict(X=(8, n), Y=(8, m), H=(8, 1)).items()}
      s = feed["H"] / (1 + np.exp(-feed["H"])); want = dict(O=feed["X"] * s, P=feed["Y"] * s)
      try:
          out = run(CpuBackend(), g(n, m), feed)
          for k, w in want.items():
              o = np.asarray(out[k]).reshape(w.shape); print((n, m), k, "right cells", int(np.isclose(o, w, atol=1e-5).sum()), "of", w.size)
      except Exception as e: print((n, m), "RAISES", type(e).__name__, str(e)[:300]); traceback.print_exc(limit=-3)
