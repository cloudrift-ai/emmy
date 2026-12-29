"""Which stored kernels change identity on this tree when the prototype's `loops_apart` (ca619ed73) names the loops ahead of the lift.
usage: python renamed.py GOLDEN OUT WORKERS AFTER_TREE [index...]"""
import ast, itertools, json, multiprocessing as mp, signal, sys
from collections.abc import Collection
from pathlib import Path
import emmy.compiler.pipeline.passes.tile._fromloop as F
from emmy.compiler.dim import Dim
from emmy.compiler.ir.stmt import Body, Loop, Statement
from emmy.compiler.pipeline.search.dataset.kernel import KernelDef
from emmy.compiler.pipeline.search.golden.repository import document_of
PATH = Path(sys.argv[1]).resolve(); src = (Path(sys.argv[4]) / "emmy/compiler/ir/loop/assembly.py").read_text()
exec(next(ast.get_source_segment(src, n) for n in ast.parse(src).body if getattr(n, "name", "") == "loops_apart"))
real = F.stores_beside_folds; hits = [0]
def apart(body):
    b = real(body); c = loops_apart(b); hits[0] += str(b) != str(c); return c
def tile(i, k):
    op = k.op(); op = op if type(op).__name__ == "TileOp" else F.lift_loop_op(op)
    return str(getattr(op, "loop_body", op))
def work(i):
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(800)
    try:
        out = []
        for f in (real, apart):
            F.stores_beside_folds = f; hits[0] = 0; k = document_of(PATH).kernels[i]
            k = KernelDef(**{n: getattr(k, n) for n in k.__dataclass_fields__ if n in KernelDef.__dataclass_fields__}) if type(k) is KernelDef else k.__class__(**{n: getattr(k, n) for n, f_ in k.__dataclass_fields__.items() if f_.init})
            out.append(tile(i, k))
        return dict(at=i, renamed=hits[0], same=out[0] == out[1])
    except BaseException as e: return dict(at=i, error=f"{type(e).__name__}: {str(e)[:150]}")
    finally: signal.alarm(0); F.stores_beside_folds = real
if __name__ == "__main__":
    want = list(map(int, sys.argv[5:])) or range(len(document_of(PATH).kernels))
    with mp.Pool(int(sys.argv[3])) as p: R = sorted(p.imap_unordered(work, want, chunksize=4), key=lambda r: r["at"])
    Path(sys.argv[2]).write_text("".join(json.dumps(r) + "\n" for r in R)); ok = [r for r in R if "error" not in r]
    print("kernels", len(R), "errors", [(r["at"], r["error"]) for r in R if "error" in r][:4], "| a loop took a new name", sum(bool(r["renamed"]) for r in ok), "| lifted kernel's text changes", [r["at"] for r in ok if not r["same"]][:40])
