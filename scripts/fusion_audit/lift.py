"""Every stored program lowered afresh as far as the Tile lift: the body fusion wrote, the body the lookup keys, and its key.
usage: python lift.py OUT WORKERS"""
import json, multiprocessing as mp, signal, sys, time
from low import PATH, kernels
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey, _identity_body
from emmy.compiler.pipeline.search.golden.repository import document_of
from emmy.compiler.ir.stmt import written_out
from emmy.compiler.pipeline.search.dataset.kernel import buffer_types
def work(i):
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(500); t = time.time(); r = dict(program=i, kernels=[])
    try:
        g = Pipeline.build(LOOP_PASSES).run(document_of(PATH).program(i)); was = {k["node"]: k for k in kernels(g)}
        g = Pipeline.build(["tile/lift"]).run(g)
        for nid, n in g.nodes.items():
            b = _identity_body(n.op)
            if b is None: continue
            k = KernelKey.of(n.op); w = was.get(nid)
            r["kernels"].append(dict(node=nid, op=type(n.op).__name__, body=str(b), buffers={a: str(d) for a, (d, _) in buffer_types(n.op, b).items()}, key=k.key or "refused: " + k.refused, fused=w and w["body"], fused_buffers=w and w["buffers"]))
    except BaseException as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally: signal.alarm(0)
    r["s"] = time.time() - t; return r
if __name__ == "__main__":
    from emmy.compiler.pipeline.search.golden.repository import document_of as d
    n = len(d(PATH).programs)
    with mp.Pool(int(sys.argv[2]), maxtasksperchild=8) as pool, open(sys.argv[1], "w") as f:
        for r in pool.imap_unordered(work, range(n)): f.write(json.dumps(r) + "\n"); f.flush()
    print("programs", n)
