"""Every stored program lowered afresh, as far as fusion: its kernels ahead of fusion and behind it, with the types of their buffers.
usage: python low.py OUT WORKERS"""
import json, multiprocessing as mp, signal, sys, time
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, document_of
PATH = next(p for p in _RECORDS_DIR.glob("rtx5090*.json") if "candid" not in p.name)
def ty(d): return getattr(d, "name", None) or str(d)
def kernels(g):
    out = []
    for nid, n in g.nodes.items():
        if not isinstance(n.op, LoopOp): continue
        t = {i: ty(g.buffer(i).dtype) for i in n.inputs if g.buffer(i) is not None}
        t.update({o.name if hasattr(o, "name") else nid: ty(o.dtype) for o in n.outputs})
        t.update({b: ty(g.buffer(b).dtype) for b in n.buffer_names()})
        out.append(dict(node=nid, body=str(n.op.body), buffers=t, shapes={b: [str(x) for x in g.buffer(b).shape] for b in [*n.inputs, *n.buffer_names()] if g.buffer(b) is not None}))
    return out
def work(i):
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(600); t = time.time(); r = dict(program=i)
    try:
        g = Pipeline.build(LOOP_PASSES[:-1]).run(document_of(PATH).program(i)); r["ahead"] = kernels(g)
        r["fused"] = kernels(Pipeline.build(["loop/fusion"]).run(g))
    except BaseException as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally: signal.alarm(0)
    r["s"] = time.time() - t; return r
if __name__ == "__main__":
    n = len(document_of(PATH).programs)
    with mp.Pool(int(sys.argv[2]), maxtasksperchild=8) as pool, open(sys.argv[1], "w") as f:
        for r in pool.imap_unordered(work, range(n)): f.write(json.dumps(r) + "\n"); f.flush()
    print("programs", n)
