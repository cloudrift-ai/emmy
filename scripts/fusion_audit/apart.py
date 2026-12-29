"""The stored programs lowered as lift.py does, but with every loop fusion wrote under a name of its own ahead of the lift.
usage: python apart.py OUT WORKERS"""
import json, multiprocessing as mp, signal, sys, itertools
from dataclasses import replace
from low import PATH
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Body, Cond, Loop, parse_body
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey, _identity_body, buffer_types
from emmy.compiler.pipeline.search.golden.repository import document_of
def extents(body):
    got = {}
    for l in body.iter_of_type(Loop): got.setdefault(l.axis.name, set()).add(str(l.axis.extent))
    return got
def apart(body):
    met, count = set(body.free), itertools.count()
    def visit(s):
        if isinstance(s, Loop):
            name = s.axis.name
            if name in met:
                fresh = f"{name}_n{next(count)}"
                s = s.rename({name: fresh}) if False else s.replace(axis=replace(s.axis, name=fresh), body=Body(tuple(renamed(t, name, fresh) for t in s.body)))
            met.add(s.axis.name)
            return s.replace(body=Body(tuple(visit(t) for t in s.body)))
        if isinstance(s, Cond): return s.with_bodies(tuple(Body(tuple(visit(t) for t in b)) for b in s.nested()))
        return s
    def renamed(t, a, b): return Body((t,)).__iter__().__next__().rename({a: b})
    return Body(tuple(visit(s) for s in body))
def work(i):
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(300); r = dict(program=i, kernels=[])
    try:
        g = Pipeline.build(LOOP_PASSES).run(document_of(PATH).program(i)); info = {}
        for nid, n in g.nodes.items():
            if isinstance(n.op, LoopOp):
                two = sum(len(v) > 1 for v in extents(n.op.body).values()); new = apart(n.op.body)
                info[nid] = dict(two=two, repeated=str(new) != str(n.op.body)); n.op = replace(n.op, body=new)
        g = Pipeline.build(["tile/lift"]).run(g)
        for nid, n in g.nodes.items():
            b = _identity_body(n.op)
            if b is not None: k = KernelKey.of(n.op); r["kernels"].append(dict(node=nid, body=str(b), buffers={a: str(d) for a, (d, _) in buffer_types(n.op, b).items()}, key=k.key or "refused: " + k.refused, **info.get(nid, {})))
    except BaseException as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally: signal.alarm(0)
    return r
if __name__ == "__main__":
    n = len(document_of(PATH).programs)
    with mp.Pool(int(sys.argv[2]), maxtasksperchild=8) as pool, open(sys.argv[1], "w") as f:
        for r in pool.imap_unordered(work, range(n)): f.write(json.dumps(r) + "\n"); f.flush()
