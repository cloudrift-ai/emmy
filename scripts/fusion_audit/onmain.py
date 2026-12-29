"""Stored kernels lifted on a tree: the trips each buffer is stored at and each fold runs over, in Loop IR written out against the
tile's own body; and whether a name holds two extents in what the lift reads.  usage: python onmain.py GOLDEN OUT WORKERS [index...]"""
import collections, json, multiprocessing as mp, signal, sys
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Accum, Cond, Loop, Write, parse_body
from emmy.compiler.pipeline.search.dataset.kernel import KernelDef
from emmy.compiler.pipeline.search.golden.repository import document_of
from pathlib import Path
PATH = Path(sys.argv[1]).resolve()
def out_of(op):
    f = getattr(op, "written_out", None)
    if f is not None: return f().body
    from emmy.compiler.ir.stmt import written_out
    return written_out(op.body)
def runs(body):
    """Each store with the trips around it, each fold with its trips; and the extents each loop name holds."""
    st, folds, names = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    def walk(b, n):
        for s in b:
            if isinstance(s, Loop):
                e = s.axis.extent; names[s.axis.name].add(str(e)); walk(s.body, n + ([] if str(e) == "1" else [str(e)]))
                for a in s.body:
                    if isinstance(a, Accum) and s.axis.name in a.axes: folds[a.op.name, str(e)] += 1
            elif isinstance(s, Cond): walk(s.body, n); walk(s.else_body, n)
            elif isinstance(s, Write): st[s.output, "*".join(sorted(n))] += 1
    walk(body, []); return st, folds, {n: sorted(v) for n, v in names.items() if len(v) > 1}
def total(st):
    out = collections.Counter()
    for (o, n), k in st.items():
        p = k
        for x in filter(None, n.split("*")):
            p = p * int(x) if x.isdigit() and p is not None else None
            if p is None: break
        out[o] = None if p is None or out[o] is None else out[o] + p
    return dict(out)
def work(job):
    i, _ = job; signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(400); r = dict(at=i)
    try:
        d = document_of(PATH).kernels[i]; g = d.program({}); r["traced"] = d.traced
        [loop] = [n.op for n in g.nodes.values() if isinstance(n.op, LoopOp)]
        w = out_of(loop); a, af, two = runs(w); tile = d.op(); b, bf, _ = runs(tile.loop_body if getattr(tile, "loop_body", None) is not None else tile.body)
        seen = [l.axis.name for l in w.iter_of_type(Loop)]; r.update(two=two, repeated=len(seen) - len(set(seen)), formed=d.formed, stores=total(a), tile_stores=total(b), folds=sorted(map(str, af.items())), tile_folds=sorted(map(str, bf.items())), written=str(w), tile=str(getattr(tile, "loop_body", None)), axes=[(x.name, str(x.extent)) for x in getattr(tile, "axes", ())], name=d.name)
    except BaseException as e: r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally: signal.alarm(0)
    return r
if __name__ == "__main__":
    doc = document_of(PATH); want = list(map(int, sys.argv[4:])) or range(len(doc.kernels))
    with mp.Pool(int(sys.argv[3])) as p, open(sys.argv[2], "w") as f:
        R = list(p.imap_unordered(work, [(i, None) for i in want], chunksize=4))
        for r in sorted(R, key=lambda r: r["at"]): f.write(json.dumps(r) + "\n")
    print("kernels", len(R), "errors", collections.Counter(r["error"][:80] for r in R if "error" in r)); R = [r for r in R if "error" not in r]
    other = [r["at"] for r in R if {k: v for k, v in r["tile_stores"].items() if k in r["stores"]} != r["stores"]]
    print("a loop name twice in what the lift reads", sum(bool(r["repeated"]) for r in R), "| with two extents", [r["at"] for r in R if r["two"]], "| declared outputs stored at another count", other, "| tile's axis names twice", sum(len({n for n, _ in r["axes"]}) != len(r["axes"]) for r in R), "| not formed", sum(not r["formed"] for r in R))
