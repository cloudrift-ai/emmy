"""What the lift itself is handed: each loop name that holds two extents in a body `lift_body` takes, counted with the axes around it.
The fault needs exactly this. usage: python entry.py GOLDEN OUT WORKERS [index...]"""
import collections, json, multiprocessing as mp, signal, sys
from pathlib import Path
import emmy.compiler.pipeline.passes.tile._fromloop as F
from emmy.compiler.ir.stmt import Body, Loop
from emmy.compiler.pipeline.search.golden.repository import document_of
PATH = Path(sys.argv[1]).resolve(); seen = []; real = F.lift_body; deep = [0]
def spy(body, axes=(), levels=()):
    if not deep[0]:
        e = collections.defaultdict(set)
        for a in axes: e[a.name].add(str(a.extent))
        n = 0
        for l in Body.coerce(body).iter_of_type(Loop): e[l.axis.name].add(str(l.axis.extent)); n += 1
        seen.append((n, {k: sorted(v) for k, v in e.items() if len(v) > 1}))
    deep[0] += 1
    try: return real(body, axes, levels)
    finally: deep[0] -= 1
for name, m in list(sys.modules.items()):
    if name.startswith("emmy") and getattr(m, "lift_body", None) is real: m.lift_body = spy
def work(i):
    seen.clear(); deep[0] = 0; signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(400)
    try:
        d = document_of(PATH).kernels[i]; op = d.op(); seen or F.lift_loop_op(op); return dict(at=i, calls=len(seen), loops=sum(n for n, _ in seen), two=[t for _, t in seen if t])
    except BaseException as e: return dict(at=i, error=f"{type(e).__name__}: {str(e)[:150]}", calls=len(seen), two=[t for _, t in seen if t])
    finally: signal.alarm(0)
if __name__ == "__main__":
    want = list(map(int, sys.argv[4:])) or range(len(document_of(PATH).kernels))
    with mp.Pool(int(sys.argv[3])) as p: R = sorted(p.imap_unordered(work, want, chunksize=4), key=lambda r: r["at"])
    Path(sys.argv[2]).write_text("".join(json.dumps(r) + "\n" for r in R)); ok = [r for r in R if "error" not in r]; hit = [r for r in ok if r["two"]]
    bad = [r for r in R if "error" in r]; print("lift raised", len(bad), "of them the lift saw", sum(bool(r["calls"]) for r in bad), "with two extents", sum(bool(r["two"]) for r in bad))
    print("kernels", len(R), "errors", [(r["at"], r["error"]) for r in R if "error" in r][:5], "| lift never seen", sum(not r["calls"] for r in ok), "| one name, two extents at the lift", len(hit), [r["at"] for r in hit][:40], str(hit[0]["two"])[:200] if hit else "")
