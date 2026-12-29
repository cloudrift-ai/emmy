"""The text each spelling of the form cases becomes in this tree: read as one body, or fused from its kernels.
usage: python formtexts.py CASES OUT WORKERS   (run with the tree on the path)"""
import json, multiprocessing as mp, re, signal, sys, time
from pathlib import Path
CASES, OUT, W = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
HEAD = re.compile(r"# (?P<levels>body, kernels|body|kernels|form)(?: xfail: (?P<why>.+))?")

def sections(path):
    out = []
    for chunk in re.split(r"^(?=# (?:body|kernels|form)\b)", path.read_text(), flags=re.MULTILINE)[1:]:
        header, _, text = chunk.partition("\n"); m = HEAD.fullmatch(header)
        out.append((m["levels"].split(", "), text.rstrip("\n"), m["why"]))
    return out

def work(job):
    name, level, given = job
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(60)
    t = time.time()
    try:
        from tests.compiler.helpers import afresh
        if level == "kernels":
            from tests.compiler.forms.test_forms import fused
            got = fused(given)
        else: got = str(afresh(given))
        return dict(id=name, level=level, given=given, out=got, s=time.time() - t)
    except BaseException as e: return dict(id=name, level=level, given=given, error=f"{type(e).__name__}: {str(e)[:200]}", s=time.time() - t)
    finally: signal.alarm(0)

if __name__ == "__main__":
    jobs = []
    for p in sorted(CASES.glob("*.loop")):
        for n, (levels, text, why) in enumerate(sections(p), 1):
            for lv in levels: jobs.append((f"{p.stem}/{lv}-{n}" if lv != "form" else f"{p.stem}/form", lv, text))
    with mp.Pool(W, maxtasksperchild=20) as pool, open(OUT, "w") as f:
        for r in pool.imap_unordered(work, jobs, chunksize=4): f.write(json.dumps(r) + "\n")
    print(len(jobs), "spellings")
