"""Keys of texts, under named settings, by the free-trip key's program. Each text alone, with a limit of time."""
import json, os, subprocess, concurrent.futures as cf, tempfile
FPT = os.environ.get("FPT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../fpt/target/release/fpt"))
B = "over=free,plain=1,reuse=1,labels=tied"
SET = {
    "decided": B + ",one=1", "decided+digits": B + ",one=1,digits=1",
    "noshort": B + ",one=1,whole=1", "noshort+digits": B + ",one=1,whole=1,digits=1",
    "decided+cuts": B, "all": B + ",digits=1", "every": "over=every,plain=1,reuse=1,labels=tied",
}
def keys(rows, names, workers=8, limit=12, chunk=8):
    """rows: list of dict(at=int, body, buffers?, shapes?). Gives {(at, setting): key or 'refused: ...'}"""
    def run(job):
        part, s = job
        def ask(p, lim):
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
                for r in p: f.write(json.dumps(dict(at=r["at"], body=r["body"], buffers=r.get("buffers", {}), shapes=r.get("shapes", {}))) + "\n")
            try:
                o = subprocess.run([FPT, f.name, SET[s] + (",shapes=1" if part[0].get("shapes") else ""), *[str(r["at"]) for r in p]], capture_output=True, text=True, timeout=lim).stdout
            except subprocess.TimeoutExpired as e: o = (e.stdout or b"").decode()
            finally: os.unlink(f.name)
            return {(d["at"], s): d.get("key") or "refused: " + d["refused"] for d in map(json.loads, [l for l in o.splitlines() if l.endswith("}")])}
        got = ask(part, limit)
        for r in part:                      # one that stopped the rest is asked alone
            if (r["at"], s) not in got: got.update(ask([r], limit) or {(r["at"], s): "refused: no answer"})
        return got
    jobs = [(rows[i:i + chunk], s) for s in names for i in range(0, len(rows), chunk)]
    out = {}
    with cf.ThreadPoolExecutor(workers) as p:
        for g in p.map(run, jobs): out.update(g)
    return out
def say(a, b): return "refused" if a.startswith("refused") or b.startswith("refused") else "one" if a == b else "two"
