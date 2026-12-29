"""Asks the tip's key of every kernel of low.py's output, ahead of fusion and behind it.  usage: python refuse.py LOW OUT WORKERS"""
import collections, concurrent.futures as cf, json, os, re, subprocess, sys, tempfile
TK = os.environ["TK"]; rows = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    for w in ("ahead", "fused"):
        for k in r.get(w, []): rows.append(dict(k, at=f"{r['program']}/{w}/{k['node']}", program=r["program"], where=w))
def run(r):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f: f.write(json.dumps(dict(at=r["at"], body=r["body"], buffers=r["buffers"])) + "\n")
    try: o = json.loads(subprocess.run([TK, f.name], capture_output=True, text=True, timeout=120).stdout.splitlines()[-1])
    except Exception as e: o = dict(key=f"refused: {type(e).__name__}", s=120)
    os.unlink(f.name); return dict(r, key=o["key"], s=o["s"])
with cf.ThreadPoolExecutor(int(sys.argv[3])) as p: out = list(p.map(run, rows))
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in out))
short = lambda k: re.sub(r"^refused: (the fingerprint is not told: )?", "", k)[:90] if k.startswith("refused") else "a key"
for w in ("ahead", "fused"):
    n = collections.Counter(short(r["key"]) for r in out if r["where"] == w); t = len({r["body"] for r in out if r["where"] == w}); print(w, sum(n.values()), "texts", t)
    for k, v in n.most_common(): print("   ", v, k, "| texts", len({r["body"] for r in out if r["where"] == w and short(r["key"]) == k}))
