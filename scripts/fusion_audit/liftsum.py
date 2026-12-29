"""What the keys say of lift.py's bodies.  usage: python liftsum.py LIFT OLDER_TK OUT"""
import collections, concurrent.futures as cf, json, os, re, subprocess, sys, tempfile
R = [json.loads(l) for l in open(sys.argv[1])]; K = [dict(k, program=r["program"]) for r in R for k in r["kernels"]]
print("programs", len(R), "errors", collections.Counter(r["error"][:100] for r in R if "error" in r), "kernels", len(K), "with a body of fusion", sum(k["fused"] is not None for k in K))
def run(job):
    tk, body, buffers = job
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f: f.write(json.dumps(dict(at=0, body=body, buffers=buffers)) + "\n")
    try: return json.loads(subprocess.run([tk, f.name], capture_output=True, text=True, timeout=90).stdout)["key"]
    except Exception as e: return f"refused: {type(e).__name__}"
    finally: os.unlink(f.name)
with cf.ThreadPoolExecutor(28) as p:
    now = list(p.map(run, [(os.environ["TK"], k["body"], k["buffers"]) for k in K]))
    old = list(p.map(run, [(sys.argv[2], k["body"], k["buffers"]) for k in K]))
    fus = list(p.map(run, [(os.environ["TK"], k["fused"], k["fused_buffers"]) if k["fused"] else (os.environ["TK"], "", {}) for k in K]))
short = lambda k: re.sub(r"^refused: (the fingerprint is not told: )?", "", k)[:80] if k.startswith("refused") else "a key"
for n, c in (("lookup's own", [k["key"] for k in K]), ("now", now), ("older", old)): print(n, collections.Counter(map(short, c)).most_common())
print("lifted body against fusion's, today's key", collections.Counter("no fused body" if not k["fused"] else "one" if a == b and len(a) == 32 else "refused" if "refused" in a + b else "two" for k, a, b in zip(K, now, fus)))
for k, a, b, c in zip(K, now, old, fus): k.update(now=a, old=b, of_fused=c)
json.dump(K, open(sys.argv[3], "w"))
