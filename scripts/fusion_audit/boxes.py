"""Lifted bodies against fusion's: the trips each buffer is stored at, and the key once loops of one trip that nothing reads are dropped.
usage: python boxes.py LIFTED OUT"""
import collections, json, os, subprocess, sys, tempfile, concurrent.futures as cf
from emmy.compiler.ir.stmt import Body, Cond, Loop, Write, parse_body
K = json.load(open(sys.argv[1]))
def trips(text):
    out = collections.Counter()
    def walk(b, n):
        for s in b:
            if isinstance(s, Loop):
                e = s.axis.extent; walk(s.body, n * e.as_static() if n is not None and s.range is None and e.is_static else None)
            elif isinstance(s, Cond): walk(s.body, n); walk(s.else_body, n)
            elif isinstance(s, Write): out[s.output] += n if n is not None else 10**12 + 1
    walk(parse_body(text), 1); return dict(out)
def unit(text):
    def drop(s):
        if isinstance(s, Loop) and s.range is None and s.axis.extent.is_static and s.axis.extent.as_static() == 1 and s.axis.name not in Body(tuple(s.body)).free: return tuple(x for c in s.body for x in one(c))
        return (s.replace(body=Body(tuple(x for c in s.body for x in one(c)))),) if isinstance(s, Loop) else (s,)
    def one(s): return drop(s)
    return str(Body(tuple(x for s in parse_body(text) for x in one(s))))
def ask(body, buffers):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f: f.write(json.dumps(dict(at=0, body=body, buffers=buffers)) + "\n")
    try: return json.loads(subprocess.run([os.environ["TK"], f.name], capture_output=True, text=True, timeout=60).stdout)["key"]
    except Exception as e: return f"refused: {type(e).__name__}"
    finally: os.unlink(f.name)
def work(k):
    k["trips"], k["trips_fused"] = trips(k["body"]), trips(k["fused"]); k["same_trips"] = k["trips"] == k["trips_fused"]
    k["no_unit"] = ask(unit(k["body"]), k["buffers"]); return k
with cf.ThreadPoolExecutor(28) as p: K = list(p.map(work, K))
def cat(k):
    a = k["now"]; return "stored twice" if "twice" in a else "no digits" if "no digits" in a else "loads a stored cell" if "loads" in a else "one key" if a == k["of_fused"] else "another key"
n = collections.Counter((cat(k), "same trips" if k["same_trips"] else "OTHER TRIPS", "unit loops out: " + ("fusion's key" if k["no_unit"] == k["of_fused"] else "refused" if "refused" in k["no_unit"] else "another key")) for k in K)
for c, m in sorted(n.items()): print(m, *c, sep=" | ")
json.dump(K, open(sys.argv[2], "w"))
