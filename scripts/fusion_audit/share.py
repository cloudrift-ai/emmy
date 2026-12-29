"""Which stored or fresh kernels have a key that follows how their loops are shared: each fold of a loop that does more
is given a loop of its own, and the two keys are compared.  usage: python share.py KERNELS.jsonl OUT  (KERNELS: at, body, buffers)"""
import json, os, subprocess, sys, collections
from emmy.compiler.ir.stmt import Accum, Body, Cond, Loop, Write, parse_body
TK = os.environ["TK"]
def split(body, seen):
    """Each fold a loop makes beside other work, in a copy of that loop that holds only what it reads. A fold the loop
    itself reads stays."""
    out = []
    for s in body:
        if isinstance(s, Cond): out.append(s); continue
        if not isinstance(s, Loop): out.append(s); continue
        s = s.replace(body=Body(tuple(split(s.body, seen)))); name = s.axis.name
        own = [t for t in s.body if isinstance(t, Accum) and name in t.axes]
        if any(isinstance(t, Accum) and name in t.axes for t in s.body.iter() if t not in own): out.append(s); continue
        rest = [t for t in s.body if t not in own]
        if not own or (len(own) == 1 and not Body(tuple(rest)).writes) : out.append(s); continue
        if any(a.name in Body(tuple(t for t in s.body if t is not a)).free for a in own): out.append(s); seen["a loop that reads its fold"] += 1; continue
        seen["split"] += 1; ren = lambda b, k: b
        for k, a in enumerate(own):
            keep, need = [a], set(Body((a,)).free)
            for t in reversed(rest):
                d = set(Body((t,)).defined)
                if d & need and not (isinstance(t, Loop) and False):
                    keep.insert(0, t); need |= set(Body((t,)).free)
            b = Body(tuple(keep)).map(lambda t: () if isinstance(t, Write) else t)
            names = {n: f"{n}_f{k}_{len(out)}" for n in (*b.defined, *b.axis_names) if n != a.name}
            new = s.replace(body=b); out.append(Body((new,)).__iter__().__next__().rename({**names, name: f"{name}_f{k}_{len(out)}"}))
        if Body(tuple(rest)).writes: out.append(s.replace(body=Body(tuple(rest))))
    return out
def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]; seen = collections.Counter(); ask = []
    for r in rows:
        try:
            b = parse_body(r["body"]); n = seen["split"]; new = Body(tuple(split(b, seen)))
            if seen["split"] > n: ask += [dict(at=f"{r['at']}/a", body=r["body"], buffers=r.get("buffers", {})), dict(at=f"{r['at']}/b", body=str(new), buffers=r.get("buffers", {}))]
        except Exception as e: seen[f"{type(e).__name__}: {str(e)[:80]}"] += 1
    p = sys.argv[2] + ".in"; open(p, "w").write("".join(json.dumps(a) + "\n" for a in ask))
    def run(a):
        q = f"{p}.{a['at'].replace('/', '_')}"; open(q, "w").write(json.dumps(a) + "\n"); got = dict(at=a["at"])
        for w, extra in (("key", []), ("every", ["every"])):
            try: got[w] = json.loads(subprocess.run([TK, q, *extra], capture_output=True, text=True, timeout=40).stdout)[w]
            except Exception as e: got[w] = f"refused: {type(e).__name__}"
        os.unlink(q); return got
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(24) as pool: got = {d["at"]: d for d in pool.map(run, ask)}
    texts = {a["at"]: a["body"] for a in ask}; n = collections.Counter(); out = []
    say = lambda a, b: "refused" if "refused" in (a[:7], b[:7]) else "one" if a == b else "two"
    for a in [k[:-2] for k in got if k.endswith("/a")]:
        x, y = got[a + "/a"], got[a + "/b"]; v = (say(x["key"], y["key"]), say(x["every"], y["every"])); n[v] += 1
        out.append(dict(at=a, free=v[0], every=v[1], was=texts[a + "/a"], now=texts[a + "/b"], why=[x["key"], y["key"]]))
    json.dump(out, open(sys.argv[2], "w")); print("kernels", len(rows), dict(seen)); print("free / every", dict(n))
if __name__ == "__main__": main()
