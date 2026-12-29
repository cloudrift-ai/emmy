"""Respellings: per kind and way, one nest or not (as given; read in digits) and one key or not.
usage: python resp.py R.jsonl NEW.jsonl OLD.jsonl OUT SETTINGS(comma)"""
import collections, json, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from nestsig import sig, first
from keys import FPT, keys, say
R, NEW, OLD, OUT = sys.argv[1:5]; names = sys.argv[5].split("+and+")
rs = [json.loads(l) for l in open(R)]
way = {"given": None}
for w, p in (("new", NEW), ("old", OLD)): way[w] = {r["text"]: r for r in map(json.loads, open(p))}
texts, at = [], {}
def put(t):
    if t not in at: at[t] = len(texts); texts.append(t)
    return at[t]
for r in rs:
    for w, m in way.items():
        for side in ("base", "resp"):
            t = r[side] if m is None else m.get(r[side], {}).get("out")
            r[f"{w}_{side}"] = None if t is None else put(t)
def run(part):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for i in part: f.write(json.dumps(dict(at=i, body=texts[i])) + "\n")
    out = {}
    for l in subprocess.run([FPT, "digits", f.name], capture_output=True, text=True).stdout.splitlines(): d = json.loads(l); out[d["at"]] = d.get("digits")
    def s(t):
        try: return sig(t)
        except Exception as e: return ("unread", str(e)[:60])
    return {i: (s(texts[i]), s(out[i]) if out.get(i) else ("unread", "no digits")) for i in part}
sigs = {}
with ProcessPoolExecutor(20) as p:
    for g in p.map(run, [range(i, min(i + 100, len(texts))) for i in range(0, len(texts), 100)]): sigs.update(g)
K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], names, workers=23, chunk=8)
tab = collections.defaultdict(collections.Counter)
for r in rs:
    for w in way:
        a, b = r[w + "_base"], r[w + "_resp"]
        if a is None or b is None: r[w] = dict(built=False); tab[r["kind"], w]["not built"] += 1; continue
        one = [sigs[a][j] == sigs[b][j] and len(sigs[a][j]) == 3 for j in (0, 1)]
        r[w] = dict(built=True, text=a == b, nest=one[0], digits=one[1], first=first(sigs[a][1], sigs[b][1]) if len(sigs[a][1]) == 3 == len(sigs[b][1]) else "unread", keys={k: say(K[a, k], K[b, k]) for k in names}, why={k: (K[a, k] if K[a, k].startswith("ref") else K[b, k])[:90] for k in names if say(K[a, k], K[b, k]) == "refused"})
        c = tab[r["kind"], w]; c["n"] += 1; c["text"] += a == b; c["nest"] += one[0]; c["digits"] += one[1]
        for k in names: c[k, r[w]["keys"][k]] += 1
json.dump(dict(rows=rs, texts=texts, keys={k: [K[i, k] for i in range(len(texts))] for k in names}), open(OUT, "w"))
print(f"{'kind':44}{'way':6}{'n':>6}{'text':>6}{'nest':>6}{'digit':>6}  " + "  ".join(f"{k:>16}" for k in names) + "   (one/two/refused)")
for (kind, w), c in sorted(tab.items()):
    print(f"{kind:44}{w:6}{c['n']:6}{c['text']:6}{c['nest']:6}{c['digits']:6}  " + "  ".join(f"{c[k,'one']:>6}/{c[k,'two']:>4}/{c[k,'refused']:>4}" for k in names), f" not built {c['not built']}" if c["not built"] else "")
