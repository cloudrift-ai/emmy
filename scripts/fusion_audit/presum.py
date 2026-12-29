"""One kernel respelled ahead of fusion: does its region still join, into kernels of the same keys? python presum.py NAME=FILE..."""
import collections, json, sys
from keys import keys
s = "decided+digits"; texts, at = [], {}
def put(t):
    if t not in at: at[t] = len(texts); texts.append(t)
    return at[t]
rows = []; only = None
data = {a.split("=")[0]: {r["program"]: r for r in map(json.loads, open(a.split("=")[1]))} for a in sys.argv[1:]}
both = set.intersection(*(set(p for p, r in d.items() if "base" in r) for d in data.values()))
print("programs in both", len(both), {n: len(d) for n, d in data.items()}, {n: [p for p, r in d.items() if "error" in r] for n, d in data.items()})
for n, d in data.items():
    for p in sorted(both):
        r = d[p]
        if any(k.count("\n") > 300 for k in r["base"]): continue
        base = [put(k) for k in r["base"]]
        for x in r["runs"]: rows.append((n, p, x, base, [put(k) for k in x["kernels"]] if "kernels" in x else None))
K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], [s], workers=40); c = collections.Counter(); ex = {}
for n, p, x, a, b in rows:
    if b is None: v = "raises"
    else:
        ka, kb = sorted(K[i, s] for i in a), sorted(K[i, s] for i in b)
        v = "refused" if any(k.startswith("ref") for k in ka + kb) else "one" if ka == kb else "two"
    g = "all" if x["where"] == "read by another" else "root"
    c[n, g, x["kind"], v] += 1
    if v in ("raises", "two") and (len(x["now"]) < len(ex.get((n, g, x["kind"], v), {"now": "x" * 9999})["now"])): ex[n, g, x["kind"], v] = dict(program=p, was=x["was"], now=x["now"], error=x.get("error"))
for g, title in (("all", "a kernel another one of its region reads"), ("root", "a kernel none of its region reads")):
    print("\n" + title + "   (one key / two / raises / refused)")
    kinds = sorted({k for n, gg, k, v in c if gg == g})
    print(f"{'':44}" + "".join(f"{n:>22}" for n in data))
    for k in kinds + ["ALL"]: print(f"{k:44}" + "".join(" / ".join(str(sum(c[n, g, q, v] for q in (kinds if k == 'ALL' else [k]))) for v in ("one", "two", "raises", "refused")).rjust(22) for n in data))
json.dump([dict(way=k[0], where=k[1], kind=k[2], verdict=k[3], **v) for k, v in ex.items()], open("./h/presum.json", "w"))
