"""Per kind, how many respellings are brought to one key with a step switched off. python ablsum.py R.jsonl NAME=FILE..."""
import collections, json, sys
from keys import keys, say
rs = [json.loads(l) for l in open(sys.argv[1])]; ways = [a.split("=", 1) for a in sys.argv[2:]]; s = "decided+digits"
texts, at, tab = [], {}, {}
def put(t):
    if t not in at: at[t] = len(texts); texts.append(t)
    return at[t]
rows = []
for n, p in ways:
    m = {r["text"]: r.get("out") for r in map(json.loads, open(p))}
    for r in rs:
        a, b = m.get(r["base"]), m.get(r["resp"]); rows.append((n, r["kind"], a and put(a), b and put(b)) if a and b else (n, r["kind"], None, None))
K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], [s], workers=40)
c = collections.Counter((n, k, "none" if a is None else say(K[a, s], K[b, s])) for n, k, a, b in rows)
kinds = sorted({k for _, k, *_ in rows}); names = [n for n, _ in ways]
print(f"{'kind (one key, of those with a key)':44}" + "".join(f"{n:>12}" for n in names))
for k in kinds: print(f"{k:44}" + "".join(f"{str(c[n,k,'one'])+'/'+str(c[n,k,'one']+c[n,k,'two']):>12}" for n in names))
print(f"{'all':44}" + "".join(f"{sum(c[n,k,'one'] for k in kinds)}/{sum(c[n,k,'one']+c[n,k,'two'] for k in kinds)}".rjust(12) for n in names))
print(f"{'no form or no key':44}" + "".join(f"{sum(c[n,k,'none']+c[n,k,'refused'] for k in kinds):>12}" for n in names))
