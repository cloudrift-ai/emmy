"""The form cases with a step switched off: one key with the form (the form as given), decided key with digits ahead."""
import collections, json, sys
from keys import keys, say
from emmy.compiler.ir.stmt import expand_calls, parse_body
s = "decided+digits"; texts, at = [], {}
def put(t):
    try: t = str(expand_calls(parse_body(t)))
    except Exception: pass
    if t not in at: at[t] = len(texts); texts.append(t)
    return at[t]
data = {a.split("=")[0]: {r["id"]: r for r in map(json.loads, open(a.split("=")[1]))} for a in sys.argv[1:]}
rows = [(n, i, put(r["out"]) if "out" in r else None, put(d[i.split("/")[0] + "/form"].get("out", ""))) for n, d in data.items() for i, r in d.items() if r["level"] == "body"]
K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], [s], workers=40); got = collections.defaultdict(dict)
for n, i, a, f in rows: got[n][i] = "none" if a is None else say(K[a, s], K[f, s])
base = next(iter(got))
for n in got: print(n, dict(collections.Counter(got[n].values())), "lost", [i for i in got[n] if got[base][i] == "one" and got[n][i] != "one"][:40])
