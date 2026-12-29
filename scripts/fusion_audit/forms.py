"""Form cases: per spelling, one nest or not, one key or not, before fusion and after it, in each way of measuring.
usage: python forms.py new=FILE old=FILE [main=FILE] OUT"""
import collections, json, sys
from nestsig import sig, first
from keys import SET, keys, say
from emmy.compiler.ir.stmt import expand_calls, parse_body
ways = dict(a.split("=", 1) for a in sys.argv[1:-1]); OUT = sys.argv[-1]
data = {w: {r["id"]: r for r in map(json.loads, open(p))} for w, p in ways.items()}
one = next(iter(data.values()))
def flat(t):
    try: return str(expand_calls(parse_body(t)))
    except Exception: return t
texts, at = [], {}
def put(t):
    t = flat(t)
    if t not in at: at[t] = len(texts); texts.append(t)
    return at[t]
rows = []
for id, r in one.items():
    if r["level"] == "form": continue
    case = id.split("/")[0]; form = one[case + "/form"]["given"]
    row = dict(id=id, level=r["level"], form=put(form), given=put(r["given"]))
    for w in data:
        g = data[w][id]; row[w] = put(g["out"]) if "out" in g else None
        if row[w] is None: row[w + "_error"] = g["error"]
        f = data[w][case + "/form"]; row[w + "_form"] = put(f["out"]) if "out" in f else None
    rows.append(row)
K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], list(SET), workers=40)
def s(i):
    try: return sig(texts[i])
    except Exception as e: return ("error", str(e)[:80])
sigs = [s(i) for i in range(len(texts))]
for r in rows:
    for w in ["given", *data]:
        if r[w] is None: continue
        target = r["form"]
        r[w + "_nest"] = sigs[r[w]] == sigs[target]; r[w + "_first"] = first(sigs[r[w]], sigs[target]) if len(sigs[r[w]]) == 3 == len(sigs[target]) else "unread"
        r[w + "_key"] = {k: say(K[r[w], k], K[target, k]) for k in SET}
json.dump(dict(rows=rows, texts=texts, keys={k: [K[i, k] for i in range(len(texts))] for k in SET}), open(OUT, "w"))
for level in ("body", "kernels"):
    rs = [r for r in rows if r["level"] == level]; print(f"\n{level}: {len(rs)} spellings")
    for w in ["given", *data]:
        got = [r for r in rs if r[w] is not None]
        print(f" {w:6} built {len(got)}; one nest {sum(r[w+'_nest'] for r in got)}; first difference {dict(collections.Counter(r[w+'_first'] for r in got if not r[w+'_nest']))}")
        for k in SET: print(f"    {k:16}", dict(collections.Counter(r[w + "_key"][k] for r in got)))
        e = collections.Counter(r.get(w + "_error", "")[:90] for r in rs if r[w] is None)
        if e: print("    not built:", dict(e))
