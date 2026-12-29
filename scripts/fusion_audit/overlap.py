"""What each reading of the key recovers on the kernels as given: python overlap.py o_forms.json|sample (o_s + q_s)"""
import collections, json, sys
if sys.argv[1] == "sample":
    rows = []
    for p in (0, 1):
        a, b = (json.load(open(f"./h/{q}_s{p}.json"))["rows"] for q in "oq")
        for x, y in zip(a, b):
            assert x["resp"] == y["resp"]; k = {**x["given"]["keys"], **y["given"]["keys"]}; rows.append((x["kind"], k, x["src"]))
c = collections.Counter(); per = collections.defaultdict(collections.Counter)
for kind, k, _ in rows:
    if any(v == "refused" for n, v in k.items() if n in ("decided", "decided+digits", "decided+cuts", "all")): t = "refused"
    elif k["decided"] == "one": t = "one key as decided"
    else:
        d, u, a = (k[n] == "one" for n in ("decided+digits", "decided+cuts", "all"))
        t = "digits and directions, either" if d and u else "digits alone" if d else "directions alone" if u else "both together" if a else "none"
    c[t] += 1; per[kind][t] += 1
print(len(rows), dict(c))
cols = ["one key as decided", "digits alone", "directions alone", "digits and directions, either", "both together", "none", "refused"]
print(f"{'':44}" + "".join(f"{x[:14]:>16}" for x in cols))
for k in sorted(per): print(f"{k:44}" + "".join(f"{per[k][x]:>16}" for x in cols))
