"""What order.py found: regions and kernels under each order of the graph. python ordsum.py FILE"""
import collections, json, sys
from keys import keys
rs = [json.loads(l) for l in open(sys.argv[1])]
print("programs", len(rs), "not finished", [(r["program"], r["error"][:60]) for r in rs if "error" in r])
rs = [r for r in rs if "error" not in r]
print("kernels ahead of fusion", sum(len(r["ahead"]) for r in rs), "after", sum(len(r["runs"][0].get("kernels", [])) for r in rs), "programs of one kernel after", sum(len(r["runs"][0].get("kernels", [])) == 1 for r in rs))
print("a run that raises", [(r["program"], x["seed"], x["error"][:80]) for r in rs for x in r["runs"] if "error" in x][:5])
print("programs that still hold a region of several kernels", [r["program"] for r in rs if any(x.get("left") for x in r["runs"])])
print("programs whose regions change with the order", [r["program"] for r in rs if len({json.dumps(x.get("regions")) for x in r["runs"]}) > 1])
print("programs whose number of kernels changes", [r["program"] for r in rs if len({len(x.get("kernels", [])) for x in r["runs"]}) > 1])
texts = {}
for r in rs:
    for x in r["runs"]:
        for k in x.get("kernels", []):
            if k.count("\n") < 400: texts.setdefault(k, len(texts))
print("texts", len(texts), "longer ones left out", sum(k.count("\n") >= 400 for r in rs for k in r["runs"][0].get("kernels", [])))
print("programs whose texts change", sum(len({json.dumps(sorted(x.get("kernels", []))) for x in r["runs"]}) > 1 for r in rs))
S = ["decided", "decided+digits"]
K = keys([dict(at=i, body=t) for t, i in texts.items()], S, workers=40)
for s in S:
    diff, ref, same = [], [], 0
    for r in rs:
        ks = [sorted(K.get((texts[k], s), "long") if k in texts else "long" for k in x.get("kernels", [])) for x in r["runs"]]
        if any(k == "long" or k.startswith("ref") for a in ks for k in a): ref.append(r["program"])
        elif any(a != ks[0] for a in ks): diff.append(r["program"])
        else: same += 1
    print(s, "one set of keys", same, "another set", diff, "refused or long", len(ref), collections.Counter(K[texts[k], s][:80] for r in rs for k in r["runs"][0].get("kernels", []) if k in texts and K[texts[k], s].startswith("ref")).most_common(4))
