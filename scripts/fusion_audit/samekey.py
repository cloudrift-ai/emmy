"""Programs fused with and without the shared nests: one set of keys or not. python samekey.py A.jsonl B.jsonl"""
import collections, json, sys
from keys import keys
A, B = ({r["program"]: r["runs"][0].get("kernels") for r in map(json.loads, open(p)) if r["runs"]} for p in sys.argv[1:3])
both = [p for p in A if A[p] and B.get(p)]; texts = {}
for p in both:
    for k in A[p] + B[p]: texts.setdefault(k, len(texts))
for s in ("decided", "decided+digits"):
    K = keys([dict(at=i, body=t) for t, i in texts.items()], [s], workers=40); c = collections.Counter(); d = []
    for p in both:
        a, b = (sorted(K[texts[k], s] for k in x[p]) for x in (A, B)); v = "refused" if any(k.startswith("ref") for k in a + b) else "one" if a == b else "two"
        c[v, "same text" if sorted(A[p]) == sorted(B[p]) else "another text"] += 1
        if v == "two": d.append(p)
    print(s, len(both), dict(c), d)
