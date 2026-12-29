import json, os, collections, re, sys
B = json.load(open(os.path.expanduser("~/boxesF.json"))); A = {(r["program"], k["node"]): k for r in map(json.loads, open(os.path.expanduser("~/apart.jsonl"))) for k in r["kernels"]}
J = [(k, A[k["program"], k["node"]]) for k in B if (k["program"], k["node"]) in A]; ref = lambda k: "refused" in k
print("kernels", len(J), "programs", len({k["program"] for k, _ in J}))
d = [(k, a) for k, a in J if k["now"] != a["key"]]
print("key changes when loops are only renamed", len(d), "programs", len({k["program"] for k, _ in d}), "all two extents", all(a["two"] for _, a in d))
print("  was refused", sum(ref(k["now"]) for k, _ in d), "->", collections.Counter("fusion's key" if a["key"] == k["of_fused"] else "refused" if ref(a["key"]) else "another key" for k, a in d))
print("two extents in fusion's text", sum(a["two"] for _, a in J), "stores at other trips", sum(not k["same_trips"] for k, _ in J), "both", sum(a["two"] and not k["same_trips"] for k, a in J))
fewer = [k for k, a in J if a["two"] and any(k["trips"].get(b, 0) < v for b, v in k["trips_fused"].items())]; more = [k for k, a in J if a["two"] and any(k["trips"].get(b, 0) > v for b, v in k["trips_fused"].items())]
print("kernels with a store of fewer trips", len(fewer), "of more", len(more), "either", len({(k["program"], k["node"]) for k in fewer + more}))
print("refused now", collections.Counter(k["now"].split(": ")[-1][:50] for k, _ in J if ref(k["now"])), "with names apart", collections.Counter(a["key"].split(": ")[-1][:50] for _, a in J if ref(a["key"])), "fusion's text", sum(ref(k["of_fused"]) for k, _ in J))
r = [(k, a) for k, a in J if not ref(a["key"]) and a["key"] != k["of_fused"]]
print("names apart and still another key", len(r), "with the softmax rewrite", sum("__gn" in a["body"] for _, a in r), "others", [(k["program"]) for k, a in r if "__gn" not in a["body"]])
t = [k for k, a in J if "twice" in k["now"]]; print("stored twice", len(t), "with a loop of one trip", sum("_um" in k["body"] for k in t), "fusion's key without it", sum(k["no_unit"] == k["of_fused"] for k in t))
print("loads a stored cell", [(k["program"], k["node"]) for k, _ in J if "loads" in k["now"]])
