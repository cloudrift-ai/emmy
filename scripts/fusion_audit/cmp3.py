"""The five kernels as three trees lift them: each fold's extent and each declared store's count against Loop IR's own."""
import json, ast, os
L = {t: {r["at"]: r for r in map(json.loads, open(os.path.expanduser(f"~/five-{t}.jsonl")))} for t in ("main", "before", "after")}
f = lambda r, k: {ast.literal_eval(x)[0]: ast.literal_eval(x)[1] for x in r[k]}
for i in sorted(L["main"]):
    print("==", i)
    for t in L:
        r = L[t][i]
        if "error" in r: print(t, r["error"]); continue
        a, b = f(r, "folds"), f(r, "tile_folds"); s = {k: v for k, v in r["tile_stores"].items() if k in r["stores"]}
        print(f"{t:7}", r["name"], "names twice", r.get("repeated"), "two extents", len(r["two"]), "| stores as Loop IR", s == r["stores"], "| folds Loop IR", {k[1]: v for k, v in a.items()}, "tile", {k[1]: v for k, v in b.items()})
