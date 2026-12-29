import json, random, sys
rs=[json.loads(l) for l in open("./h/r_golden2.jsonl")]
src=sorted({r["src"] for r in rs if r["base"].count("\n")<60}); random.Random(1).shuffle(src)
n=int(sys.argv[1]); parts=int(sys.argv[2]); print(len(src),"sources of", len({r["src"] for r in rs}))
for p in range(parts):
    keep=set(src[:n][p::parts])
    with open(f"./h/s{p}.jsonl","w") as f:
        for r in rs:
            if r["src"] in keep: f.write(json.dumps(r)+"\n")
