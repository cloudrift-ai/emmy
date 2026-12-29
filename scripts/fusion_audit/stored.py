"""Every stored kernel of the golden as a line: at, body, buffers.  usage: python stored.py OUT"""
import json, sys
d = json.load(open("emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json")); out = []
for i, k in enumerate(d["kernels"]):
    n = k["loop_ir"]; ty = {}
    for x in n["nodes"]:
        for o in x.get("outputs", []):
            ty[o[0]] = str(o[1])
    for x in n["nodes"]:
        if x["op"] == "loop": out.append(dict(at=i, body="\n".join(x["attrs"]["body"]), buffers=ty))
open(sys.argv[1], "w").write("".join(json.dumps(o) + "\n" for o in out)); print(len(out), out[0]["buffers"], str(d["kernels"][0]["loop_ir"]["nodes"][0])[:300])
