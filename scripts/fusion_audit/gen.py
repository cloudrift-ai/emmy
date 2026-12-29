"""Respellings: python gen.py SOURCE(golden|forms) OUT WORKERS [SEEDS] -> JSONL {src, kind, base, resp}"""
import json, multiprocessing as mp, re, signal, sys
from pathlib import Path
from respell import bound, respellings
SRC, OUT, W, SEEDS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1
def sources():
    if SRC == "golden":
        d = json.load(open("emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json")); seen = {}
        for i, k in enumerate(d["kernels"]):
            for n in k["loop_ir"]["nodes"]:
                if n["op"] == "loop":
                    t = "\n".join(n["attrs"]["body"]); s = re.sub(r"\d+", "N", re.sub(r"(load|call) \w+|^(\s*)\w+\[", r"\1\2 B[", t, flags=re.M))
                    if s not in seen or len(t) < len(seen[s][1]): seen[s] = (i, t)
        return [(f"k{i}", bound(t)) for i, t in seen.values() if t.count("\n") < 120]
    out = []
    for p in sorted(Path("tests/compiler/forms/cases").glob("*.loop")): out.append((p.stem, bound(p.read_text().split("\n# form")[-1].split("\n", 1)[1])))
    return out
def work(job):
    name, text = job; out = []
    from emmy.compiler.ir.stmt import expand_calls, parse_body
    try: text = str(expand_calls(parse_body(text)))
    except Exception: pass
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError()))
    for seed in range(SEEDS):
        signal.alarm(60)
        try:
            for kind, a, b in respellings(text, seed): out.append(dict(src=name, kind=kind, seed=seed, base=a, resp=b))
        except BaseException as e: out.append(dict(src=name, error=f"{type(e).__name__}: {str(e)[:150]}"))
        finally: signal.alarm(0)
    return out
if __name__ == "__main__":
    s = sources(); n = 0; bad = []
    with mp.Pool(W) as pool, open(OUT, "w") as f:
        for rs in pool.imap_unordered(work, s):
            for r in rs:
                if "error" in r: bad.append(r)
                else: f.write(json.dumps(r) + "\n"); n += 1
    print(SRC, len(s), "kernels", n, "respellings", len(bad), "errors", bad[:3])
