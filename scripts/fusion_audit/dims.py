"""Each index of a load or a store that is one loop's trip, against the length of the dimension it walks.
usage: python dims.py GOLDEN ONMAIN.jsonl   (the bodies onmain.py wrote)"""
import collections, json, sys
from pathlib import Path
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.stmt import Cond, Load, Loop, Write, parse_body
from emmy.compiler.pipeline.search.golden.repository import document_of
doc = document_of(Path(sys.argv[1]).resolve()); n = collections.Counter(); bad = collections.defaultdict(list)
def check(text, shapes):
    out = collections.Counter(); ex = collections.Counter()
    def walk(b, env):
        for s in b:
            if isinstance(s, Loop): walk(s.body, {**env, s.axis.name: None if s.range is not None else str(s.axis.extent)})
            elif isinstance(s, Cond): walk(s.body, env); walk(s.else_body, env)
            elif isinstance(s, (Load, Write)):
                name = s.input if isinstance(s, Load) else s.output; shape = shapes.get(name)
                if shape is None: out["a buffer of the tile"] += 1; continue
                for i, d in zip(s.index, shape):
                    if isinstance(i, Var) and env.get(i.name):
                        out["whole" if env[i.name] == d else "SHORT OR LONG"] += 1
                        if env[i.name] != d: ex[f"{'load' if isinstance(s, Load) else 'store'} {env[i.name]} over {d}"] += 1
    walk(parse_body(text), {}); return out, ex
for l in open(sys.argv[2]):
    r = json.loads(l)
    if "error" in r: n["error"] += 1; continue
    if r["tile"] == "None": n["no tile stored"] += 1; continue
    g = doc.kernels[r["at"]].program({}); shapes = {o.name: [str(d) for d in o.shape] for x in g.nodes.values() for o in x.outputs}; shapes.update({k: [str(d) for d in x.outputs[0].shape] for k, x in g.nodes.items() if x.outputs})
    (a, ea), (b, eb) = check(r["written"], shapes), check(r["tile"], shapes)
    v = "tile as Loop IR" if set(eb) <= set(ea) else "TILE DIFFERS"; n[v] += 1
    if v == "TILE DIFFERS": bad[r["at"]] = [k for k in eb if k not in ea]
    if len(sys.argv) > 3: print(r["at"], "Loop IR", dict(a), dict(ea), "| tile", dict(b), dict(eb))
print(dict(n), dict(bad))
