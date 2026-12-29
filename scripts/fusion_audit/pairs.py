"""Nests of one kernel left beside each other, after the joining form: which pairs could still share a loop.
usage: python pairs.py ORDER.jsonl NORM.jsonl"""
import collections, itertools, json, sys
from emmy.compiler.ir.stmt import Accum, Body, Loop, Write, Load, Call, parse_body
from nestsig import trips
def bufs(s, kind):
    return {(x.input if kind is Load else x.output) for x in Body((s,)).iter() if isinstance(x, kind)}
def scopes(b):
    yield tuple(b)
    for s in b:
        for n in s.nested(): yield from scopes(n)
def loops(s):
    """The loops of the nest `s` heads, with their trips, down while one loop stands in it."""
    out = [s]
    while True:
        inner = [x for x in out[-1].body if isinstance(x, Loop) and any(isinstance(y, Write) for y in x.body.iter())]
        if len(inner) != 1: return out
        out.append(inner[0])
c = collections.Counter(); shown = collections.defaultdict(list)
def look(text, src):
    b = parse_body(text)
    for sc in scopes(b):
        ls = [s for s in sc if isinstance(s, Loop)]
        for x, y in itertools.combinations(ls, 2):
            wx, wy = bufs(x, Write), bufs(y, Write); kind = ("store" if wx else "fold") + "/" + ("store" if wy else "fold")
            if bool(wx) != bool(wy): c[kind, "one stores, one folds"] += 1; continue
            tx, ty = [trips(l) for l in (loops(x) if wx else [x])], [trips(l) for l in (loops(y) if wy else [y])]
            if not set(map(str, tx)) & set(map(str, ty)): 
                import math
                g = any(isinstance(a, int) and isinstance(b_, int) and math.gcd(a, b_) > 1 for a in tx for b_ in ty); common = (bufs(x, Load) | wx) & (bufs(y, Load) | wy)
                c[kind, "no loop of one length" + (", a digit could be" if g and common else ", nothing both touch" if not common else ", no digit either")] += 1; continue
            waits = set(Body((y,)).free) & set(Body((x,)).defined) or wx & bufs(y, Load) or wy & bufs(x, Load)
            seq = list(sc)[sc.index(x):sc.index(y) + 1]; reach = set(Body((x,)).defined)
            for s in seq[1:]:
                if set(Body((s,)).free) & reach: reach |= set(Body((s,)).defined)
            chain = bool(set(Body((y,)).free) & reach)
            why = "one waits on the other" if waits or chain else "a call in one" if any(isinstance(s, Call) for z in (x, y) for s in z.body.iter()) else "another range" if str(x.range) != str(y.range) else "FREE TO SHARE"
            c[kind, why] += 1
            if len(shown[why]) < 3: shown[why].append((src, text))
ks = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    for k in r["runs"][0].get("kernels", []) if r["runs"] else []: ks.setdefault(k, r["program"])
n = 0
for k, p in ks.items():
    if k.count("\n") < 600:
        n += 1
        try: look(k, p)
        except Exception as e: c["error", str(e)[:50]] += 1
print("kernels", n, "of", len(ks))
for k, v in sorted(c.items()): print(v, *k)
for src, t in shown["FREE TO SHARE"][:2]: print("=====", src); print(t[:2500])
