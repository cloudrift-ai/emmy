"""Respellings made wrong on purpose, each by one trip or one digit: every one must get another key.
usage: python wrong.py R.jsonl  (the kernels are the bases of R) """
import collections, json, sys, zlib
from random import Random
from multiprocessing import Pool
from emmy.compiler.ir.stmt import parse_body
from respell import R, W, at_folds, at_stores, lit, L, KINDS
from keys import SET, keys, say
from emmy.compiler.ir.expression import Var
def halves_overlap(site):
    c = site.rng.randint(1, site.trips - 1)
    ls = [site.walk(lit(c), c, lambda k: k), site.walk(lit(site.trips - c), site.trips - c, lambda k: k + lit(c - 1))]
    return site.replaced(*(l for l, _ in ls), *R._assigned(site.combined(t for _, t in ls)))
def one_short(site):
    c = site.trips - 1
    if c < 1: return None
    l, t = site.walk(lit(c), c, lambda k: k); return site.replaced(l, *R._assigned(t))
def moved_one(site): return site.replaced(site.loop.replace(body=site.moved(lambda k: k + lit(1))))
def digits_wrong(site):
    d = [x for x in range(2, site.trips) if site.trips % x == 0]
    if not d: return None
    n = site.trips; low = site.rng.choice(d)
    return site.replaced(site.loop.replace(body=site.moved(lambda k: (k / lit(low)) * lit(low) + (k % lit(low)) / lit(2))))
def turned_wrong(site): return site.replaced(site.loop.replace(body=site.moved(lambda k: lit(site.trips) - k)))
def s_overlap(s, rng, fresh):
    n = L._extent(s); return (s.replace(body=L._read_at(s.body, s.axis.name, Var(s.axis.name) + lit(1))),)
def s_loads_turned(s, rng, fresh):
    """The loads read the other way, the stores not."""
    from emmy.compiler.ir.stmt import Body, Load
    n = L._extent(s); back = lit(n - 1) - Var(s.axis.name)
    if not any(isinstance(x, Load) and any(s.axis.name in e.free_vars() for e in x.index) for x in s.body.iter()): return None
    return (s.replace(body=s.body.map(lambda x: x.replace(index=tuple(e.substitute({s.axis.name: back}) for e in x.index)) if isinstance(x, Load) else x)),)
BAD = {"fold: cut with a trip taken twice": at_folds(halves_overlap), "fold: one trip short": at_folds(one_short), "fold: reads one cell on": at_folds(moved_one), "fold: wrong digits": at_folds(digits_wrong), "fold: turned one too far": at_folds(turned_wrong), "store: one cell on": at_stores(s_overlap), "store: loads turned, store not": at_stores(s_loads_turned)}
def work(t):
    b = parse_body(t); out = []
    for k, f in BAD.items():
        try: g = f(b, Random(zlib.crc32(k.encode())))
        except Exception as e: continue
        if g is not None and str(g) != t: out.append((k, t, str(g)))
    return out
if __name__ == "__main__":
    ts = sorted({json.loads(l)["base"] for l in open(sys.argv[1])}, key=len)[: int(sys.argv[2])]; names = sys.argv[3].split("+and+")
    with Pool(24) as p: rows = [r for rs in p.map(work, ts) for r in rs]
    texts, at = [], {}
    def put(t):
        if t not in at: at[t] = len(texts); texts.append(t)
        return at[t]
    rows = [(k, put(a), put(b)) for k, a, b in rows]
    K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], names, workers=24)
    for n in names:
        c = collections.Counter((k, say(K[a, n], K[b, n])) for k, a, b in rows); print(n)
        for k in BAD: print("   ", f"{k:36}", "one", c[k, "one"], "two", c[k, "two"], "refused", c[k, "refused"])
        for k, a, b in [r for r in rows if say(K[r[1], n], K[r[2], n]) == "one"][:3]: print("ONE KEY", k, "\n" + texts[a] + "\n--\n" + texts[b])
