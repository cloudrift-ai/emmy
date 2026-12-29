"""One place of a kernel changed at a time: each load one cell on, or from another buffer; each operation another; each
range one trip longer; each test turned. The key must move wherever the run over every trip does.
usage: python mutate.py FORMS.jsonl|R.jsonl N OUT"""
import collections, json, re, sys
from multiprocessing import Pool
from emmy.compiler.ir.stmt import expand_calls, parse_body
from keys import keys, say
def muts(t):
    ls = t.split("\n"); out = []
    for i, l in enumerate(ls):
        def put(kind, new): out.append((kind, "\n".join([*ls[:i], new, *ls[i + 1:]])))
        if m := re.match(r"(.*= load \w+\[)(.*)\]$", l): put("load one cell on", f"{m[1]}{m[2]} + 1]"); put("load of another buffer", re.sub(r"load (\w+)\[", r"load \1_other[", l))
        elif m := re.match(r"(\s*\w+ <- )(add|maximum|multiply)(\(.*)", l): put("fold by another operation", m[1] + {"add": "maximum", "maximum": "add", "multiply": "add"}[m[2]] + m[3])
        elif re.match(r"\s*(\w+ )?\w+ = .* [*+-] ", l) and "load" not in l and "call" not in l:
            m = re.search(r" ([*+-]) ", l); put("another operation", l[:m.start()] + {" * ": " + ", " + ": " - ", " - ": " + "}[m[0]] + l[m.end():])
        elif m := re.match(r"(\s*for \w+ in 0\.\.)(\d+)(:| seed=false:)$", l): put("a loop one trip longer", f"{m[1]}{int(m[2]) + 1}{m[3]}")
        elif re.search(r" when .*<", l): put("test at another trip", re.sub(r"<", "+ 1 <", l, count=1))
        elif m := re.match(r"(\s*\w+\[)(.*)(\] = \w+)$", l): put("store one cell on", f"{m[1]}{m[2]} + 1{m[3]}")
    return out
def work(a):
    n, t = a
    try: t = str(expand_calls(parse_body(t)))
    except Exception: return []
    out = []
    for k, m in muts(t):
        try: parse_body(m)
        except Exception: continue
        out.append((n, k, t, m))
    return out
if __name__ == "__main__":
    src = [json.loads(l) for l in open(sys.argv[1])]; N = int(sys.argv[2])
    ts = [(r["id"], r["given"]) for r in src if r["level"] == "body"] if "level" in src[0] else [(r["src"], r["base"]) for r in src]
    ts = list({t: n for n, t in ts}.items())[:N]
    with Pool(20) as p: rows = [r for rs in p.map(work, [(n, t) for t, n in ts]) for r in rs]
    at, texts = {}, []
    def put(t):
        if t not in at: at[t] = len(texts); texts.append(t)
        return at[t]
    rows = [(n, k, put(a), put(b)) for n, k, a, b in rows]; S = ["decided", "decided+digits", "every"]
    K = keys([dict(at=i, body=t) for i, t in enumerate(texts)], S, workers=40); c = collections.Counter(); bad = []
    for n, k, a, b in rows:
        d, g, e = (say(K[a, s], K[b, s]) for s in S); c[k, f"key {d}, exact {e}"] += 1
        if "one" in (d, g) and e != "one": bad.append(dict(case=n, kind=k, decided=d, digits=g, every=e, why=(K[a, "every"] + " | " + K[b, "every"])[:160], a=texts[a], b=texts[b]))
    for k, v in sorted(c.items()): print(v, *k)
    json.dump(bad, open(sys.argv[3], "w")); print("one key, not one by the exact run:", len(bad)); print(collections.Counter((x["case"], x["every"]) for x in bad).most_common(40))
    q = [(n, k, a, b) for n, k, a, b in rows if say(K[a, "every"], K[b, "every"]) == "one" and k in ("load one cell on", "another operation", "fold by another operation")]
    print(collections.Counter(n for n, *_ in q).most_common(12), len({n for n, *_ in q}))
    import difflib
    for n, k, a, b in q[:: max(1, len(q) // 6)][:6]: print("=====", n, k); print(texts[a]); print("\n".join(l for l in difflib.ndiff(texts[a].split("\n"), texts[b].split("\n")) if l[0] in "+-"))
