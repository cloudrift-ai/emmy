"""The pairs of the second question with the tip's key: with every trip free, and over every cell."""
import json, subprocess, sys, os
TK = os.environ.get("TK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tk/target/release/tk"))
def ask(texts, every=True):
    p = "/tmp/_tk.jsonl" if not os.environ.get("TMPDIR") else os.path.join(os.environ["TMPDIR"], "_tk.jsonl")
    open(p, "w").write("".join(json.dumps(dict(at=i, body=t)) + "\n" for i, t in enumerate(texts)))
    return [json.loads(l) for l in subprocess.run([TK, p, *(["every"] if every else [])], capture_output=True, text=True).stdout.splitlines()]
def say(a, b): return "refused: " + (a if a.startswith("ref") else b)[9:] if a.startswith("ref") or b.startswith("ref") else "one" if a == b else "two"
def fold(n, m): return (
 f"for a in 0..{n}:\n  for b in 0..{m}:\n    x = load s[b, a]\n    c <- add(c, x) over b\n  y = load q[a]\n  d <- add(d, y) over a\n  O[a] = c\nP[0] = d\n",
 f"for a in 0..{n}:\n  y = load q[a]\n  d <- add(d, y) over a\nfor a in 0..{n}:\n  for b in 0..{m}:\n    x = load s[b, a]\n    c <- add(c, x) over b\n  O[a] = c\nP[0] = d\n")
def parts(n, k):
    one = f"for a in 0..{n}:\n  x = load X[a]\n  O[a] = x\n"
    return one, {
     "two loops": f"for a in 0..{k}:\n  x = load X[a]\n  O[a] = x\nfor a in {k}..{n}:\n  x = load X[a]\n  O[a] = x\n",
     "two loops, second from 0": f"for a in 0..{k}:\n  x = load X[a]\n  O[a] = x\nfor b in 0..{n-k}:\n  y = load X[b + {k}]\n  O[b + {k}] = y\n",
     "one select, a load a row": f"for a in 0..{n}:\n  x = load X[a]\n  y = load X[a]\n  z = select:\n    x when a < {k}\n    y when true\n  O[a] = z\n",
     "a clamped load": f"for a in 0..{n}:\n  x = load X[a < {k} ? a : 0]\n  y = load X[a]\n  z = select:\n    x when a < {k}\n    y when true\n  O[a] = z\n"}
if __name__ == "__main__":
    for n in (4, 8, 9, 40):
        l, r = fold(n, n); K = ask([l, r]); print("fold beside a store", n, "free:", say(K[0]["key"], K[1]["key"]), "| every:", say(K[0]["every"], K[1]["every"]))
    for n in (8, 9, 40):
        one, rest = parts(n, 4); K = ask([one, *rest.values()])
        for i, name in enumerate(rest, 1): print("range in parts", n, f"{name:26}", "free:", say(K[0]["key"], K[i]["key"]), "| every:", say(K[0]["every"], K[i]["every"]))
