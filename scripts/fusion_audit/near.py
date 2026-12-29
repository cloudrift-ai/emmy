"""Nests over one range, in one loop or in two, with the tip's key: which pairings the key follows."""
from nine import ask, say
def P(n):
    F = f"for a in 0..{n}:\n"
    row = "  for b in 0..20:\n    x = load s[b, a]\n    c <- add(c, x) over b\n"
    d = "  y = load q[a]\n  d <- add(d, y) over a\n"; e = "  z = load r[a]\n  e <- add(e, z) over a\n"
    inner = "  for b in 0..20:\n    x = load s[b, a]\n    O[a, b] = x\n"
    return {
     "store beside a sum, no inner loop": (F + "  z = load r[a]\n  O[a] = z\n" + d + "P[0] = d\n", F + d + F + "  z = load r[a]\n  O[a] = z\nP[0] = d\n"),
     "store of an inner sum, beside a sum": (F + row + "  O[a] = c\n" + d + "P[0] = d\n", F + d + F + row + "  O[a] = c\nP[0] = d\n"),
     "store beside a maximum": (F + "  y = load q[a]\n  d <- maximum(d, y) over a\n  O[a] = y\nP[0] = d\n", F + "  y = load q[a]\n  d <- maximum(d, y) over a\n" + F + "  y = load q[a]\n  O[a] = y\nP[0] = d\n"),
     "two sums, no inner loop": (F + d + e + "P[0] = d\nQ[0] = e\n", F + d + F + e + "P[0] = d\nQ[0] = e\n"),
     "two sums, one with an inner sum": (F + row + "  e <- add(e, c) over a\n" + d + "P[0] = d\nQ[0] = e\n", F + d + F + row + "  e <- add(e, c) over a\nP[0] = d\nQ[0] = e\n"),
     "two stores, no inner loop": (F + "  y = load q[a]\n  P[a] = y\n  z = load r[a]\n  O[a] = z\n", F + "  y = load q[a]\n  P[a] = y\n" + F + "  z = load r[a]\n  O[a] = z\n"),
     "two stores, one with an inner sum": (F + row + "  O[a] = c\n  y = load q[a]\n  P[a] = y\n", F + "  y = load q[a]\n  P[a] = y\n" + F + row + "  O[a] = c\n"),
     "two stores, one with an inner store": (F + inner + "  y = load q[a]\n  P[a] = y\n", F + "  y = load q[a]\n  P[a] = y\n" + F + inner),
     "inner sum beside an inner store": (F + "  for b in 0..20:\n    x = load s[b, a]\n    O[a, b] = x\n    c <- add(c, x) over b\n  P[a] = c\n", F + inner + F + row + "  P[a] = c\n"),
    }
if __name__ == "__main__":
    for n in (8, 9, 40):
        for k, (l, r) in P(n).items():
            K = ask([l, r]); print(f"{n:3} {k:40} free {say(K[0]['key'], K[1]['key'])}   every {say(K[0]['every'], K[1]['every'])}")
