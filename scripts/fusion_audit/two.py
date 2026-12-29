"""The two wrong joins of the first report, with the tip's key."""
from nine import ask, say
A = "for a0 in 0..8:\n  for a1 in 0..4:\n    in0 = load X[{}]\n    for a2 in 0..2 seed=false:\n      in1 = load V[a1, a2]\n      v1 = in0 * in1\n      acc0 <- add(acc0, v1) over a1\n  O[a0] = acc0\n"
B = "for a in 0..12:\n  let d = 0\n  e = d - 1\n  w = {}\n  x = load X[a]\n  y = x * w\n  O[a] = y\n"
for n, l, r in (("a sum in a loop it does not name", A.format("a0, a1"), A.format("0, 0")), ("an untyped number: e / 2 and e", B.format("e / 2"), B.format("e * 1.0"))):
    K = ask([l, r]); print(n, "free", say(K[0]["key"], K[1]["key"]), "every", say(K[0]["every"], K[1]["every"]))
