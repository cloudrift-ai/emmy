from keys import *
O="for i in 0..40:\n"
base=O+"  for k in 0..32:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n"
A={
"cut in two":O+"  for k in 0..16:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  for l in 0..16:\n    y = load X[i, l + 16]\n    t <- add(t, y) over l\n  u = s + t\n  O[i] = u\n",
"first trip written out":O+"  a = load X[i, 0]\n  for k in 0..31:\n    x = load X[i, k + 1]\n    s <- add(s, x) over k\n  u = a + s\n  O[i] = u\n",
"in digits":O+"  for h in 0..4:\n    for l in 0..8 seed=false:\n      x = load X[i, 8 * h + l]\n      s <- add(s, x) over h, l\n  O[i] = s\n",
"in digits, changed over":O+"  for l in 0..8:\n    for h in 0..4 seed=false:\n      x = load X[i, 8 * h + l]\n      s <- add(s, x) over h, l\n  O[i] = s\n",
"a sum of sums":O+"  for h in 0..4:\n    for l in 0..8:\n      x = load X[i, 8 * h + l]\n      t <- add(t, x) over l\n    s <- add(s, t) over h\n  O[i] = s\n",
"turned":O+"  for k in 0..32:\n    x = load X[i, 31 - k]\n    s <- add(s, x) over k\n  O[i] = s\n",
"comes round":O+"  for k in 0..32:\n    x = load X[i, (k + 5) % 32]\n    s <- add(s, x) over k\n  O[i] = s\n",
"shifted":O+"  for k in 3..35:\n    x = load X[i, k - 3]\n    s <- add(s, x) over k\n  O[i] = s\n",
"two at once":O+"  for k in 0..16:\n    x = load X[i, 2 * k]\n    y = load X[i, 2 * k + 1]\n    z = x + y\n    s <- add(s, z) over k\n  O[i] = s\n",
"STORE cut in two":"for i in 0..16:\n  for k in 0..32:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\nfor j in 0..24:\n  for k in 0..32:\n    x = load X[j + 16, k]\n    t <- add(t, x) over k\n  O[j + 16] = t\n",
"STORE turned":O.replace("i in","j in")+"  for k in 0..32:\n    x = load X[39 - j, k]\n    s <- add(s, x) over k\n  O[39 - j] = s\n",
"STORE in digits":"for a in 0..5:\n  for b in 0..8:\n    for k in 0..32:\n      x = load X[8 * a + b, k]\n      s <- add(s, x) over k\n    O[8 * a + b] = s\n",
}
N=["decided","decided+digits","decided+cuts","every"]; rows=[dict(at=0,body=base)]+[dict(at=i+1,body=t) for i,t in enumerate(A.values())]; K=keys(rows,N)
for i,n in enumerate(A): print(f"{n:28}",[say(K[0,s],K[i+1,s]) for s in N])
