import json, re, sys
from pathlib import Path
from keys import SET, keys, say
from emmy.compiler.ir.stmt import normalize_body, parse_body, expand_calls
from tests.compiler.helpers import afresh
P={
"loop walked backwards":("for h in 0..40:\n  x = load X[h]\n  T[39 - h] = x\n","for h in 0..40:\n  x = load X[39 - h]\n  T[h] = x\n"),
"loop walked backwards, 2 cells":("for h in 0..2:\n  x = load X[h]\n  T[1 - h] = x\n","for h in 0..2:\n  x = load X[1 - h]\n  T[h] = x\n"),
"two folds in one window loop / two":("for i in 0..8:\n  for j in 0..i + 1 of 8:\n    x = load X[j]\n    y = load Y[j]\n    m <- maximum(m, x) over j\n    s <- add(s, y) over j\n  v = m + s\n  O[i] = v\n","for i in 0..8:\n  for j in 0..i + 1 of 8:\n    x = load X[j]\n    m <- maximum(m, x) over j\n  for k in 0..i + 1 of 8:\n    y = load Y[k]\n    s <- add(s, y) over k\n  v = m + s\n  O[i] = v\n"),
"store in a window loop with a fold / apart":("for i in 0..40:\n  for j in 0..i + 1 of 40:\n    x = load X[i, j]\n    m <- maximum(m, x) over j\n  O[i] = m\n  for k in 0..i + 1 of 40:\n    y = load Y[k]\n    P[i, k] = y\n","for i in 0..40:\n  for j in 0..i + 1 of 40:\n    x = load X[i, j]\n    m <- maximum(m, x) over j\n  O[i] = m\nfor i in 0..40:\n  for k in 0..i + 1 of 40:\n    y = load Y[k]\n    P[i, k] = y\n"),
"window fold as a test":("for i in 0..40:\n  for j in 0..i + 1 of 40:\n    x = load X[i, j]\n    s <- add(s, x) over j\n  O[i] = s\n","for i in 0..40:\n  let f32 z = 0.0\n  for j in 0..40:\n    x = load X[i, j]\n    w = select:\n      x when j < i + 1\n      z when true\n    s <- add(s, w) over j\n  O[i] = s\n"),
"shifted digits":("for a in 0..40:\n  x = load X[(a + 1) / 2, (a + 1) % 2]\n  O[a] = x\n","for a in 1..41:\n  x = load X[a / 2, a % 2]\n  O[a - 1] = x\n"),
"sum of a choice that never holds":("for i in 0..40:\n  let f32 z = 0.0\n  for j in 0..40:\n    x = load X[i, j]\n    w = select:\n      x when j < 0\n      z when true\n    s <- add(s, w) over j\n  O[i] = s\n","for i in 0..40:\n  let f32 z = 0.0\n  O[i] = z\n"),
"untyped nought":("for a in 0..40:\n  f32 x = load X[a]\n  d = x - x\n  e = d - 1\n  w = e / 2\n  O[a] = w\n","for a in 0..40:\n  let d = 0\n  e = d - 1\n  w = e / 2\n  O[a] = w\n"),
"untyped nought joins a floor?":("for a in 0..40:\n  let d = 0\n  e = d - 1\n  w = e / 2\n  O[a] = w\n","for a in 0..40:\n  let f32 w = -1.0\n  O[a] = w\n"),
}
rows=[]
for n,(a,b) in P.items():
    for t in (a,b): rows.append(dict(at=len(rows),body=t))
N=["decided","decided+digits","decided+cuts","every"]; K=keys(rows,N)
for i,n in enumerate(P):
    print(f"{n:44}",{s:say(K[2*i,s],K[2*i+1,s]) for s in N},[K[2*i+j,s][9:110] for j in (0,1) for s in ("decided+digits","every") if K[2*i+j,s].startswith("ref")][:2])
print("--- settles")
bad=0
for f in sorted(Path("./new/tests/compiler/forms/settles").glob("*.loop")):
    t="\n".join(l for l in f.read_text().split("\n") if not l.startswith("#"))
    try: a=str(afresh(t)); again=str(afresh(a)); st="settles, final" if a==again else "NOT FINAL"
    except Exception as e: st=f"{type(e).__name__}: {str(e)[:70]}"; a=None
    ks=keys([dict(at=0,body=str(expand_calls(parse_body(t))))]+([dict(at=1,body=str(expand_calls(parse_body(a))))] if a else []),["decided+digits","every"])
    print(f"{f.stem:52}",st,"| key kept:",{s:say(ks[0,s],ks[1,s]) for s in ("decided+digits","every")} if a else "")
