from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
import numpy as np
from keys import keys
A="for a in 0..4:\n  f32 x = load X[a]\n  let d = 0\n  e = d - 1\n  w = e / 2\n  y = x + w\n  O[a] = y\n"
B="for a in 0..4:\n  f32 x = load X[a]\n  y = x + -1.0\n  O[a] = y\n"
C="for a in 0..4:\n  f32 x = load X[a]\n  y = x + -0.5\n  O[a] = y\n"
for n,t in zip("ABC",(A,B,C)):
    k=LoopOp(body=parse_body(t)); print(n, execute_loop_op_cpp(k,{"X":np.zeros(4,dtype=np.float32)},{"O":(4,)}), {s:v[:12] for (_,s),v in keys([dict(at=0,body=t)],["decided","every"]).items()}, {s:v[:12] for (_,s),v in keys([dict(at=0,body=str(k.body))],["every"]).items()})
U1="for a0 in 0..8:\n  for a1 in 0..4:\n    in0 = load X[a0, a1]\n    for a2 in 0..2 seed=false:\n      in1 = load V[a1, a2]\n      v1 = in0 * in1\n      acc0 <- add(acc0, v1) over a1\n  O[a0] = acc0\n"
U2=U1.replace("X[a0, a1]","X[0, 0]")
rng=np.random.default_rng(0); X=rng.random((8,4),dtype=np.float32); V=rng.random((4,2),dtype=np.float32)
for t in (U1,U2,U1.replace("over a1","over a1, a2")):
    k=LoopOp(body=parse_body(t)); print(execute_loop_op_cpp(k,{"X":X,"V":V},{"O":(8,)})[:3], {s:v[:12] for (_,s),v in keys([dict(at=0,body=t)],["decided","every"]).items()})
