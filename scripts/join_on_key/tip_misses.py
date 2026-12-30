"What the round trip found on the compiler's tip 4e56e75b8. P, Q: two keys for one kernel. R: the same values in another order (pair685.txt). T: time."
import time,newkey as N
N.init()
def key(b,bf): r=N.one((dict(body=b,buffers=bf),1<<22)); return r.get('text') or r.get('refused')
def two(name,a,b,bf): print(name,'SAME' if key(a,bf)==key(b,bf) else 'OTHER')
bf=dict(x='f32',o='f32')
place=lambda e:f'for a0 in 0..64:\n  in0 = load x[{e}]\n  o[a0] = in0\n'
two('P. where 3 <= a0 < 4: a0 - 3 / 0',place('a0 < 4 ? (a0 < 3 ? 0 : a0 - 3) : 0'),place('0'),bf)
ends=lambda e:f'for a0 in 0..64:\n  for a1 in 0..{e}:\n    in0 = load x[a0, a1]\n    acc0 <- add(acc0, in0) over a1\n  o[a0] = acc0\n'
two('Q. a loop to minimum(64, N1 - 64*a0) / the choice, asked with < where both ends are one number',ends('minimum(64, N1 - 64 * a0)'),ends('(64 * a0 + 64 - N1 < 0 ? 64 : N1 - 64 * a0)'),bf)
try:
    a,b=open('pair685.txt').read().split('\n=====\n'); two('R. kernel 685 cut down, one range spelled in two ways',a,b,dict(b1='bf16',b2='i64',b3='f32',b4='f8e4m3',b5='f8e4m3'))
except FileNotFoundError: pass
def sums(n):
    L=['for a0 in 0..64:','  for a1 in 0..32:','    for a2 in 0..16:']
    for k in range(n): L+=[f'      in{k} = load x[a0, a2, {k}]',f'      v{k} = in{k} * in{k}',f'      acc{k} <- add(acc{k}, v{k}) over a2']
    for k in range(n): L+=[f'    v{n+k} = acc{k} * acc{(k+1)%n}',f'    acc{n+k} <- add(acc{n+k}, v{n+k}) over a1']
    return '\n'.join(L+[f'  o[a0, {k}] = acc{n+k}' for k in range(n)])+'\n'
for n in (16,32,64): t=time.time(); key(sums(n),bf); print(f'T. {2*n} sums in two loops, one in the other: {time.time()-t:.2f} s')
