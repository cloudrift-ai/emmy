"Misses M, N and O of the key: two carried folds in one loop, a short bf16 sum written out, a chain of f16 products."
import json,sys
from newkey import keyall
def fold(b,n,k):
    a=3*n
    return f"""{k}in{n} = load {b}[0, a{{l}}]
{k}v{10*n+1} = maximum(acc{a}, in{n})
{k}v{10*n+2} = acc{a} - v{10*n+1}
{k}v{10*n+3} = exp(v{10*n+2})
{k}v{10*n+4} = acc{a+1} * v{10*n+3}
{k}in{n}x = load {b}[1, a{{l}}]
{k}v{10*n+5} = in{n} - v{10*n+1}
{k}v{10*n+6} = exp(v{10*n+5})
{k}v{10*n+7} = in{n}x * v{10*n+6}
{k}acc{a} <- maximum(acc{a}, in{n}) over a{{l}}
{k}acc{a+1} <- add(v{10*n+4}, v{10*n+7}) over a{{l}}
"""
end="b2[0] = acc1\nb3[0] = acc4\n"
one="for a0 in 0..64:\n"+(fold('b0',0,'  ')+fold('b1',1,'  ')).replace('{l}','0')+end
two="for a0 in 0..64:\n"+fold('b0',0,'  ').replace('{l}','0')+"for a1 in 0..64:\n"+fold('b1',1,'  ').replace('{l}','1')+end
sh={'b0':'f32','b1':'f32','b2':'f32','b3':'f32'}
A="for a0 in 0..16:\n  for a1 in 0..4:\n    bf16 in0 = load b0[a1, a0]\n    acc0 <- add(acc0, in0) over a1\n  bf16 v1 = acc0\n  b1[a0] = v1\n"
B="for a0 in 0..16:\n  bf16 in0 = load b0[0, a0]\n  bf16 in1 = load b0[1, a0]\n  bf16 in2 = load b0[2, a0]\n  bf16 in3 = load b0[3, a0]\n  f32 v0 = in0 + in1 + in2 + in3\n  bf16 v1 = v0\n  b1[a0] = v1\n"
h="for a0 in 0..64:\n  f16 in0 = load b0[a0]\n  f16 in1 = load b1[a0]\n  f16 in2 = load b2[a0]\n"
CHAINS={'f16 chain, typed lines':h+"  f16 v0 = in0 * in1\n  f16 v1 = v0 * in2\n  b3[a0] = v1\n",
 'rounded on lines of their own':h+"  f32 x0 = in0\n  f32 x1 = in1\n  v0 = x0 * x1\n  f16 v1 = v0\n  f32 x2 = v1\n  f32 x3 = in2\n  v2 = x2 * x3\n  f16 v3 = v2\n  b3[a0] = v3\n",
 'typed, first read twice':h+"  f16 v0 = in0 * in1\n  f16 v1 = v0 * in2\n  f32 v2 = v0\n  v3 = v2 * v2\n  f16 v4 = v3\n  f16 v5 = v1 + v4\n  b3[a0] = v5\n",
 'one rounding':h+"  f32 x0 = in0\n  f32 x1 = in1\n  f32 x3 = in2\n  v2 = x0 * x1 * x3\n  f16 v3 = v2\n  b3[a0] = v3\n"}
if __name__=='__main__':
    r=keyall([dict(body=x,buffers=json.loads(sys.argv[1]) if len(sys.argv)>1 else sh) for x in (one,two)]+[dict(body=x,buffers=dict(b0='bf16',b1='bf16')) for x in (A,B)])
    for a,b,n in ((r[0],r[1],'two carried folds in one loop / in two'),(r[2],r[3],'a short sum of bf16 / written out')): print(n,'SAME' if a.get('text')==b.get('text') and 'text' in a else 'OTHER',a.get('refused'),b.get('refused')); print(a.get('text','')[-700:],'\n--\n',b.get('text','')[-700:]) if a.get('text')!=b.get('text') else None
    # O: a chain of f16 products
    R=keyall([dict(body=b,buffers=dict(b0='f16',b1='f16',b2='f16',b3='f16')) for b in CHAINS.values()])
    for n,r in zip(CHAINS,R): t=r.get('text') or str(r); print(n,'::',' | '.join(l for l in t.split('\n') if '*' in l or 'round' in l or 'refused' in l))
