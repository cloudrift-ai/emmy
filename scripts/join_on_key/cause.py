"Why a fresh kernel has another key than the stored kernel of its outputs: undo one kind of change on both, key again."
import json,re,collections
from newkey import keyall
F=[json.loads(l) for n in range(6) for l in open('../../fresh/out.%d.jsonl'%n)]; K=[json.loads(l) for l in open('../kernels.jsonl')]; D=json.load(open('../../fresh/diff.json'))
def types(b): return re.sub(r'^(\s*)(?:let )?(?:bf16|f16|f32|f64) (v\d\S*|\w+) = (?!load )',r'\1f32 \2 = ',b,flags=re.M)
def args(s,i):
    d=0
    for j in range(i,len(s)):
        d+=(s[j]=='(')-(s[j]==')')
        if d==0: return j
def calls(b,ops):
    out=[]; n=[0]
    for l in b.split('\n'):
        m=re.match(r'(\s*)(?:(\w+) )?(\w+) = (.*)$',l)
        if not m or not any(o+'(' in m[4] for o in ops): out.append(l); continue
        pad,ty,name,e=m[1],m[2],m[3],m[4]
        while True:
            h=next(((o,re.search(r'\b%s\('%o,e)) for o in ops if re.search(r'\b%s\('%o,e)),None)
            if not h: break
            o,q=h; j=args(e,q.end()-1); x=e[q.end():j]; a='tt%d'%n[0]; n[0]+=1; out.append('%sf32 %s = %s'%(pad,a,x))
            e=e[:q.start()]+ops[o](a)+e[j+1:]
        out.append('%s%s%s = %s'%(pad,ty+' ' if ty else '',name,e))
    return '\n'.join(out)
OPS=dict(sigmoid=lambda a:'(1.0 / (1.0 + exp(-%s)))'%a,relu=lambda a:'maximum(%s, 0.0)'%a,square=lambda a:'(%s * %s)'%(a,a))
WAYS=[('as they stand',lambda b:b),('an operation or its formula',lambda b:calls(b,OPS)),('a rounding between',types),('both',lambda b:types(calls(b,OPS)))]
if __name__=='__main__':
    left=list(map(tuple,D)); why={}; import sys
    for name,f in WAYS:
        X=keyall([dict(body=f(F[i]['body']),buffers=F[i]['buffers']) for i,_ in left]+[dict(body=f(K[s]['body']),buffers=K[s]['buffers']) for _,s in left]); n=len(left); keep=[]
        for q,(i,s) in enumerate(left):
            a,b=X[q],X[n+q]
            if 'text' in a and a['text']==b.get('text'): why['%d,%d'%(i,s)]=name
            else: keep.append((i,s)); 
        print(name,n-len(keep),'left',len(keep),collections.Counter((x.get('refused') or 'key')[:60] for x in X)); left=keep
    json.dump(dict(why=why,left=left),open('cause.json','w')); print(left)
