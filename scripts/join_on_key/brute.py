"""The search against every nest there is, on small random kernels: each order of each store's loops, each way to share, folds at any scope
that fits. The least of all nests has to be the least the search finds."""
import random,itertools,sys,time
from fractions import Fraction as Q
import write as W, least as M
from write import *
def every(l,items,depth):
    "All costs of a scope with no pruning and with every legal partition, not the maximal ones alone."
    full,needs,ops=l.gather(items,depth); n=len(full); leaves=[i for i in range(n) if not full[i].loops()]; mine=[i for i in range(n) if full[i].loops()]
    base=(Q(sum(not full[i].passes() for i in leaves)),Q(ops+len(leaves)),0); out=set()
    def parts(k,g):
        if k==len(mine): yield [list(x) for x in g]; return
        for x in g: x.append(mine[k]); yield from parts(k+1,g); x.pop()
        g.append([mine[k]]); yield from parts(k+1,g); g.pop()
    for pick in itertools.product(*[full[i].loops() for i in mine]):
        cnt={i:full[i].count(c) for i,c in zip(mine,pick)}; ch=dict(zip(mine,pick))
        for g in parts(0,[]):
            if any(len({cnt[i] for i in x})>1 for x in g): continue
            of={i:a for a,x in enumerate(g) for i in x}; e={(of[i],of[j]) for i in mine for j in needs[i] if j in of}
            if any(a==b for a,b in e): continue
            left=set(range(len(g))); ok=True
            while left:
                free=[a for a in left if not any((a,b) in e for b in left)]
                if not free: ok=False; break
                left-=set(free)
            if not ok: continue
            tot={base}
            for x in g:
                c=cnt[x[0]]; m=M.num(c,l.mid); v=mk('var',('D',depth+1,c)); COUNT[v]=c.lit; l.mid[v]=(m-1)/2
                sub=every(l,[full[i].inside(ch[i],c,one(v)) for i in x],depth+1); tot={(a[0]+m*b[0],a[1]+m*b[1],a[2]+1+b[2]) for a in tot for b in sub}
            out|=tot
    return out
def kernel(r):
    stores=[]; sizes=[3,3,5]; t=lambda i:one(mk('trip',(i,))); c=lambda d:one(mk('coordinate',(d,)))
    pool=[]
    def value(at,depth):
        x=one(mk('load',('b%d'%r.randint(5,7),)+tuple(r.sample(at,min(len(at),r.randint(1,2))))))
        if depth and r.random()<.75:
            n=r.choice(sizes); lvl=depth+3; b=product([value(at+[t(lvl)],depth-1),one(mk('load',('b8',t(lvl))+((r.choice(at),) if r.random()<.6 else ())))]); f=one(mk('exp',(one(mk('sum over trips',(b,lit(n),lit(lvl)))),))); pool.append((f,at)); x=product([x,f])
        return x
    for s in range(r.randint(1,2)):
        d=r.randint(1,2); dims=[r.choice(sizes) for _ in range(d)]; v=value([c(i) for i in range(d)],2 if s==0 else 1)
        if s and pool and r.random()<.5 and len(pool[0][1])<=d: v=product([v,pool[0][0]])
        stores.append(('b%d'%(s+1),v,[(c(i),lit(0),[(1,lit(n))]) for i,n in enumerate(dims)],[]))
    return stores
r=random.Random(int(sys.argv[1])); t0=time.time(); n=bad=0; most=0
while time.time()-t0<50:
    reset(); COUNT.clear(); s=kernel(r); st=[M.St(Store.of(*x)) for x in s]
    for o in ((0,2,1),(0,1,2),(2,0,1)):
        l=M.Least(o); a=l.scope(st,-1)[0]; e=every(M.Least(o),st,-1); b=min(e,key=l.key); most=max(most,len(e))
        if l.key(a)!=l.key(b): bad+=1; print('DIFFERS',o,[float(x) for x in a],[float(x) for x in b])
        if bad>3: break
    n+=1
    if bad>3: break
print('kernels',n,'search not the least',bad,'most different costs of one kernel',most)
