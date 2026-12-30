"""The nest of the least cost among those that fit a key's text: the pass that runs after the key.

Cost of a nest, three numbers compared in this order:
  V  the trips of each fold and of each store, added up: what is idle, and what is done again, shows here;
  W  the operations that run (a load, an arithmetic operation, a call, an update, a store), a value once in its scope;
  L  the number of loops.
A scope is best alone: its cost is the count of its loop times the cost inside, so the search goes scope by scope, each held once.
Two things are chosen: which loop of a store is opened next, and which loops of one count are one. Where a fold stands is not:
the outermost scope that has the trips it reads.
"""
import itertools
import write as W
from write import *
LAYOUT=__import__('os').environ.get('LAYOUT')=='1'   # a store's loops open in the order of the output's places
SIZE=64
class Over(Exception): pass
def num(c,mid):
    "A count as a number: a named size taken as SIZE, a trip around at its middle."
    out=c.lit
    for t,q in c.terms:
        x=q
        for n,k in t:
            x*= (SIZE if n.k=='size' else mid.get(n) if n in mid else SIZE if n.k in('low digit','whole') else SIZE)**k
        out+=x
    return max(out,Q(0))
class Least:
    def __init__(l,order=(0,1,2),limit=4000,most=60):
        l.order=order; l.limit=limit; l.most=most; l.memo={}; l.deep={}; l.capped=False; l.mid={}; l.scopes=0
    def of(l,x):
        "What the writer holds, as the search names it."
        if isinstance(x,Store): return St(x)
        if isinstance(x,Fold): k=fold_key(x.n); return F(x.n if x.n.k!='carried' else k,k)
        return Leaf_(tuple(x.values),x.f.n.k)
    def key(l,c): return tuple(c[i] for i in l.order)
    def deepest(l,x):
        "The innermost loop that `x` reads, by number; -1 for none."
        if x in l.deep: return l.deep[x]
        d=-1
        if isinstance(x,Sum):
            for t,_ in x.terms:
                for n,_ in t: d=max(d,l.deepest(n))
        elif x.k=='var': d=x.a[1]
        elif x.k=='acc': d=x.a[1]
        elif x.k=='whole':
            for t,_ in x.a:
                for n,_ in t: d=max(d,l.deepest(n))
        else:
            for y in x.a:
                if isinstance(y,Sum): d=max(d,l.deepest(y))
        l.deep[x]=d; return d
    def gather(l,items,depth):
        "The folds that stand in this scope, what reads what, and the operations that run here."
        items=list(items); at={}; needs=[]; k=0; ops=0; counted=set()
        while k<len(items):
            it=items[k]; k+=1; need=[]; seen=set()
            def walk(x,whole=False):
                nonlocal ops
                if (x,whole) in seen: return
                seen.add((x,whole))
                if not x.free and l.deepest(x)<depth: return
                here=not x.free and l.deepest(x)==depth
                if isinstance(x,Sum):
                    if here and not whole and x not in counted:
                        counted.add(x); ops+=max(len(x.terms)+bool(x.lit)-1,0)
                        for t,q in x.terms:
                            ops+=(abs(q)!=1)
                    for t,_ in x.terms:
                        if here and not whole and t not in counted: counted.add(t); ops+=sum(c for _,c in t)-1
                        for n,_ in t: walk(n,whole)
                    return
                if x.k in FOLDS and not x.free:
                    f=fold_key(x)
                    if l.deepest(x)<depth: return
                    if f not in at: at[f]=len(items); items.append(F(x if x.k!='carried' else f,f))
                    need.append(at[f]); return
                if here and not whole and x not in counted and x.k not in KINDS_BARE and x.k not in('low digit','a sum in a product'):
                    counted.add(x); ops+=max(sum(isinstance(y,Sum) for y in x.a)-1,1) if x.k=='maximum' else 1
                if x.k=='whole':
                    for t,_ in x.a:
                        for n,_ in t: walk(n,True)
                    return
                inner=x.k in('load','low digit','below nought','is nought')
                for y in x.a:
                    if isinstance(y,Sum): walk(y,whole or inner)
            for v in it.reads(): walk(v)
            needs.append(need)
        return items,needs,ops
    def scope(l,items,depth):
        "The least cost of a scope, the choices that have it, and how many choices do."
        key=(tuple(i.id() for i in items),depth)
        if key in l.memo: return l.memo[key]
        l.scopes+=1
        if l.scopes>l.limit: raise Over()
        full,needs,ops=l.gather(items,depth); n=len(full)
        leaves=[i for i in range(n) if not full[i].loops()]; mine=[i for i in range(n) if full[i].loops()]
        base=(Q(sum(not full[i].passes() for i in leaves)),Q(ops+len(leaves)),0); best=None; ways=0
        picks=[full[i].loops() for i in mine]; size=1
        for p in picks: size*=len(p)
        for pick in itertools.product(*picks):
            counts={i:full[i].count(c) for i,c in zip(mine,pick)}; chosen=dict(zip(mine,pick))
            for parts in l.parts(mine,counts,needs,n):
                cost=base; plan=[]; w=1
                for g in parts:
                    c=counts[g[0]]; m=num(c,l.mid); v=mk('var',('D',depth+1,c)); 
                    if not c.terms: COUNT[v]=c.lit
                    l.mid[v]=max((m-1)/2,Q(0))
                    inner=[full[i].inside(chosen[i],c,one(v)) for i in g]
                    x,_,u=l.scope(inner,depth+1); cost=(cost[0]+m*x[0],cost[1]+m*x[1],cost[2]+1+x[2]); w*=u
                    plan.append((tuple(g),tuple(chosen[i] for i in g)))
                    if best is not None and l.key(cost)>l.key(best[0]): break
                else:
                    if best is None or l.key(cost)<l.key(best[0]): best=(cost,plan); ways=w
                    elif l.key(cost)==l.key(best[0]): ways+=w
        if best is None: raise No('a scope that no order of its loops ends')
        l.memo[key]=(best[0],best[1],ways); return l.memo[key]
    def parts(l,mine,counts,needs,n):
        "The ways to share loops where no two loops that are left can be one. The first is the greedy one."
        if len(mine)<2 or len(set(counts.values()))==len(mine): yield [[i] for i in mine]; return
        def reach(groups):
            of={i:k for k,g in enumerate(groups) for i in g}; out=[]
            for g in groups:
                seen=set(); open_=list(g)
                while open_:
                    i=open_.pop()
                    for j in needs[i]:
                        for m in (groups[of[j]] if j in of else [j]):
                            if m not in seen: seen.add(m); open_.append(m)
                out.append(seen)
            return out
        def fits(groups):
            r=reach(groups); return all(not(set(g)&s) for g,s in zip(groups,r))
        found=set(); given=0; tried=0
        def go(k,groups):
            nonlocal given,tried
            if given>=l.most or tried>l.most*20: l.capped=True; return
            if k==len(mine):
                tried+=1
                for a,b in itertools.combinations(range(len(groups)),2):
                    if counts[groups[a][0]] is counts[groups[b][0]] and fits([g for x,g in enumerate(groups) if x not in(a,b)]+[groups[a]+groups[b]]): return
                f=frozenset(map(frozenset,groups))
                if f not in found: found.add(f); given+=1; yield [list(g) for g in groups]
                return
            i=mine[k]
            for g in groups:
                if counts[g[0]] is counts[i]:
                    g.append(i)
                    if fits(groups+[[m] for m in mine[k+1:]]): yield from go(k+1,groups)
                    g.pop()
            groups.append([i]); yield from go(k+1,groups); groups.pop()
        yield from go(0,[])
class F:
    "A fold as the search sees it."
    def __init__(f,n,key): f.key=key; f.n=n; f.p=fold_parts(n.k,n.a if n.k!='carried loop' else n.a) if n.k!='carried loop' else ('carried',None,n.a[1],n.a[0],int(n.a[2].lit),True)
    def id(f): return ('fold',f.key)
    def reads(f):
        k,b,first,c,l,_=f.p; return [first,c]+([b] if b else list(f.n.a[3:]))
    def loops(f):
        if f.p[0]=='carried': return [0]
        l,_=chain(f.n); return [l[j][0] for j in may_lead(l)]
    def count(f,j): return f.p[3] if f.p[0]=='carried' else next(c for l,_,c in chain(f.n)[0] if l==j)
    def inside(f,j,c,v):
        if f.p[0]!='carried': m=leading(f.n,j); k,b,first,_c,l,_=fold_parts(m.k,m.a)
        else: k,b,first,_c,l,_=f.p
        by={mk('trip',(l,)):plus(first,v)}
        if b: return Leaf_((subst(b,by),),f.n.k)
        d=single(v).a[1]
        for i in range((len(f.n.a)-3)//2): by[mk('state',(l,i))]=one(mk('acc',(f.n,d,i)))
        return Leaf_(tuple(subst(x,by) for x in f.n.a[4::2]),'carried')
class Leaf_:
    def __init__(l,values,k): l.values=values; l.k=k
    def id(l): return ('leaf',l.k,l.values)
    def reads(l): return l.values
    def loops(l): return []
    def passes(l):
        "What is added is a sum alone, or a multiple of one."
        x=l.values[0]; return l.k=='sum over trips' and not x.lit and len(x.terms)==1 and len(x.terms[0][0])==1 and x.terms[0][0][0][0].k=='sum over trips' or l.k=='most over trips' and bool(single(x)) and single(x).k=='most over trips'
class St:
    "A store as the search sees it."
    def __init__(s,x): s.x=x
    def id(s): return ('store',s.x.label,s.x.value,tuple(s.x.places),tuple(s.x.runs))
    def reads(s): return s.x.reads()
    def passes(s): return False
    def loops(s):
        r=s.x.runs; ready=[n for n,c,w in r if not c.free and w] or [n for n,c,w in r if not c.free]
        if r and not ready: raise No('a store whose loops wait for each other')
        return ready[:1] if LAYOUT else ready
    def count(s,n): return next(c for m,c,_ in s.x.runs if m is n)
    def inside(s,n,c,v): return St(s.x.at(n,v))
def at(s,n,v):
    by={n:v}; return Store(s.label,subst(s.value,by),[subst(x,by) for x in s.places],[(m,subst(c,by),w) for m,c,w in s.runs if m is not n])
Store.at=at
