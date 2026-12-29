"""The fewest loops of any nest that fits a key's text. As `least.py`, with one more choice: a fold may be put off to a loop that it does not
read, where all that read it stand, if it can share a loop there. It is then computed again on each trip of that loop, and that costs nothing here."""
import itertools
import least as M
from least import *
class Fewest(M.Least):
    def __init__(l,order=(2,0),limit=4000,most=60,sink=True): super().__init__(order,limit,most); l.sink=sink; l.has_={}; l.cin={}
    def has(l,x,late):
        k=(x,late)
        if k in l.has_: return l.has_[k]
        l.has_[k]=False
        if isinstance(x,Sum): r=any(l.has(n,late) for t,_ in x.terms for n,_ in t)
        elif x.k in FOLDS and not x.free and fold_key(x) in late: r=True
        elif x.k=='whole': r=any(l.has(n,late) for t,_ in x.a for n,_ in t)
        else: r=any(l.has(y,late) for y in x.a if isinstance(y,Sum))
        l.has_[k]=r; return r
    def within(l,x):
        "The counts of all loops of a value."
        if x in l.cin: return l.cin[x]
        l.cin[x]=frozenset()
        if isinstance(x,Sum): r=frozenset().union(*[l.within(n) for t,_ in x.terms for n,_ in t])
        elif x.k=='whole': r=frozenset().union(*[l.within(n) for t,_ in x.a for n,_ in t])
        else:
            r=frozenset().union(*[l.within(y) for y in x.a if isinstance(y,Sum)])
            if x.k in FOLDS: r|={fold_parts(x.k,x.a)[3]} if x.k!='carried' else frozenset()
        l.cin[x]=r; return r
    def collect(l,items,depth,late,skip):
        items=list(items); at={}; needs=[]; off=[]; k=0
        while k<len(items):
            it=items[k]; k+=1; need=[]; seen=set(); put=set()
            def walk(x):
                if x in seen: return
                seen.add(x)
                if not x.free and l.deepest(x)<depth and not(late and l.has(x,late)): return
                if isinstance(x,Sum):
                    for t,_ in x.terms:
                        for n,_ in t: walk(n)
                    return
                if x.k in FOLDS and not x.free:
                    f=fold_key(x)
                    if l.deepest(x)<depth and f not in late:
                        return
                    if f in skip:
                        put.add(f)
                        for y in F(x if x.k!='carried' else f,f).reads(): walk(y)
                        return
                    if f not in at: at[f]=len(items); items.append(F(x if x.k!='carried' else f,f))
                    need.append(at[f]); return
                if x.k=='whole':
                    for t,_ in x.a:
                        for n,_ in t: walk(n)
                    return
                for y in x.a:
                    if isinstance(y,Sum): walk(y)
            for v in it.reads(): walk(v)
            needs.append(need); off.append(put)
        return items,needs,off
    def scope(l,items,depth,late=frozenset()):
        key=(tuple(i.id() for i in items),depth,late)
        if key in l.memo: return l.memo[key]
        l.scopes+=1
        if l.scopes>l.limit: raise Over()
        full,needs,_=l.collect(items,depth,late,frozenset()); cand=[]
        if l.sink:
            for j,f in enumerate(full):
                if not isinstance(f,F) or f.p[0]=='carried': continue
                readers=[i for i in range(len(full)) if j in needs[i]]
                if not readers or any(not full[i].loops() for i in readers): continue
                own={f.count(c) for c in f.loops()}
                if any(own&frozenset().union(*[l.within(v) for v in full[i].reads()],*([] if not isinstance(full[i],St) else [{c for _,c,_ in full[i].x.runs}])) for i in readers): cand.append(f.key)
            if len(cand)>5: l.capped=True; cand=cand[:5]
        best=None; ways=0
        for r in range(len(cand)+1):
            for sk in itertools.combinations(cand,r):
                skip=frozenset(sk); its,nd,off=(full,needs,None) if not sk else l.collect(items,depth,late,skip)
                if sk and any(o and not its[i].loops() for i,o in enumerate(off)): continue
                n=len(its); leaves=[i for i in range(n) if not its[i].loops()]; mine=[i for i in range(n) if its[i].loops()]
                base=(Q(sum(not its[i].passes() for i in leaves)),Q(0),0)
                for pick in itertools.product(*[its[i].loops() for i in mine]):
                    counts={i:its[i].count(c) for i,c in zip(mine,pick)}; chosen=dict(zip(mine,pick))
                    for parts in l.parts(mine,counts,nd,n):
                        cost=base; w=1; plan=[]
                        for g in parts:
                            c=counts[g[0]]; m=num(c,l.mid); v=mk('var',('D',depth+1,c))
                            if not c.terms: COUNT[v]=c.lit
                            l.mid[v]=max((m-1)/2,Q(0))
                            x,_,u=l.scope([its[i].inside(chosen[i],c,one(v)) for i in g],depth+1,skip); cost=(cost[0]+m*x[0],Q(0),cost[2]+1+x[2]); w*=u; plan.append((tuple(its[i].id()[:2] for i in g),tuple(chosen[i] for i in g)))
                            if best is not None and l.key(cost)>l.key(best[0]): break
                        else:
                            if best is None or l.key(cost)<l.key(best[0]): best=(cost,(sk,plan)); ways=w
                            elif l.key(cost)==l.key(best[0]): ways+=w
        if best is None: raise No('a scope that no order of its loops ends')
        l.memo[key]=(best[0],best[1],ways); return l.memo[key]
def stores_of(text,find=[None]):
    "The stores of a text as the search takes them: caught where the writer hands them over."
    class Got(Exception): pass
    class Catch(M.Least):
        def scope(l,items,depth): raise Got(items)
    try: W.write(text,Catch((2,0)))
    except Got as g: return g.args[0]
def ask(a):
    import signal,time
    def late(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,late); i,t=a; out=dict(at=i)
    for name,o,s in (('first',(2,),False),('plain',(2,0),False),('sunk',(2,0),True)):
        signal.alarm(30); t0=time.time()
        try: st=stores_of(t); l=Fewest(o,sink=s); c,_,w=l.scope(st,-1); out[name]=[float(c[2]),float(c[0]),w,l.capped,round(time.time()-t0,3)]
        except Over: out[name]='over'
        except TimeoutError: out[name]='late'
        except No as e: out[name]='no '+str(e)[:40]
        finally: signal.alarm(0)
    return out
if __name__=='__main__':
    import json,multiprocessing as mp,sys
    T=json.load(open('stored-texts.json')); R=[json.loads(l) for l in open('meas3.jsonl')]; ids=[r['at'] for r in R if 'vlw' in r and not r['recur']][::int(sys.argv[1])]
    with mp.Pool(5) as p, open('fewest.jsonl','w') as f:
        for r in p.imap_unordered(ask,[(i,T[i]['text']) for i in ids]): f.write(json.dumps(r)+'\n'); f.flush()
