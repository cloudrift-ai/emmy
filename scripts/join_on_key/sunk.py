"""Writes a nest in which a sum may stand in a loop that it does not read, if it shares a loop there and the nest has fewer loops (`fewest.py`).
sunk.py KEYS ids... : loops without and with it, and whether the body comes back with its key."""
import json,sys
import fewest as Fw, write as W, least as M
from fewest import *
class Sunk(Fw.Fewest):
    def __init__(l,order=(2,),limit=4000,most=60): super().__init__(order,limit,most,True); l.now=[frozenset()]
    def full_id(l,i): return i.id()
class PutSunk(W.Put):
    late=frozenset(); skip=frozenset(); plan_=None
    def scope(p,items):
        items=list(items); l=p.least; depth=len(p.blocks)-2; seen=[l.of(i) for i in items]
        cost,(sk,plan),w=l.scope(seen,depth,p.late); skip=frozenset(sk); full,_,_=l.collect(seen,depth,p.late,skip)
        given=len(items); at={}; needs=[]; k=0
        while k<len(items):
            it=items[k]; k+=1; need=[]; met=set()
            def walk(x):
                if x in met: return
                met.add(x)
                if isinstance(x,Sum):
                    for t,_ in x.terms:
                        for n,_ in t: walk(n)
                    return
                if x.k in FOLDS and p.bound(x.free):
                    f=fold_key(x)
                    if f in p.acc: return
                    if f in skip:
                        for y in Fold(x).reads(): walk(y)
                        return
                    if f not in at: at[f]=len(items); items.append(Fold(x))
                    items[at[f]].asked(x); need.append(at[f]); return
                if x.k=='whole':
                    for t,_ in x.a:
                        for n,_ in t: walk(n)
                    return
                for y in x.a:
                    if isinstance(y,Sum): walk(y)
            for v in it.reads(): walk(v)
            needs.append(need)
        seen=[l.of(i) for i in items]; pos={s.id():i for i,s in enumerate(seen)}; assert len(pos)==len(seen),'two of one name'
        groups=[]; of={}
        for m,c in plan:
            m=[(pos[x],y) for x,y in zip(m,c) if x in pos]
            if m: groups.append(m)
        held={i for g in groups for i,_ in g}
        for i in range(len(items)):
            if i not in held: groups.append([(i,seen[i].loops()[0] if seen[i].loops() else None)])
        for g,m in enumerate(groups):
            for i,_ in m: of[i]=g
        done=set(); left=list(range(len(groups))); before=p.late
        while left:
            g=next(g for g in left if all(of[j]==g or of[j] in done for i,_ in groups[g] for j in needs[i])); left.remove(g); done.add(g); m=groups[g]
            if m[0][1] is None: items[m[0][0]].put(p); continue
            p.late=skip; p.loop([items[i] for i,_ in m],[c for _,c in m]); p.late=before
def write(text,least=None):
    old=W.Put; W.Put=PutSunk
    try: return W.write(text,least or Sunk())
    finally: W.Put=old
if __name__=='__main__':
    from cost import cost
    from rt import keyall,bufs
    A=json.load(open(sys.argv[1]))
    for i in map(int,sys.argv[2:]):
        t=A[i]['text']; a=W.write(t,M.Least((2,))).text(); b=write(t).text(); k=keyall([dict(body=b,buffers=bufs(t))])[0]
        print(i,'loops',cost(a)[2],'->',cost(b)[2],'SAME' if k.get('text')==t else k.get('refused') or 'OTHER',flush=True)
        if len(sys.argv)==3: print(b)
