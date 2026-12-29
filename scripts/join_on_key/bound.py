"""The least trips any nest of a key can take, read from the key alone: each fold once for each value of the trips it reads, each stored cell once.
A nest with that many trips is tight: no trip is idle and none is done again."""
import json,sys
import write as W
from write import *
from least import num
def bound(text):
    reset(); COUNT.clear(); bufs,stores=parse(text); back=Back(at_most); memo={}
    stores=[(l,back.value(v,memo),[(back.value(a,memo),back.value(b,memo),[(q,back.value(c,memo)) for q,c in r]) for a,b,r in d],[tuple(back.value(x,memo) for x in t) for t in lo]) for l,v,d,lo in stores]
    total=Q(0); met={}
    for st in (Store.of(*s) for s in stores):
        env={}
        for n,c,_ in st.runs: env[(OWN[n.k],n.a[0])]=(n,num(c,{m:(x-1)/2 for m,x in env.values()}))
        t=Q(1)
        for _,x in env.values(): t*=x
        total+=t; seen=set()
        def walk(x,env):
            k=(x,tuple(sorted((str(a),str(env[a][1]),env[a][0].id) for a in x.free if a in env)))
            if k in seen: return
            seen.add(k)
            if isinstance(x,Sum):
                for t,_ in x.terms:
                    for n,_ in t: walk(n,env)
                return
            if x.k=='whole':
                for t,_ in x.a:
                    for n,_ in t: walk(n,env)
                return
            if x.k in FOLDS:
                mid={m:(c-1)/2 for m,c in env.values()}
                _,b,f,c,l,_=fold_parts(x.k,x.a); own=num(c,mid); inner=dict(env); inner[('t',l)]=(mk('trip',(l,)),own); inner[('z',l)]=(mk('trip',(l,)),Q(1))
                passes=b is not None and len(b.terms)==1 and not b.lit and len(b.terms[0][0])==1 and b.terms[0][0][0][0].k==x.k
                if not passes:
                    free=[a for a in x.free if a in env and a[0]!='z']
                    # the same sum read at other trips is one: the trips it reads by what they do in it
                    if x.k!='carried':
                        def mark(a): return named_by_height(rebuild_node(x,{env[q][0]:one(mk('trip',(10**6+(q!=a),))) for q in free},{},None).terms[0][0][0][0]).h
                        order=sorted(free,key=lambda a:(env[a][1],mark(a))); key=named_by_height(rebuild_node(x,{env[a][0]:one(mk('trip',(10**6+i,))) for i,a in enumerate(order)},{},None).terms[0][0][0][0])
                    else: key=fold_key(x)
                    n=own
                    for a in free: n*=env[a][1]
                    met[key]=max(met.get(key,Q(0)),n)
                for y in ([b] if b else x.a[3:]):
                    if isinstance(y,Sum): walk(y,inner)
                walk(f,env); walk(c,env); return
            for y in x.a:
                if isinstance(y,Sum): walk(y,env)
        for y in st.reads(): walk(y,env)
    return total+sum(met.values())
if __name__=='__main__':
    import multiprocessing as mp
    T=json.load(open('stored-texts.json'))
    for i in map(int,sys.argv[1:]): print(i,float(bound(T[i]['text'])))
