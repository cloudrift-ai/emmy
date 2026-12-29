"""Can a stored cut be found by the key of what its pieces compute? A parent and one of its pieces are put in one text, so that both hold
the same loads. A piece is found where its value is a part of one of the parent's: some factors of a term, with its coordinates
at some trips of the parent."""
import json,re,sys,collections,itertools
import write as W
from write import *
from keyall import keyall
D=json.load(open(sys.argv[1])); K=[json.loads(l) for l in open('kernels.jsonl')]; c=collections.Counter(); ks=[]; at=[]; done=set()
def split(b):
    subs={};main=[];cur=main
    for l in b.rstrip().split('\n'):
        m=re.match(r'sub (\w+)\(',l)
        if m: cur=subs[m[1]]=[]
        elif l and not l.startswith(' '): cur=main
        cur.append(l)
    return subs,main
for r in D['routing']:
    if not any(k.startswith('PLACE@') for k in r['arm']): continue
    p=r['parent']; made={o for x in r['children'] for o in re.findall(r'^\s*([\w~]+)\[.*?\] = ',K[x]['body'],re.M)}
    pout=set(re.findall(r'^\s*([\w~]+)\[.*?\] = ',K[p]['body'],re.M))
    for x in r['children']:
        if (p,x) in done: continue
        done.add((p,x)); out=set(re.findall(r'^\s*([\w~]+)\[.*?\] = ',K[x]['body'],re.M)); reads=set(re.findall(r'load ([\w~]+)\[',K[x]['body']))
        if out&pout: c['the reader of the pieces, or an output region']+=1; continue
        if not reads<=set(K[p]['buffers']): c['reads another piece']+=1; continue
        s1,m1=split(K[p]['body']); s2,m2=split(K[x]['body']); up=lambda ls:[re.sub(r'\b((?:in|v|acc|a)\d+)\b',r'\1',l) for l in ls]
        ren=lambda l:re.sub(r'\b(in|v|acc|a)(\d+)\b',lambda m:m[1]+str(int(m[2])+5000),l)
        body=[l for s in {**s2,**s1}.values() for l in s]+m1+[ren(l) for l in m2]
        ks.append(dict(body='\n'.join(body)+'\n',buffers={**K[p]['buffers'],**{o:K[x]['buffers'][o] for o in out}},shapes={**K[p]['shapes'],**{o:K[x]['shapes'][o] for o in out}})); at.append((p,x,out))
A=keyall(ks,tag='c'); bad=[]
OF={'t':'trip','c':'coordinate'}
def terms_of(xs):
    "Each term of each value, with the terms of the values within."
    seen=set(); out=[]; open_=list(xs)
    while open_:
        x=open_.pop()
        if x in seen: continue
        seen.add(x)
        if isinstance(x,Sum): out+=[t for t,_ in x.terms]; open_+=[n for t,_ in x.terms for n,_ in t]
        elif x.k=='whole': open_+=[n for t,_ in x.a for n,_ in t]
        else: open_+=[y for y in x.a if isinstance(y,Sum)]
    return out
def shape(n,seen=None):
    "A hash of a node with all trips one: what it must share with the other."
    fs=[a for a in n.free if a[0] in 'tc']; by={m:one(mk('trip',(10**6,))) for a in fs for m in ALL.get(a,())}
    return named_by_height(mk('sum over trips',(rebuild_node(n,by,{},None),lit(1),lit(999)))).h
def named(ns,order):
    by={m:one(mk('trip',(10**6+i,))) for i,a in enumerate(order) for m in ALL.get(a,())}
    return sorted(named_by_height(mk('sum over trips',(rebuild_node(n,by,{},None),lit(1),lit(999)))).h for n in ns)
JOIN={}
def inner(n):
    seen=set(); open_=[n]
    while open_:
        m=open_.pop()
        for y in m.a:
            for s in ([y] if isinstance(y,Sum) else []):
                if s in seen: continue
                seen.add(s); open_+=[u for t,_ in s.terms for u,_ in t]
            if m.k=='whole' and not isinstance(y,Sum): open_+=[u for u,_ in y[0]]
    return seen
def joined(n):
    "`n` with two free trips that it reads in one combination alone, `c*a + b`, one trip."
    if n in JOIN: return JOIN[n]
    out=n
    while True:
        fr={a for a in out.free if a[0] in 'tc'}; step=None
        if len(fr)<2: break
        rs=set()
        for s in inner(out):
            co=[(t[0][0],q) for t,q in s.terms if len(t)==1 and t[0][1]==1 and t[0][0].k in('trip','coordinate') and (OWN[t[0][0].k],t[0][0].a[0]) in fr]
            rs|={(u,v,q/w) for u,q in co for v,w in co if u is not v and q/w>1 and (q/w).denominator==1}
        for u,v,q in sorted(rs,key=lambda r:(-r[2],str(r[0].a),str(r[1].a))):
            au,av=[(OWN[z.k],z.a[0]) for z in (u,v)]
            new=single(rebuild(one(out),{m:plus(one(v),scale(one(u),-q)) for m in ALL.get(av,())},{},None))
            if new is not None and au not in new.free: step=new; break
        if step is None: break
        out=step; W_JOIN[0]+=1
    JOIN[n]=out; return out
W_JOIN=[0]
for (p,x,out),a,k in zip(at,A,ks):
    if 'refused' in a: c['no key with the piece beside: '+a['refused'][:46]]+=1; continue
    try:
        reset(); COUNT.clear(); bufs,stores=parse(a['text']); back=Back(at_most); memo={}
        ss=[Store.of(l,back.value(v,memo),[(back.value(u,memo),back.value(w,memo),[(q,back.value(z,memo)) for q,z in r]) for u,w,r in d],[tuple(back.value(y,memo) for y in t) for t in lo]) for l,v,d,lo in stores]
        ALL={}; JOIN.clear()
        for n in list(NODES.values()):
            if n.k in('trip','coordinate'): ALL.setdefault((OWN[n.k],n.a[0]),[]).append(n)
        want=[tuple(['x'.join(str(z) if isinstance(z,int) else '?' for z in k['shapes'][o]),k['buffers'][o]]) for o in out]; ok=0
        mine=[i for i,s in enumerate(ss) if (bufs[s.label][1],bufs[s.label][0]) in want]
        for i in mine:
            v=ss[i].value
            if len(v.terms)!=1 or v.lit: 
                n=mk('a sum in a product',(v,)); facs=[n]; coef=1
                pool=[t for t in terms_of([s.value for j,s in enumerate(ss) if j!=i])]+[((mk('a sum in a product',(y,)),1),) for y in list(SUMS.values()) if len(y.terms)==len(v.terms) and y.lit==v.lit]
            else: facs=[n for n,q in v.terms[0][0] for _ in range(q)]; pool=terms_of([s.value for j,s in enumerate(ss) if j!=i])
            need=collections.Counter(shape(n) for n in facs); free=sorted({a for n in facs for a in n.free if a[0] in 'tc'},key=str)
            facs=[joined(n) for n in facs]; need=collections.Counter(shape(n) for n in facs); free=sorted({a for n in facs for a in n.free if a[0] in 'tc'},key=str)
            hit=False
            for t in pool:
                have=[joined(n) for n,q in t for _ in range(q)]
                if len(have)<len(facs) : continue
                hs=[shape(n) for n in have]
                if need-collections.Counter(hs): continue
                cand=[n for n,h in zip(have,hs) if h in need]
                for sub in itertools.islice(itertools.combinations(cand,len(facs)),20):
                    fr=sorted({a for n in sub for a in n.free if a[0] in 'tc'},key=str)
                    if len(fr)!=len(free) or len(free)>6: continue
                    base=named(facs,free)
                    if any(named(sub,o)==base for o in itertools.permutations(fr)): hit=True; break
                if hit: break
            ok+=hit
        c['found' if ok>=len(out) else 'not found']+=1
        if ok<len(out): bad.append((len(k['body']),p,x))
    except No as e: c['text not read: '+str(e)[:40]]+=1
print(len(done)); [print(n,k) for k,n in c.most_common()]; print(sorted(bad)[:20])
