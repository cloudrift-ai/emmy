"eq.py OUT ids : golden pieces that the new body does not give by key: do they give the same numbers as the piece the new body gives?"
from many import *
sys.path.insert(0,S+'w'); import run6
from emmy.compiler.pipeline.search.dataset.kernel import _identity_body, buffer_types
def info(p):
    b=p.loop_body; t=buffer_types(p,_identity_body(p)); f=lambda z:int(str(z)) if str(z).isdigit() else str(z)
    return str(b)+'\n',{n:(d if isinstance(d,str) else str(getattr(d,'name',d))) for n,(d,_) in t.items()},{n:[f(z) for z in s] for n,(_,s) in t.items()}
def arms2(kk,m):
    g,n=rootnode(kk); t=n.op.with_io(g,n); seams=[s for s in kernel_seams(t) if 'cut' in s.values] if takes_kernel_set_decision(t) else []; out=[]
    for ss in itertools.islice(itertools.combinations(seams,m),150):
        try: h=realize(n,ss)
        except Exception: continue
        out.append([(KernelKey.of(p).key,p) for p in (x.op.with_io(h,x) for x in h.nodes.values() if isinstance(x.op,TileOp))])
    return out
outs=lambda b:set(re.findall(r'^\s*([\w~.]+)\[.*?\] = ',b,re.M))
def pair(i,x,y):
    (bx,tx,sx),(by,ty,sy)=info(x),info(y); X,Y=list(tx),list(ty)
    if len(X)!=len(Y): return 'other buffers'
    m={n:n for n in X if n in ty}; rx=[n for n in X if n not in m]; ry=[n for n in Y if n not in m.values()]
    if len(rx)!=len(ry): return 'other buffers'
    for n in rx:
        c=[z for z in ry if z not in m.values() and ty[z]==tx[n] and (z in outs(by))==(n in outs(bx))]
        if not c: return 'other buffers'
        m[n]=c[0]
    if any(sx[a]!=sy[b] for a,b in m.items()): return 'a workspace of another shape' if all(sorted(map(str,sx[a]))==sorted(map(str,sy[b])) or sx[a]==sy[b] for a,b in m.items()) else 'other shapes'
    lab={n:j+1 for j,n in enumerate(X)}; back={b:'b%d'%lab[a] for a,b in m.items()}
    nb=re.sub(r'(?<![\w.])([A-Za-z_][\w.]*)(?=\[)',lambda q:back.get(q[1],q[1]),by)
    os.makedirs('cc',exist_ok=True); return ' '.join(map(str,run6.go((i,dict(body=bx,buffers=tx,shapes=sx),nb,lab,20))[1:2]))
if __name__=='__main__':
    out=open(sys.argv[1],'a'); t0=time.time(); done={json.loads(l)['at'] for l in open(sys.argv[1])}
    for i in map(int,sys.argv[2:]):
        if i in done: continue
        if time.time()-t0>100: print('not all'); break
        k=doc.kernels[i]; res=[]
        signal.signal(signal.SIGALRM,late); signal.alarm(60)
        try:
            for r in par[i]:
                if not all(x.startswith('PLACE') and v=='cut' for x,v in r.arm.items()): continue
                want=frozenset(doc.kernels[c].key.key for c in r.children); m=len(r.arm)
                A=[a for a in arms2(Kernel(loop_ir=k.loop_ir,formed=True),m) if frozenset(x for x,_ in a)==want]; B=arms2(with_body(k,named(i)),m)
                if not A or any(frozenset(x for x,_ in b)==want for b in B): continue
                if not B: res.append(['no cut offered']); continue
                best=None
                for b in B:
                    got={x for x,_ in b}; ps=[(x,p) for x,p in A[0] if x not in got]; qs=[(y,q) for y,q in b if y not in want]
                    if len(ps)!=len(qs): v=['other pieces']
                    else: v=[pair(i,p,q) for (_,p),(_,q) in zip(ps,qs)]
                    s=sum(z.startswith('the same') for z in v)-(len(v))
                    if best is None or s>best[0]: best=(s,v)
                    if s==0: break
                res.append(best[1])
        except TimeoutError: res.append(['late'])
        except Exception as e: res.append(['ERR '+type(e).__name__+' '+str(e)[:100]])
        signal.alarm(0)
        out.write(json.dumps(dict(at=i,res=res))+'\n'); out.flush(); print(i,res,flush=True)
