"Why the golden's pieces do not come out: the pieces of the stored cut, and the nearest cut of the new body."
from many import *
import difflib
def cutsof(kk,m):
    g,n=rootnode(kk); t=n.op.with_io(g,n); seams=[s for s in kernel_seams(t) if 'cut' in s.values]; out=[]
    for ss in itertools.islice(itertools.combinations(seams,m),150):
        try: h=realize(n,ss)
        except Exception as e: continue
        ps=[x.op.with_io(h,x) for x in h.nodes.values() if isinstance(x.op,TileOp)]; out.append(([s.spelling for s in ss],[(KernelKey.of(p).key,p) for p in ps]))
    return out
for i in map(int,sys.argv[1:]):
    k=doc.kernels[i]; r=[r for r in par[i] if all(x.startswith('PLACE') for x in r.arm)][0]; want=frozenset(doc.kernels[c].key.key for c in r.children); m=len(r.arm)
    A=cutsof(Kernel(loop_ir=k.loop_ir,formed=True),m); B=cutsof(with_body(k,named(i)),m)
    print('=====',i,'cuts stored',len(A),'new',len(B)); a=[x for x in A if frozenset(y for y,_ in x[1])==want]
    if not a: print('stored gives none'); continue
    b=max(B,key=lambda x:(len(want&{y for y,_ in x[1]}),-abs(sum(percell(p) for _,p in x[1])-sum(percell(p) for _,p in a[0][1])))) if B else None
    for nm,x in (('STORED',a[0]),('NEW',b)):
        if x is None: continue
        print('--',nm,x[0])
        for y,p in x[1]: print('  piece',y and y[:8],y in want,[str(q.extent) for q in p.place.free],'%.3g'%percell(p)); print('\n'.join('      '+l for l in str(p.loop_body).split('\n')[:int(os.environ.get('LINES','30'))]))
