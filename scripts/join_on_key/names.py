"names.py OUT PART OF : by name: are the stored body's cuts offered on the written body? And does loops_shared change the written nest?"
from many import *
from piece import work
from emmy.compiler.ir.stmt import written_out,loops_shared
from emmy.compiler.ir.loop.ir import LoopOp
def seen(kk):
    g,n=rootnode(kk); t=n.op.with_io(g,n); s=[x for x in kernel_seams(t) if 'cut' in x.values] if takes_kernel_set_decision(t) else []; return g,n,t,s
if __name__=='__main__':
    part,of=int(sys.argv[2]),int(sys.argv[3]); signal.signal(signal.SIGALRM,late); d=os.path.dirname(sys.argv[1]); done=set()
    for f in __import__('glob').glob(d+'/names.*.jsonl'): done|={json.loads(l)['at'] for l in open(f) if l.endswith('\n')}
    F=[i for i,k in enumerate(doc.kernels) if k.formed and 'body' in R.get(i,{})]; out=open(sys.argv[1],'a'); t0=time.time()
    F=[i for i in F if par[i]]+[i for i in F if not par[i] and rows[i]][::4]
    if not part: print(len(F),flush=True)
    for i in F[part::of]:
        if i in done: continue
        if time.time()-t0>105: print('not all'); break
        k=doc.kernels[i]; r=dict(at=i); signal.alarm(40)
        try:
            g,n,t,s=seen(Kernel(loop_ir=k.loop_ir,formed=True)); kk=with_body(k,named(i)); g2,n2,t2,s2=seen(kk); a=[x.spelling for x in s]; b=[x.spelling for x in s2]
            r.update(stored=a,new=b,rounds=[work(t),work(t2)],grid=[[str(x.extent) for x in y.place.free] for y in (t,t2)],arms=[])
            for q in par[i]:
                if not q.arm or not all(x.startswith('PLACE') and v=='cut' for x,v in q.arm.items()): continue
                want=frozenset(doc.kernels[c].key.key for c in q.children); m=len(q.arm); hit=None
                for ss in itertools.islice(itertools.combinations(s,m),150):
                    try: h=realize(n,ss)
                    except Exception: continue
                    if frozenset(KernelKey.of(x.op.with_io(h,x)).key for x in h.nodes.values() if isinstance(x.op,TileOp))==want: hit=[x.spelling for x in ss]; break
                r['arms'].append(None if hit is None else [hit,all(x in b for x in hit)])
            [bb]=[x.op.body for x in kk.program({}).nodes.values() if isinstance(x.op,LoopOp)]; w=written_out(bb); r['shared']=str(loops_shared(w))!=str(w)
        except TimeoutError: r['error']='late'
        except Exception as e: r['error']=type(e).__name__+' '+str(e)[:160]
        signal.alarm(0); out.write(json.dumps(r)+'\n'); out.flush()
