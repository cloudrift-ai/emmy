"The scheduler's side of a written body: side.py OUT ids...  Lifts the stored and the new body, lists grid, cuts and schedules of each."
import os,sys,json,re,time,signal,copy,traceback
S='/private/tmp/claude-501/s/080588337561/scratchpad/'
os.environ['EMMY_TUNE_DB']=S+'sched/tune-%d.db'%os.getpid(); os.environ['EMMY_GOLDEN_FILE']=''
sys.path[:0]=[S+'sched',S+'w/rec']
import emmy; assert '/scratchpad/sched/' in emmy.__file__
from cost import cost
from emmy.compiler.context import Context
from emmy.compiler.pipeline.search.golden.format import GoldenFile, Kernel
from emmy.compiler.pipeline.passes.tile._row import kernel_offers
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams, realize, full_projection_seams
from emmy.compiler.pipeline.passes.tile.cut import takes_kernel_set_decision
from emmy.compiler.ir.tile.ir import TileOp
P=S+'sched/emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json'
doc=GoldenFile.load(P); ctx=Context.from_target(tuple(doc.compute_cap),gpu_name=doc.gpu_name or None)
A=json.load(open(S+'w/rec/ach1.st.json')); R={r['at']:r for r in json.load(open(os.environ.get('NEW',S+'w/rec/part_ord.json')))}
def named(i):
    a=A[i]; m={'b%s'%l:n for n,l in a['labels'].items() if l is not None}; z={'N%d'%(j+1):n for j,n in enumerate(a['sizes'])}
    return re.sub(r'\b[bN]\d+\b',lambda x:m.get(x[0]) or z.get(x[0]) or x[0],R[i]['body'])
def with_body(k,body):
    w=copy.deepcopy(k.loop_ir); n=[x for x in w['nodes'] if x['op']=='loop']; assert len(n)==1
    n[0]['attrs']['body']=body.rstrip('\n').split('\n') if isinstance(n[0]['attrs']['body'],list) else body
    return Kernel(loop_ir=w,formed=True)
def text(b): return b if isinstance(b,str) else '\n'.join(b.pretty_lines()) if hasattr(b,'pretty_lines') else str(b)
def total(tile):
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    n=[x for x in kernel_row(tile).loop_ir['nodes'] if x['op']=='loop']; b=n[-1]['attrs']['body']; b=b if isinstance(b,str) else '\n'.join(b); return [float(x) for x in cost(b)[:3]],b
def pieces(tile,node,graph,seams):
    g=realize(node,seams); return [x.op.with_io(g,x) for x in g.nodes.values() if isinstance(x.op,TileOp)]
def rootnode(k):
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.dataset.kernel import _lift
    g,_=Run(pipeline=_lift(),ctx=None).resolve(k.program({}),lambda f: next(f.leaves()))
    [n]=[n for n in g.nodes.values() if isinstance(n.op,TileOp)]; return g,n
def offers(t):
    try: return {k:list(v) for _,e in kernel_offers(t,ctx) for k,v in e.items()}
    except Exception as e: return {'ERROR':[type(e).__name__+' '+str(e)[:120]]}
def look(k):
    r={}; t=time.time()
    try: g,n=rootnode(k)
    except Exception as e: return dict(error=type(e).__name__+' '+str(e)[:300])
    tile=n.op.with_io(g,n); r['lift_s']=round(time.time()-t,2); r['identity']=tile.identity_key(with_io=True)
    r['grid']=[(a.name,str(a.extent)) for a in tile.place.free]
    r['cost'],r['kernel']=total(tile)
    from emmy.compiler.ir.tile.ir import TileOp as _
    r['lifted']='\n'.join(str(x) for x in ([tile.loop_body] if not hasattr(tile.loop_body,'pretty') else [tile.loop_body.pretty()]))
    try: r['lifted_cost']=[float(x) for x in cost(r['lifted'])[:3]]
    except Exception as e: r['lifted_cost']=str(e)[:80]
    r['offers']=offers(tile); r['cuts']=[]
    if takes_kernel_set_decision(tile):
        seams=kernel_seams(tile); r['seams']=[(s.spelling,s.values,list(s.outputs),len(s.target.params) if s.target is not None and hasattr(s.target,'params') else None) for s in seams]
        whole=full_projection_seams(tile,[s for s in seams if 'cut' in s.values and not (s.target is not None and s.outputs)])
        for name,ss in [(s.spelling,(s,)) for s in seams if 'cut' in s.values]+([('WHOLE',tuple(whole))] if whole else []):
            try:
                ps=pieces(tile,n,g,ss); r['cuts'].append(dict(at=name,pieces=[dict(identity=p.identity_key(with_io=True),cost=[0,percell(p),0],key=KernelKey.of(p).key,grid=[str(a.extent) for a in p.place.free],offers=offers(p)) for p in ps]))
            except Exception as e: r['cuts'].append(dict(at=name,error=type(e).__name__+' '+str(e)[:200]))
    r['key']=KernelKey.of(tile).key; r['percell']=percell(tile); c,path,ks=least(tile,n,g); r['least']=dict(ops=c,path=path,pieces=[dict(key=KernelKey.of(p).key,ops=percell(p),grid=[str(a.extent) for a in p.place.free],offers=offers(p)) for p in ks])
    r['s']=round(time.time()-t,1); return r
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey
def keyof(t):
    try: k=KernelKey.of(t); return str(getattr(k,'text',None) or getattr(k,'key',None) or k)
    except Exception as e: return 'no key '+type(e).__name__
def cuts_of(tile,n,g):
    if not takes_kernel_set_decision(tile) or tile.placement_decided: return []
    seams=kernel_seams(tile); whole=full_projection_seams(tile,[s for s in seams if 'cut' in s.values and not (s.target is not None and s.outputs)]); out=[]
    for name,ss in [(s.spelling,(s,)) for s in seams if 'cut' in s.values]+([('WHOLE',tuple(whole))] if whole else []):
        try: h=realize(n,ss)
        except Exception: continue
        ps=[(x.op.with_io(h,x),x,h) for x in h.nodes.values() if isinstance(x.op,TileOp)]; out.append((name,ps))
    return out
from cost import ops_of,val
def percell(tile):
    "Operations with every grid cell computing all that it reads: nothing is shared between two cells of the grid."
    try: t=str(tile.loop_body)
    except Exception: return total(tile)[0][1]
    if '\nsub ' in '\n'+t: return total(tile)[0][1]
    grid={a.name:val(str(a.extent),{}) for a in tile.place.free}; st=[]; out=0.
    for l in t.split('\n'):
        if not l.strip(): continue
        d=len(l)-len(l.lstrip()); st=[x for x in st if x[0]<d]; m=re.match(r'\s*for (\w+) in (.*?)\.\.(.*?)(?: step .*)?:$',l)
        if m: at0=lambda e:val(re.sub(r'\b(a|p)\d\w*','0',e.split(' of ')[0]),{}); st.append((d,m[1],max(at0(m[3])-at0(m[2]),1))); continue
        k=ops_of(l)
        if k:
            for _,v,n in st: k*=n
            for v,n in grid.items():
                if v not in [x[1] for x in st]: k*=n
            out+=k
    return out
MEMO={}
def least(tile,n,g,depth=int(os.environ.get('DEPTH','3'))):
    "The least operations a series of cuts reaches, and the kernels it ends with."
    key=(tile.identity_key(with_io=True),depth)
    if key in MEMO: return MEMO[key]
    best=(percell(tile),[],[tile])
    if depth:
        for name,ps in cuts_of(tile,n,g):
            r=[least(p,x,h,depth-1) for p,x,h in ps]; c=sum(x[0] for x in r)
            if c<best[0]*.999: best=(c,[name]+[y for x in r for y in x[1]],[y for x in r for y in x[2]])
    MEMO[key]=best; return best
KEYS={}
def childkeys(i):
    "The golden's own pieces of the kernel, down to the kernels it schedules, by key."
    par={}
    for r in doc.routing: par.setdefault(r.parent,r)
    def down(j,seen=()):
        r=par.get(j)
        if r is None or j in seen: return [j]
        return [x for c in r.children for x in down(c,seen+(j,))]
    return [(j,doc.kernels[j].key.key) for j in down(i)] if i in par else []
def late(*_): raise TimeoutError('late')
if __name__=='__main__':
    signal.signal(signal.SIGALRM,late); out=open(sys.argv[1],'a')
    for i in map(int,sys.argv[2:]):
        k=doc.kernels[i]; r=dict(at=i)
        for side,kk in (('stored',Kernel(loop_ir=k.loop_ir,formed=True)),('new',with_body(k,named(i)))):
            signal.alarm(100)
            try: r[side]=look(kk)
            except TimeoutError: r[side]=dict(error='late')
            except Exception as e: r[side]=dict(error='CRASH '+type(e).__name__+' '+str(e)[:200],trace=traceback.format_exc()[-600:])
            signal.alarm(0)
        r['golden']=childkeys(i)
        out.write(json.dumps(r,default=str)+'\n'); out.flush()
        for s in ('stored','new'):
            x=r[s]; print(i,s,x.get('error') and x['error'][:300] or (x['identity'][:12],x['grid'],'per cell %.3g'%x['percell'],'KEY',x['key'] and x['key'][:8],'keys',len(x['offers']),'cuts',len(x['cuts']),'best one %.3g'%min([sum(p['cost'][1] for p in c['pieces']) for c in x['cuts'] if 'pieces' in c] or [0]),'LEAST %.3g'%x['least']['ops'],len(x['least']['pieces']),x['s']),x.get('trace',''),flush=True)
