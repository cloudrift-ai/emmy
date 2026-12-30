"""true.py OUT PART OF : is a stored row still true? For each measured row, the fold rounds of the stored body and of the body written from its key:
whole (as lifted, each grid cell computing all it reads) and in the Kernel IR that the row's own schedule builds."""
from side import *
import collections
from emmy.compiler.pipeline import CUDA_PASSES,Pipeline
from emmy.compiler.pipeline.search.pins import golden_regime,pinned_knobs,unreproducible_pin_flag
from emmy.compiler.pipeline.search.golden.restamp import isolated_program
from emmy.compiler.pipeline.knob import tuning_knob_items
from emmy.compiler.ir.kernel.ir import KernelOp,tile_cells
B=json.load(open(S+"w/rec/"+os.environ.get("BODIES","bodies9.json"))); SHORT=8
def rounds(text,times):
    "Rounds of folds, operations, and each other kind of statement, times their loops. A trip that a loop's end reads is its first. A fold over a loop of up to 8 trips is written out in the written body, so such a loop does not count for its own fold."
    st=[]; env={}; out=collections.Counter()
    for l in text.split('\n'):
        if not l.strip(): continue
        d=len(l)-len(l.lstrip()); st=[x for x in st if x[0]<d]; m=re.match(r'\s*for (\w+) in (.*?)\.\.(.*?)(?: of .*?)?(?: step (\S+))?(?: window\(.*)?(?: \w+=\S+)*:$',l)
        if m:
            a,b=val(m[2],env),val(m[3],env); s=val(m[4],env) if m[4] else 1; env[m[1]]=0; st.append((d,m[1],max(-(-(b-a)//s),0))); continue
        n=times
        for x in st: n*=x[2]
        m=re.match(r'\s*(?:\w+ )?(\S+) <- (\w+)\(.*\)(?: over (.*))?$',l)
        if m:
            own=[x[2] for x in st if m[3] and x[1] in re.split(r',\s*',m[3])]; long=[x for x in own if x>SHORT]
            if not own or long:
                for x in own: n/= x if x<=SHORT else 1
                out['fold']+=n
            else: out['short fold']+=n
        elif ' = ' in l: out['ops']+=n*max(ops_of(re.sub(r'^\s*(?:let )?(?:const )?(?:[a-z]\w* )?(?=\S+ = )','',l)),0)
        else:
            m=re.match(r'\s*(\w+)\(',l)
            if m: out[m[1]]+=n
    return dict(out)
def of_tile(t):
    n=1
    for a in t.place.free: n*=val(str(a.extent),{})
    names={a.name for a in t.place.free}; x=str(t.loop_body); keep=[]
    # the grid's own loops stand in the body as well: they count once
    return rounds('\n'.join(re.sub(r'(for (\w+) in )(.*):$',lambda m:m[1]+'0..1:' if m[2] in names else m[0],l) for l in x.split('\n')),n)
def run(g,row,upto):
    P=CUDA_PASSES[CUDA_PASSES.index('tile/lift'):CUDA_PASSES.index(upto)+1]
    with pinned_knobs({**golden_regime(doc,[row]),'PLACE':'fuse',**(row.knobs or {})}): return Pipeline.build(P).run(g,ctx=ctx,db=None)
def side(k,row):
    r={}; g=isolated_program(doc,k,row.bindings) if k.ref is not None else k.program(row.bindings)
    o=run(g,row,'tile/lift'); t=[(n,n.op) for n in o.nodes.values() if isinstance(n.op,TileOp)]; r['tiles']=len(t)
    n,op=t[0]; r['whole']=of_tile(op); r['id']=op.with_io(o,n).identity_key(with_io=True); r['grid']=[str(a.extent) for a in op.place.free]
    g=isolated_program(doc,k,row.bindings) if k.ref is not None else k.program(row.bindings)
    try: o=run(g,row,'lowering/kernel')
    except TimeoutError: raise
    except Exception as e: r['no']=type(e).__name__+' '+str(e)[:200]; return r
    ks=[n.op for n in o.nodes.values() if isinstance(n.op,KernelOp)]; r['kernels']=len(ks); r['off']=unreproducible_pin_flag(dict(tuning_knob_items(row.knobs or {})),[dict(x.knobs or {}) for x in ks]); c=collections.Counter()
    for x in ks:
        [tile]=[s for s in x.body.stmts if type(s).__name__=='Tile'] if hasattr(x.body,'stmts') else [s for s in x.body if type(s).__name__=='Tile']; n=1
        for a in tile.axes: n*=val(str(a.extent),{})
        r.setdefault('cells',[]).append(n); c.update(rounds(str(tile),n))
    r['row']=dict(c); r['text']=__import__('hashlib').md5('\n'.join(str(x.body) for x in ks).encode()).hexdigest(); return r
if __name__=='__main__':
    part,of=int(sys.argv[2]),int(sys.argv[3]); signal.signal(signal.SIGALRM,late); M=[i for i,r in enumerate(doc.rows) if r.measurements and str(r.kernel) in B and (not os.environ.get('ROWS') or i in json.load(open(os.environ['ROWS'])))]; done=set()
    import glob
    for f in glob.glob(os.path.dirname(sys.argv[1])+'/true.*.jsonl'): done|={json.loads(l)['row'] for l in open(f) if l.endswith('\n')}
    if not part: print(len(M),'rows',len(done),'done',flush=True)
    out=open(sys.argv[1],'a'); t0=time.time()
    for i in M[part::of]:
        if i in done: continue
        if time.time()-t0>float(os.environ.get('FOR','100')): print('not all'); break
        d_=os.path.dirname(sys.argv[1])+'/tried'; os.makedirs(d_,exist_ok=True)
        if os.path.exists(f'{d_}/{i}'): out.write(json.dumps(dict(row=i,at=doc.rows[i].kernel,name=doc.rows[i].name,us=0,stored=dict(error='late'),new=dict(error='late')))+'\n'); out.flush(); continue
        open(f'{d_}/{i}','w').close(); row=doc.rows[i]; k=doc.kernels[row.kernel]; r=dict(row=i,at=row.kernel,name=row.name,us=row.measurements.emmy_us)
        for s,kk in (('stored',k),('new',with_body(k,B[str(row.kernel)]['body']))):
            signal.alarm(int(os.environ.get("SECS","12"))); t=time.time()
            try: r[s]=side(kk,row)
            except TimeoutError: r[s]=dict(error='late')
            except Exception as e: r[s]=dict(error=type(e).__name__+' '+str(e)[:200])
            signal.alarm(0); r[s]['s']=round(time.time()-t,1)
        out.write(json.dumps(r)+'\n'); out.flush()
