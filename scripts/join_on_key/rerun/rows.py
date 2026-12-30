"""Is a stored row still true? For each measured row, the fold rounds of the stored body and of the body written from its key: whole (as lifted, each grid
cell computing all that it reads) and in the Kernel IR that the row's own schedule builds."""
import json,re,os,copy,time,signal,collections
from cost import val,ops_of
import rerun
def ready():
    global doc,ctx,B,TileOp,Kernel,KernelOp,CUDA_PASSES,Pipeline,golden_regime,pinned_knobs,unreproducible_pin_flag,isolated_program,tuning_knob_items
    import emmy; assert os.path.realpath(emmy.__file__).startswith(os.path.realpath(rerun.settings()['checkout'])),emmy.__file__
    from emmy.compiler.context import Context
    from emmy.compiler.pipeline.search.golden.format import GoldenFile,Kernel
    from emmy.compiler.ir.tile.ir import TileOp
    from emmy.compiler.ir.kernel.ir import KernelOp
    from emmy.compiler.pipeline import CUDA_PASSES,Pipeline
    from emmy.compiler.pipeline.search.pins import golden_regime,pinned_knobs,unreproducible_pin_flag
    from emmy.compiler.pipeline.search.golden.restamp import isolated_program
    from emmy.compiler.pipeline.knob import tuning_knob_items
    doc=GoldenFile.load(rerun.settings()['golden']); ctx=Context.from_target(tuple(doc.compute_cap),gpu_name=doc.gpu_name or None); B=json.load(open(rerun.path('named.json')))
def measured(good): return [i for i,r in enumerate(json.load(open(rerun.settings()['golden']))['rows']) if r.get('measurements') and r['kernel'] in good]
def with_body(k,body):
    w=copy.deepcopy(k.loop_ir); [n]=[x for x in w['nodes'] if x['op']=='loop']; n['attrs']['body']=body.rstrip('\n').split('\n') if isinstance(n['attrs']['body'],list) else body; return Kernel(loop_ir=w,formed=True)
def late(*_): raise TimeoutError
SHORT=8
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
def both(a):
    i=a[0]; row=doc.rows[i]; k=doc.kernels[row.kernel]; r=dict(kernel=row.kernel,name=row.name); signal.signal(signal.SIGALRM,late)
    for s,kk in (('stored',k),('new',with_body(k,B[str(row.kernel)]['body']))):
        signal.alarm(int(os.environ.get('SECS','14')))
        try: r[s]=side(kk,row)
        except TimeoutError: r[s]=dict(error='late')
        except Exception as e: r[s]=dict(error=type(e).__name__+' '+str(e)[:200])
        signal.alarm(0)
    return r
def st(x): return 'late' if x.get('error')=='late' else 'error' if x.get('error') else 'does not resolve' if x.get('no') else 'other knobs' if x.get('off') else 'ok'
def work(c): return sum(v for k,v in c.items() if k=='fold' or k.startswith('Mma') or 'gmma' in k)
def rel(a,b):
    if a==b: return 'same'
    if not a or not b: return 'one has none'
    return 'same' if abs(b/a-1)<.02 else 'more' if b>a else 'fewer'
def report():
    R=rerun.lines('rows.jsonl'); C=collections.defaultdict(list); T=collections.defaultdict(list); n=sum(bool(r.get('measurements')) for r in json.load(open(rerun.settings()['golden']))['rows'])
    for r in R:
        if 'stored' not in r: r.update(stored=dict(error='late'),new=dict(error='late'),kernel=None)
        a,b=r['stored'],r['new']; w=rel(a['whole'].get('fold',0),b['whole'].get('fold',0)) if 'whole' in a and 'whole' in b else '?'; s=rel(work(a['row']),work(b['row'])) if 'row' in a and 'row' in b else '?'
        C[f"stored {st(a)}; written {st(b)}; rounds whole {w}, under the row {s}"].append(r['at'])
        if st(a)=='ok': T[r['kernel']].append(st(b)=='ok' and w==s=='same')
    print('ROWS STILL TRUE',sum(sum(v) for v in T.values()),'of',sum(map(len,T.values())),'that the stored body replays;',n,'measured; kernels',sum(map(all,T.values())),'of',len(T))
    for k,v in sorted(C.items(),key=lambda x:-len(x[1])): print(f'{len(v):6d}  {k}',v[:6])
