"Stored against written, many kernels: many.py OUT PART OF. By key: do the golden's own pieces come out of a cut of each body?"
import itertools
from side import *
R.update({r['at']:r for r in json.load(open(S+'w/rec/full_%s.json'%os.environ.get('WHICH','free')))})
par=collections=None
import collections
par=collections.defaultdict(list); [par[r.parent].append(r) for r in doc.routing]
rows=collections.defaultdict(list); [rows[r.kernel].append(r) for r in doc.rows]
def arms(tile,n,g,m):
    seams=[s for s in kernel_seams(tile) if 'cut' in s.values] if takes_kernel_set_decision(tile) else []; out=[]
    for ss in itertools.islice(itertools.combinations(seams,m),150):
        try: h=realize(n,ss)
        except Exception: continue
        out.append(frozenset(KernelKey.of(x.op.with_io(h,x)).key for x in h.nodes.values() if isinstance(x.op,TileOp)))
    return out
def one(kk,routes,side='stored'):
    g,n=rootnode(kk); t=n.op.with_io(g,n); r=dict(identity=t.identity_key(with_io=True),grid=[str(a.extent) for a in t.place.free],offers=offers(t),percell=percell(t),routes=[])
    big=lambda o,w:any(k.startswith(w) and len(v)>1 for k,v in o.items()); tw=lambda o:any('twist' in k for k in o)
    r['tile']=big(r['offers'],'TILE'); r['twist']=tw(r['offers'])
    if side=='new' and not r['tile'] and takes_kernel_set_decision(t):
        # does one cut, or two, give a kernel that offers a product's TILE
        for name,ps in cuts_of(t,n,g):
            if any(big(offers(p),'TILE') for p,_,_ in ps): r['tile_after']=1; break
        else:
            for name,ps in cuts_of(t,n,g)[:12]:
                if any(any(big(offers(q),'TILE') for q,_,_ in qs) for p,x,h in ps for _,qs in cuts_of(p,x,h)[:12]): r['tile_after']=2; break
    for m,want in routes:
        a=arms(t,n,g,m); r['routes'].append(['all' if want in a else 'some' if any(w in x for w in want for x in a) else 'none',len(a)])
    return r
if __name__=='__main__':
    part,of=int(sys.argv[2]),int(sys.argv[3]); signal.signal(signal.SIGALRM,late)
    F=[i for i,k in enumerate(doc.kernels) if k.formed and 'body' in R.get(i,{})]; C=[i for i in F if any(any(k.startswith('PLACE') for k in r.arm) for r in par[i])]; O=[i for i in F if i not in set(C) and rows[i]][::int(os.environ.get('STEP','8'))]
    if not part: print('formed and written',len(F),'with a stored cut',len(C),'others taken',len(O),flush=True)
    done=set()
    for f in __import__('glob').glob(os.path.dirname(sys.argv[1])+'/many.*.jsonl'): done|={json.loads(l)['at'] for l in open(f) if l.endswith('\n')}
    import glob; HAVE={}
    if 1:
        for f in glob.glob('have/*.jsonl'):
            for l in open(f):
                x=json.loads(l); HAVE[x['at']]=x['stored']
    out=open(sys.argv[1],'a'); t0=time.time()
    for i in (C+O)[part::of]:
        if i in done: continue
        if time.time()-t0>105: print('not all'); break
        k=doc.kernels[i]; rt=[(sum(x.startswith('PLACE') for x in r.arm),frozenset(doc.kernels[c].key.key for c in r.children)) for r in par[i] if all(x.startswith('PLACE') and v=='cut' for x,v in r.arm.items())]
        r=dict(at=i,cut=i in C,rows=[{a:b for a,b in x.knobs.items()} for x in rows[i]])
        for s,kk in (('stored',Kernel(loop_ir=k.loop_ir,formed=True)),('new',with_body(k,named(i)))):
            if s=='stored' and i in HAVE: r[s]=HAVE[i]; continue
            signal.alarm(40)
            try: r[s]=one(kk,rt,s)
            except TimeoutError: r[s]=dict(error='late')
            except Exception as e: r[s]=dict(error=type(e).__name__+' '+str(e)[:160])
            signal.alarm(0)
        out.write(json.dumps(r)+'\n'); out.flush()
