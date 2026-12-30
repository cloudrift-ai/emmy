"""rerun.py CHECKOUT GOLDEN FOLDER : the round trip, the loops, the numbers and the rows that stay true, on any checkout of the compiler and any golden.

CHECKOUT holds a built `emmy/` (both extensions in it). GOLDEN is a golden file that checkout can read. FOLDER keeps the results, one file for each step.
A call works for FOR seconds (100) with JOBS workers (4) and stops; call it again until it says `done`. ONLY=numbers or ONLY=rows leaves out the other of the last two steps, which are the slow ones. Then `rerun.py ... report` prints the counts.
A body is written again only where the key's text is new: FOLDER/known.jsonl holds texts with their bodies, and may be copied from an earlier run.

A wrong join shows up in the step `numbers`: a written body has the key of its stored kernel, and stores other numbers."""
import sys,os,json,re,glob,hashlib,time,collections
HERE=os.path.dirname(os.path.abspath(__file__))
def settings(): return json.loads(os.environ['RERUN'])
def path(n): return os.path.join(settings()['folder'],n)
def lines(n):
    try: return [json.loads(l) for l in open(path(n)) if l.endswith('\n')]
    except FileNotFoundError: return []
def digest(t): return hashlib.md5(t.encode()).hexdigest()
# ---- the golden
def kernels():
    out=[]
    for i,k in enumerate(json.load(open(settings()['golden']))['kernels']):
        ns=k['loop_ir']['nodes']; [n]=[n for n in ns if n['op']=='loop'] if sum(n['op']=='loop' for n in ns)==1 else [None]
        b={o[0]:o for m in ns for o in m['outputs']}; dim=lambda z:z['sym'] if isinstance(z,dict) else z
        out.append(None if n is None else dict(at=i,body='\n'.join(n['attrs']['body'])+'\n' if isinstance(n['attrs']['body'],list) else n['attrs']['body'],buffers={x:o[1] for x,o in b.items()},shapes={x:[z if isinstance(z,int) else dim(z) for z in o[2]] for x,o in b.items()}))
    return out
# ---- keys
def ready():
    global ir
    import importlib.util,warnings; [so]=glob.glob(settings()['checkout']+'/emmy/emmy_ir*.so'); sp=importlib.util.spec_from_file_location('emmy_ir',so); ir=importlib.util.module_from_spec(sp); sp.loader.exec_module(ir); warnings.simplefilter('ignore')
def key(k):
    try: b=ir.parse_body(k['body'])
    except BaseException as e: return dict(refused='not a body: '+str(e)[:150])
    try: h,t,l,s=ir.labelled_key(b,1<<22,k['buffers']); return dict(text=t,labels=l,sizes=s)
    except BaseException as e: return dict(refused=str(e)[:200])
# ---- a body from a text, by the search, then by joining, then with no loop shared; the first that keys back stands
def types(t): return dict(l.split(' ') for l in t.split('\n') if re.match(r'b\d+ \S+$',l))
def written(a):
    import signal,write as W,least as M
    i,t,known=a; best=dict(no='not written'); buf=types(t)
    def late(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,late)
    for how in (['known'] if known else [])+['search','joined','apart']:
        signal.alarm(dict(known=20,search=40,joined=120,apart=30)[how]); W.APART=how=='apart'
        try: body=known if how=='known' else W.sliced(W.write(t,M.Least((2,)) if how=='search' else None).text(),t)
        except TimeoutError: best.setdefault('body',None) or best.update(no='late'); continue
        except Exception as e: best.get('body') or best.update(no=(type(e).__name__+' '+str(e))[:100]); continue
        finally: signal.alarm(0); W.APART=False
        r=key(dict(body=body,buffers=buf)); back='SAME' if r.get('text')==t else r.get('refused') or 'another key'
        if back=='SAME' or not best.get('body'): best=dict(body=body,how=how,back=back)
        if back=='SAME': return best
    return {k:v for k,v in best.items() if v is not None}
def named(a,b):
    "A written body under the stored kernel's own names."
    m={'b%s'%l:n for n,l in a['labels'].items() if l is not None}; z={'N%d'%(j+1):n for j,n in enumerate(a['sizes'])}; return re.sub(r'\b[bN]\d+\b',lambda x:m.get(x[0]) or z.get(x[0]) or x[0],b)
# ---- both bodies on the same numbers, f32 as doubles and every narrower type rounded
def less(n,s):
    "A size made smaller. '64' takes the large sizes alone; 'g32' every size from 128 on, which keeps `heads * 256 = 4096`; 't32' as g32 but for a table of 256."
    if s[0] in'gt': k=int(s[1:]); return n//k if n>=128 and n%k==0 and not(s[0]=='t' and n==256) else n
    k=int(s); return n//k if k>1 and (n>=512 or n in(320,384,448)) and n%k==0 else n
def small(x,s): return re.sub(r'(?<!\w)(?<!\d\.)\d{3,}(?!\.\d)(?!\w)',lambda q:str(less(int(q[0]),s)),re.sub(r'\.\.(?=\w)','.. ',x)).replace('.. ','..')
def at_size(k,body,s,cap):
    import numbers_ as N
    if s!='1': k=dict(body=small(k['body'],s),buffers=k['buffers'],shapes={n:[less(z,s) if isinstance(z,int) else z for z in v] for n,v in k['shapes'].items()}); body=small(body,s)
    lab={n:j+1 for j,n in enumerate(k['buffers'])}; nb=re.sub(r'(?<![\w.])`?([A-Za-z_][\w.~]*)`?(?=\[)',lambda q:'b%d'%lab[q[1]] if q[1] in lab else q[0],body)
    return N.go((k['at_'] if 'at_' in k else os.getpid(),k,nb,lab,cap))
def compared(a):
    "The verdict of the first size that keeps every index in range and compares something. Only a run at full size says OTHER NUMBERS outright."
    os.chdir(settings()['folder']); os.makedirs('cc',exist_ok=True); k,body=a; said=[]; differs=''
    for s in ('g32','t32','64','g128','t128','256','1'):
        _,v,w=at_size(k,body,s,60 if s=='1' and differs else 3); said.append(f'{s}: {v} {w[-60:]}'); w=w.split()
        if not (v.startswith('the same') or v=='OTHER NUMBERS') or w[-1]!='0' and s!='1': continue
        if v.startswith('the same'):
            if w[0]!='0': return dict(v='the same numbers',size=s)
        elif s=='1': return dict(v=v,size=s,said=said)
        else: differs=s
    return dict(v='differs when small, too slow at full size' if differs else 'no verdict',size=differs,said=said)
def form(k,body):
    "A pair of bodies with the names of the buffers and the sizes taken out: kernels that agree in it differ in size alone, and one of them is run."
    o={n:'B%d%s'%(j,k['buffers'][n]) for j,n in enumerate(k['buffers'])}; return digest(re.sub(r'(?<!\w)(?<!\d\.)\d{2,}(?!\.\d)(?!\w)','#',re.sub(r'[A-Za-z_][\w.~]*',lambda q:o.get(q[0],q[0]),re.sub(r'\.\.(?=\w)','.. ',k['body']+body))))
# ---- the steps
def main(step=None):
    until=time.time()+float(os.environ.get('FOR','100')); jobs=int(os.environ.get('JOBS','4')); K=kernels(); from farm import farm; open_=False
    def run(name,fn,todo,secs,init=None,keep=lambda x:x[0],j=jobs):
        nonlocal open_
        done={r['at'] for r in lines(name)}; todo=[x for x in todo if keep(x) not in done]
        if not todo: return True
        if time.time()>until: open_=True; return False
        n=0; cut={r['at'] for r in lines(name+'.cut')}; todo.sort(key=lambda x:keep(x) not in cut)   # one that a call cut off goes first in the next, and is late if that does not do
        with open(path(name),'a') as f, open(path(name+'.cut'),'a') as g:
            for x,r in farm(fn,todo,j,secs,until,init):
                if r.pop('cut',False) and keep(x) not in cut: g.write(json.dumps(dict(at=keep(x)))+'\n'); g.flush(); continue
                f.write(json.dumps(dict(at=keep(x),**r))+'\n'); f.flush(); n+=1
        print(f'{name}: {n} more, {len(todo)-n} left',flush=True); open_|=n<len(todo); return n==len(todo)
    if not run('keys.jsonl',key1,[(k['at'],k) for k in K if k],30,ready): return print('not done, call again')
    A={r['at']:r for r in lines('keys.jsonl')}; known={r['text']:r['body'] for r in lines('known.jsonl')}
    if not run('bodies.jsonl',written,[(i,a['text'],known.get(digest(a['text']))) for i,a in sorted(A.items()) if 'text' in a],110,ready): return print('not done, call again')
    R={r['at']:r for r in lines('bodies.jsonl')}; good={i:named(A[i],r['body']) for i,r in R.items() if r.get('back')=='SAME'}
    old={r['text'] for r in lines('known.jsonl')}
    with open(path('known.jsonl'),'a') as f: [f.write(json.dumps(dict(text=digest(A[i]['text']),body=R[i]['body']))+'\n') for i in good if digest(A[i]['text']) not in old]
    json.dump({str(i):dict(body=b) for i,b in good.items()},open(path('named.json'),'w'))
    G={}; [G.setdefault(form(K[i],good[i]),i) for i in sorted(good,key=lambda i:max([1]+[int(x) for x in re.findall(r'\.\.(\d+)',K[i]['body'])]))]
    only=os.environ.get('ONLY','')
    if only!='rows': run('numbers.jsonl',compared,sorted(((K[i],good[i]) for i in G.values() if 'pad(' not in K[i]['body']),key=lambda a:len(re.findall('for ',a[1]))*400+len(a[1])),260,None,lambda x:x[0]['at'])
    import rows
    if only!='numbers': run('rows.jsonl',rows.both,[(i,) for i in rows.measured(good)],int(os.environ.get('SECS','14'))*2,rows.ready,j=min(jobs,4))
    print('not done, call again' if open_ else 'done')
def key1(a): return key(a[1])
def report():
    from cost import cost
    K=kernels(); A={r['at']:r for r in lines('keys.jsonl')}; R={r['at']:r for r in lines('bodies.jsonl')}; c=collections.defaultdict(list); T=collections.defaultdict(list)
    for i,a in A.items(): c['no key: '+(a.get('refused') or a.get('error'))[:70] if 'text' not in a else 'not tried' if i not in R else 'the same key' if R[i].get('back')=='SAME' else 'body refused or not keyed in time: '+R[i]['back'][:60] if 'body' in R[i] and R[i]['back']!='another key' else R[i].get('back') or 'no body: '+(R[i].get('no') or R[i].get('error',''))[:60]].append(i); 'text' in a and T[a['text']].append(i)
    show=lambda c,m=60:[print(f'{len(v):6d}  {k}',v if len(v)<=m else '') for k,v in sorted(c.items(),key=lambda x:-len(x[1]))]
    print('ROUND TRIP of',len(A),'stored kernels'); show(c); print('stored kernels of one key',[v for v in T.values() if len(v)>1]); print('how',dict(collections.Counter(r.get('how') for r in R.values() if r.get('back')=='SAME')))
    d=collections.defaultdict(list)
    for i,r in R.items():
        if r.get('back')=='SAME': a,b=cost(K[i]['body'])[2],cost(r['body'])[2]; d['fewer' if b<a else 'as many' if b==a else 'MORE'].append(i)
    print('LOOPS of the written body against the stored one, each call in its place'); show(d,20)
    n=collections.defaultdict(list); good=json.load(open(path('named.json'))) if os.path.exists(path('named.json')) else {}; G=collections.defaultdict(list); [G[form(K[int(i)],b['body'])].append(int(i)) for i,b in good.items()]; F={i:len(v) for v in G.values() for i in v}
    for r in lines('numbers.jsonl'): v=r.get('v') or r['error']; n[v].append(r['at'])
    print('NUMBERS, one kernel of each form;',len(G),'forms'); show(n); print('        kernels in the forms that agree',sum(F[i] for i in n['the same numbers']))
    import rows; rows.report()
if __name__=='__main__':
    co,go,fo=(os.path.abspath(x) for x in sys.argv[1:4]); os.makedirs(fo,exist_ok=True); os.environ.update(RERUN=json.dumps(dict(checkout=co,golden=go,folder=fo)),EMMY_GOLDEN_FILE='',EMMY_TUNE_DB=fo+'/tune.db'); os.environ['PYTHONPATH']=co+os.pathsep+HERE; sys.path[:0]=[co,HERE]; import warnings; warnings.simplefilter('ignore'); os.environ['PYTHONWARNINGS']='ignore'
    import rerun; rerun.report() if len(sys.argv)>4 else rerun.main()
