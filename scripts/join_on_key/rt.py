"Writes a body from each key's text (the branch's own key), keys it again, and compares."
import json,sys,time,collections,multiprocessing as mp,signal,os
from newkey import keyall
def go(a):
    i,t,ordr=a
    import write as W, least as M
    from cost import cost
    def late(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,late); signal.alarm(int(os.environ.get("SECS","40"))); t0=time.time()
    try:
        x=W.write(t,M.Least(ordr)).text(); r=dict(at=i,body=x,cost=[float(c) for c in cost(x)[:3]])
    except W.No as e: r=dict(at=i,no=str(e))
    except M.Over: r=dict(at=i,no='over the search limit')
    except TimeoutError: r=dict(at=i,no='late')
    except Exception as e: r=dict(at=i,no='CRASH '+type(e).__name__+' '+str(e)[:80])
    signal.alarm(0); r['s']=round(time.time()-t0,2); return r
def bufs(t): 
    out={}
    for l in t.split('\n'):
        if l[:1]!='b': break
        a,b=l.split(' '); out[a]=b
    return out
def renamed(b):
    import re
    m={'b%s'%l:n for n,l in b['labels'].items() if l is not None}; z={'n%d'%(j+1):n.replace('N','n') for j,n in enumerate(b['sizes'])}
    t=re.sub(r'\bb\d+\b',lambda x:m.get(x[0],x[0]),b['text']); return re.sub(r'size (n\d+)',lambda x:'size '+z.get(x[1],x[1]),t)
def same_under(t,off,ns):
    "Whether the text stays what it is with its buffers and sizes renamed as the label of each says: a renaming that keeps the kernel."
    import re
    from df import tree,hashes
    u=re.sub(r'\bb\d+\b',lambda m:off.get(m[0],m[0]),t); u=re.sub(r'(?<=size )n\d+',lambda m:ns.get(m[0],m[0]),u)
    def f(x):
        V,st=tree(x); H=hashes(V); return sorted(str([H.get(w,w) for w in re.findall(r'v\d+|[^v]+|v',l)]) for l in x.split('\n') if l.startswith('store'))
    return f(u)==f(t)
def trip(A,ids,out,ordr=(2,)):
    with mp.get_context('spawn').Pool(int(os.environ.get("JOBS","7"))) as p: R=p.map(go,[(i,A[i]['text'],ordr) for i in ids],chunksize=4)
    W=[r for r in R if 'body' in r]; B=keyall([dict(body=r['body'],buffers=bufs(A[r['at']]['text'])) for r in W])
    for r,b in zip(W,B): r['back']='SAME' if b.get('text')==A[r['at']]['text'] else b.get('refused') or 'OTHER'; r['text']=renamed(b) if r['back']=='OTHER' else None
    for r,b in zip(W,B):
        if r['back']!='SAME': continue
        off={n:'b%s'%l for n,l in b['labels'].items() if l is not None and n!='b%s'%l}; ns={n.replace('N','n'):'n%d'%(j+1) for j,n in enumerate(b['sizes']) if n!='N%d'%(j+1)}
        if off or ns: r['back']='SAME' if same_under(b['text'],off,ns) else 'SAME, BUFFERS CHANGED'; r['moved']=[off,ns]
    json.dump(R,open(out,'w')); return R
def show(R):
    c=collections.Counter(); ex=collections.defaultdict(list)
    for r in R: k='not written: '+r['no'][:70] if 'no' in r else r['back'][:90]; c[k]+=1; ex[k].append(r['at'])
    for k,n in c.most_common(40): print(n,k,ex[k][:8])
if __name__=='__main__':
    A=json.load(open(os.environ.get('KEYS','new-stored.json'))); ids=[i for i,a in enumerate(A) if 'text' in a][::int(sys.argv[1])]
    if len(sys.argv)>3: ids=[int(x) for x in sys.argv[3:]]
    t=time.time(); R=trip(A,ids,sys.argv[2]); show(R); print(round(time.time()-t),'s')
