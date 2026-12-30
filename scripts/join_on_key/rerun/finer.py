"""finer.py CHECKOUT GOLDEN FOLDER kernels... : the pairs with no verdict again, with sizes of one odd part made smaller at a time (5120 and 640, not 256), and longer runs. Resumes from FOLDER/finer.jsonl."""
import rerun,os,sys,json,re,time,itertools,signal,collections
HERE=os.path.dirname(os.path.abspath(__file__)); W=os.path.abspath(sys.argv[3]); os.environ['RERUN']=json.dumps(dict(checkout=sys.argv[1],golden=os.path.abspath(sys.argv[2]),folder=W)); os.chdir(W)
import multiprocessing as mp, numbers_ as N
odd=lambda n:n//(n&-n)
def maps(k):
    if os.environ.get('MAP'): return [{int(a) if a.isdigit() else a:b for a,b in m.items()} for m in json.loads(os.environ['MAP'])]
    ns=sorted({int(x) for x in re.findall(r'(?<![\w.])\d{3,}(?![\w.])',re.sub(r'\.\.(?=\w)','.. ',k['body']))}|{z for v in k['shapes'].values() for z in v if isinstance(z,int) and z>=100}); G=collections.defaultdict(list)
    for n in ns: G[odd(n)].append(n)
    G={o:v for o,v in G.items() if max(v)>=512}; out=[]
    for r in range(1,len(G)+1):
        for os_ in itertools.combinations(sorted(G,key=lambda o:-max(G[o])),r):
            for q in (32,8):
                m={n:n//q for o in os_ for n in G[o] if n%q==0 and (o!=1 or n>=2048)}
                if m and all(n in m or o==1 for o in os_ for n in G[o]): out.append(m)
    return sorted(out,key=lambda m:(len({odd(n) for n in m}),3 in {odd(n) for n in m},-max(a//b for a,b in m.items())))[:14]+[{}] if not os.environ.get('RANGES') else [dict({n:p for n,p in zip([n for n in ns if n in {z for v in k['shapes'].values() for z in v}],P)},ranges=1) for P in ((11,17,23,29,37,41),(24,)*9)]+[dict({n:c},ranges=1) for n in ns for c in (16,64) if n>=512]
def go(a):
    k,b,m,cap=a; size=lambda n:m[n] if n in m else n//m['unit'] if n and n>=m.get('from',0) and n%m.get('unit',n+1)==0 else n; rng=lambda x:re.sub(r'(?<=in 0\.\.)(\d{2,})\b',lambda q:str(m.get(int(q[0]),int(q[0]))),x); sub=rng if 'ranges' in m else lambda x:re.sub(r'(?<!\w)(?<!\d\.)\d{2,}(?!\.\d)(?!\w)',lambda q:q[0] if int(q[0])==m.get('count') and x_[max(0,q.start()-8):q.start()].endswith('in 0.. ') else str(size(int(q[0]))),x_:=re.sub(r'\.\.(?=\w)','.. ',x)).replace('.. ','..')
    k2=dict(at=k['at'],body=sub(k['body']),buffers=k['buffers'],shapes={n:[(z if z==m.get('count') or 'ranges' in m and not re.search(r'(?m)^\s*`?%s`?\['%re.escape(n),k['body']) else size(z)) if isinstance(z,int) else z for z in v] for n,v in k['shapes'].items()}); b=sub(b); lab={n:j+1 for j,n in enumerate(k['buffers'])}
    nb=re.sub(r'(?<![\w.])`?([A-Za-z_][\w.~]*)`?(?=\[)',lambda q:'b%d'%lab[q[1]] if q[1] in lab else q[0],b)
    try: r=N.go((os.getpid(),k2,nb,lab,cap))
    except Exception as e: r=(0,'error',repr(e)[:80])
    return k['at'],m,r[1],r[2][-90:]
if __name__=='__main__':
    until=time.time()+float(os.environ.get('FOR','100')); cap=float(os.environ.get('CAP','20')); ids=list(map(int,sys.argv[4:])); K=rerun.kernels(); B=json.load(open('named.json')); D=rerun.lines('finer.jsonl'); os.makedirs('cc',exist_ok=True)
    ok=lambda r:r['v']=='the same numbers' and r['w'].split()[-1]=='0' and r['w'].split()[0]!='0' or r['v']=='OTHER NUMBERS' and not r['m']
    settled={r['at'] for r in D if ok(r)}; tried={(r['at'],json.dumps(r['m'],sort_keys=True),r['cap']) for r in D}
    J=[(K[i],B[str(i)]['body'],m,cap) for t in range(15) for i in ids if i not in settled for m in maps(K[i])[t:t+1] if (i,json.dumps({str(a):b for a,b in m.items()},sort_keys=True),cap) not in tried]
    def feed():
        for j in J:
            if j[0]['at'] not in settled and time.time()<until-cap-6: yield j
    with mp.Pool(int(os.environ.get('JOBS','5'))) as p, open('finer.jsonl','a') as f:
        w=[]; it=feed(); live=True
        while live or w:
            while live and len(w)<p._processes:
                j=next(it,None)
                if j is None: live=False; break
                w.append(p.apply_async(go,(j,)))
            for x in [x for x in w if x.ready()]:
                w.remove(x); i,m,v,o=x.get(); r=dict(at=i,m=m,v=v,w=o,cap=cap); f.write(json.dumps(r)+'\n'); f.flush()
                if ok(dict(r,m={str(a):b for a,b in m.items()})): settled.add(i)
                print(i,m,v,o,flush=True)
            time.sleep(.05)
    print('settled',len(settled),'left',[i for i in ids if i not in settled])
