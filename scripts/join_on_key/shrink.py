"The smallest body, cut from the one written, that does not come back with its key: shrink.py FULL OUT ids"
import json,re,sys,os,time,multiprocessing as mp,signal
def work(a):
    i,b,bf=a
    import newkey,write as W,least as M
    newkey.init()
    def late(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,late)
    def k(b,bf): return newkey.one((dict(body=b,buffers=bf),1<<22)).get('text')
    def bufs(t):
        o={}
        for l in t.split('\n'):
            if l[:1]!='b': break
            x,y=l.split(' '); o[x]=y
        return o
    strict=[1,1,1]
    def bad(L,full=False):
        flags={m[1] for l in L for m in [re.match(r'\s*let bool (\w+) = ',l)] if m}
        for l in L:
            if ' = ' in l or '<-' in l:
                r=re.sub(r'where\(\w+,','where(',l.split(' = ',1)[-1])
                if strict[0] and 'let bool' not in l and flags&set(re.findall(r'\w+',r)): return False
        have={m[1] for l in L for m in [re.match(r'\s*(?:let )?(?:\w+ )?(\w+) (?:=|<-) ',l)] if m}|{m[1] for l in L for m in [re.match(r'\s*for (\w+) in',l)] if m}
        if any(set(re.findall(r'\b(?:v|in|acc|a)\d+\b',l))-have for l in L) and strict[1]: return False
        got=set()
        for l in L:
            m=re.match(r'\s*(?:let )?(?:\w+ )?(\w+) = (.*)$',l)
            if m and (m[2].startswith('load') or got&set(re.findall(r'\w+',m[2]))): got.add(m[1])
            m=re.match(r'\s*(\w+) <- \w+\(\w+, (.*)\) over',l)
            if m:
                if strict[2] and not got&set(re.findall(r'\w+',m[2])): return False
                got.add(m[1])
        b='\n'.join(L)+'\n'; signal.alarm(8)
        try:
            t=k(b,bf)
            if not t: return False
            w=W.write(t,M.Least((2,))).text(); u=k(w,bufs(t)); r=bool(u and u!=t)
            return (t,w,u) if full and r else r
        except Exception: return False
        finally: signal.alarm(0)
    L=b.rstrip('\n').split('\n'); t0=time.time()
    import itertools
    for q in itertools.product((1,0),repeat=3):
        strict[:]=q
        if bad(L): break
    else: return i,None,None
    ch=True
    while ch and time.time()-t0<80:
        ch=False
        for size in (16,8,4,2,1):
            q=0
            while q<len(L) and time.time()-t0<80:
                C=L[:q]+L[q+size:]
                if bad(C): L=C; ch=True
                else: q+=size
        for q,l in enumerate(L):
            m=re.match(r'(\s*(?:let )?(?:\w+ )?)(v\d+|in\d+) = (.*)$',l)
            if m and not m[3].startswith('load'):
                for v in dict.fromkeys(re.findall(r'\b(?:v|in|acc)\d+\b',m[3])):
                    C=[re.sub(r'\b%s\b'%m[2],v,x) for x in L[:q]+L[q+1:]]
                    if bad(C): L=C; ch=True; break
                else: continue
                break
            if m and m[1].strip().split(' ')[-1] in('f16','bf16','f32'):
                C=L[:q]+[l.replace(m[1],m[1][:len(m[1])-len(m[1].lstrip())],1)]+L[q+1:]
                if bad(C): L=C; ch=True
    return i,L,bad(L,True)
if __name__=='__main__':
    from rt import bufs
    R={r['at']:r for r in json.load(open(sys.argv[1]))}; A=json.load(open(os.environ['KEYS'])); ids=list(map(int,sys.argv[3:]))
    with mp.get_context('spawn').Pool(7) as p: Z=p.map(work,[(i,R[i]['body'],bufs(A[i]['text'])) for i in ids],chunksize=1)
    out={}
    for i,L,f in Z:
        out[i]=dict(body=L,f=f); print('=====',i,'came back' if L is None else len(L))
        if L: print('\n'.join(L)); print('-- written'); print(f[1]) if f else None
    json.dump(out,open(sys.argv[2],'w'))
