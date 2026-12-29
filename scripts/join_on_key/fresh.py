"""Fresh kernels of the compiler branch: what each writes from its key, and against the stored kernel of the same outputs."""
import json,glob,re,collections,multiprocessing as mp,sys
import write as W, least as M
from cost import cost
from keyall import keyall
def tidy(b):
    names=dict.fromkeys(re.findall(r'(\S+) <- ',b)); by={n:f'acc{i}' for i,n in enumerate(names)}
    return re.sub(r'[A-Za-z_]\w*',lambda m:by.get(m[0],m[0]),b)
def late(*_): raise TimeoutError
def go(x):
    import signal; signal.signal(signal.SIGALRM,late); signal.alarm(45)
    try: return go_(x)
    except TimeoutError: return dict(program=x[0]['program'],stored=x[0]['stored'],no='over 45 s',body=[0,0,0],recur=True)
    finally: signal.alarm(0)
def go_(x):
    k,t=x; r=dict(program=k['program'],stored=k['stored'],body=cost(tidy(k['body'])),recur='recur(' in k['body'])
    if t is None: r['no']='no key'; return r
    try: l=M.Least((0,2,1)); p=W.write(t,l); r['written']=cost(p.text()); r['search']=[float(x) for x in p.cost]; r['text']=p.text()
    except M.Over: r['no']='over'
    except W.No as e: r['no']=str(e)
    except Exception as e: r['no']='CRASH '+repr(e)[:80]
    return r
if __name__=='__main__':
    F=[json.loads(l) for f in sorted(glob.glob('../fresh/out.*.jsonl')) for l in open(f)]; T=json.load(open('stored-texts.json')); print('fresh kernels',len(F),'of programs',len({k['program'] for k in F}))
    A=keyall([dict(body=k['body'],buffers=k['buffers'],shapes=k['shapes']) for k in F],tag='f')
    with mp.Pool(6) as p: R=list(p.imap(go,[(k,a.get('text')) for k,a in zip(F,A)]))
    K=[json.loads(l) for l in open('kernels.jsonl')]; m2={r['at']:r for r in map(json.loads,open('meas3.jsonl'))}; c=collections.Counter(); w=collections.Counter()
    for k,a,r in zip(F,A,R):
        if 'refused' in a: c['no key: '+a['refused'][:50]]+=1; continue
        s=k['stored']
        if s is None or 'text' not in T[s]: c['no stored kernel with a key']+=1; continue
        one=a['text']==T[s]['text']; same=[re.sub(r'\s+',' ',x) for x in (tidy(k['body']),K[s]['body'])]
        if not one: c['another key than the stored']+=1; continue
        c['one key with the stored']+=1
        if 'text' in r and 'body' in m2[s]: w['one written text' if r['text']==m2[s]['body'] else 'TWO written texts']+=1
        else: w['not written: '+r.get('no','')]+=1
        x,y=r['body'],m2[s]['stored']; w['body costs differ' if [round(q) for q in x[:3]]!=[round(q) for q in y[:3]] else 'body costs alike']+=1
    [print(n,k) for k,n in c.most_common()]; print(dict(w)); print(collections.Counter(r.get('no','written') for r in R))
    ok=[r for r in R if 'written' in r and not r['recur']]
    for j,x in enumerate('VWL'):
        d=collections.Counter('same' if abs(r['written'][j]-r['body'][j])<=(.02*max(r['body'][j],1) if j<2 else 0) else 'less' if r['written'][j]<r['body'][j] else 'more' for r in ok); print(x,dict(d),'more than 2x',sum(r['written'][j]>2*r['body'][j] for r in ok),'less than half',sum(2*r['written'][j]<r['body'][j] for r in ok))
    json.dump([{k:v for k,v in r.items() if k!='text'} for r in R],open('fresh.json','w'))
