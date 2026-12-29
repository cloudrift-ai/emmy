"The loop tables of the report: table.py FULL STORED-TEXTS FRESH-TEXTS"
import json,sys,collections,multiprocessing as mp,signal
import write as W, least as M
from cost import cost
def late(*_): raise TimeoutError
def go(a):
    n,t,how=a; signal.signal(signal.SIGALRM,late); signal.alarm(40)
    try: b=W.write(t,M.Least((2,)) if how else None).text(); return n,[float(x) for x in cost(b)[:3]],b
    except TimeoutError: return n,None,'late'
    except Exception as e: return n,None,type(e).__name__
    finally: signal.alarm(0)
def rel(a,b): return 'fewer' if a<b else 'same' if a==b else 'more'
if __name__=='__main__':
    R={r['at']:r for r in json.load(open(sys.argv[1])) if 'body' in r}; A=json.load(open(sys.argv[2])); F=json.load(open(sys.argv[3])); O={r['at']:r for r in map(json.loads,open('../meas4.jsonl'))}
    from fresh4 import tidy
    FR=[json.loads(l) for n in range(6) for l in open('../../fresh/out.%d.jsonl'%n)]
    with mp.get_context('spawn').Pool(6) as p:
        G=p.map(go,[(i,A[i]['text'],0) for i in R],chunksize=8); Z=p.map(go,[(i,f['text'],1) for i,f in enumerate(F) if 'text' in f],chunksize=4)
    G={n:c for n,c,_ in G if c}; ok=[i for i in R if not O[i]['recur']]; print('written',len(R),'without recurrences',len(ok),'joined until nothing joins',len(G))
    def row(name,l): c=collections.Counter(rel(a,b) for a,b in l); print('%-40s %5d  fewer %d same %d more %d'%(name,len(l),c['fewer'],c['same'],c['more']))
    L=lambda i:R[i]['cost'][2]
    row('against joining until nothing joins',[(L(i),G[i][2]) for i in R if i in G])
    row('against the old joining form',[(L(i),O[i]['old'][2]) for i in ok if O[i].get('old')])
    row('against the stored body',[(L(i),O[i]['stored'][2]) for i in ok])
    row('against the compiler branch, fresh',[(c[2],cost(tidy(FR[i]['body']))[2]) for i,c,_ in Z if c and 'recur(' not in FR[i]['body']])
    w=[(R[i]['cost'][1]/max(O[i]['stored'][1],1),i) for i in ok]; print('operations over twice the stored',sum(x>2 for x,_ in w),'under half',sum(x<.5 for x,_ in w),'most',sorted(w)[-4:])
    T=collections.defaultdict(set); [T[A[i]['text']].add(R[i]['body']) for i in R]; one=two=0
    for i,c,b in Z:
        if c and F[i]['text'] in T: one+=T[F[i]['text']]=={b}; two+=T[F[i]['text']]!={b}
    print('fresh kernels with a stored key: one body',one,'two bodies',two,'fresh not written',[(i,b) for i,c,b in Z if not c])
