"swapall.py KEYS OUT : for each kernel the fewest loops: as written; with two sums right within each other either way round; with a sum put in a loop it does not read; with both"
import json,sys,signal,multiprocessing as mp
import write as W, least as M, fewest as Fw
from cost import cost
def late(*_): raise TimeoutError
def go(a):
    i,t=a; r=[i]
    for swap,sink in ((0,0),(1,0),(0,1),(1,1)):
        W.SWAP=bool(swap); M.SWAP=bool(swap); signal.signal(signal.SIGALRM,late); signal.alarm(6)
        try: st=Fw.stores_of(t); l=Fw.Fewest((2,),sink=bool(sink)); c,_,_=l.scope(st,-1); r.append(int(c[2]))
        except Exception as e: r.append(type(e).__name__)
        finally: signal.alarm(0)
    W.SWAP=False; return r
if __name__=='__main__':
    ids=set(map(int,open(sys.argv[3]).read().split()))
    A=json.load(open(sys.argv[1])); K=[json.loads(l) for l in open('../kernels.jsonl')]
    with mp.get_context('spawn').Pool(2) as p, open(sys.argv[2],'w') as f:
        for r in p.imap_unordered(go,[(i,a['text']) for i,a in enumerate(A) if i in ids and 'text' in a and 'recur(' not in K[i]['body']],chunksize=2): f.write(json.dumps(r)+'\n'); f.flush()
