"greedyall.py KEYS OUT : loops with joining until nothing joins, and with the search, for each kernel"
import json,sys,signal,multiprocessing as mp
import write as W, least as M
from cost import cost
def late(*_): raise TimeoutError
def go(a):
    i,t=a; r=[i]
    for how in (0,1):
        signal.signal(signal.SIGALRM,late); signal.alarm(40)
        try: r.append(cost(W.write(t,M.Least((2,)) if how else None).text())[2])
        except Exception as e: r.append(type(e).__name__)
        finally: signal.alarm(0)
    return r
if __name__=='__main__':
    A=json.load(open(sys.argv[1]))
    with mp.get_context('spawn').Pool(4) as p: R=p.map(go,[(i,a['text']) for i,a in enumerate(A) if 'text' in a],chunksize=4)
    json.dump(R,open(sys.argv[2],'w'))
