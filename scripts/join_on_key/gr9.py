"Kernels that the search does not end on, written by joining until nothing joins, and keyed on the tip: it tests the key and the writer, not the fewest loops."
import json,sys,signal,time,multiprocessing as mp,collections
from newkey import keyall
from rt import bufs
def late(*_): raise TimeoutError
def go(a):
    import write as W
    i,t=a; signal.signal(signal.SIGALRM,late); signal.alarm(12); t0=time.time()
    try: return dict(at=i,body=W.write(t,None).text(),s=round(time.time()-t0,1))
    except Exception as e: return dict(at=i,no=(type(e).__name__+' '+str(e))[:90],s=round(time.time()-t0,1))
    finally: signal.alarm(0)
if __name__=='__main__':
    X=json.load(open('ach9.st.json'))
    with mp.get_context('spawn').Pool(4) as p: R=p.map(go,[(int(i),X[int(i)]['text']) for i in sys.argv[2:]],chunksize=1)
    W=[r for r in R if 'body' in r]; B=keyall([dict(body=r['body'],buffers=bufs(X[r['at']]['text'])) for r in W],workers=4,secs=75)
    for r,b in zip(W,B): r['back']='SAME' if b.get('text')==X[r['at']]['text'] else b.get('refused') or 'OTHER'; r['text']=b.get('text')
    json.dump(R,open(sys.argv[1],'w')); c=collections.defaultdict(list)
    for r in R: c[r.get('back') or r['no']].append(r['at'])
    for k,v in c.items(): print(len(v),k,v)
    print('slowest',max(r['s'] for r in R))
