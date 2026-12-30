"cap.py ids-file : kernels whose search stopped at its limit of ways to share loops (Least.most), and the loops with a larger one"
import json,sys,signal,multiprocessing as mp,write as W,least as M
def late(*_): raise TimeoutError
def go(a):
    i,t=a; r=[i]
    for most in (60,600):
        signal.signal(signal.SIGALRM,late); signal.alarm(12); l=M.Least((2,),most=most)
        try: p=W.write(t,l); r+=[int(p.cost[2]),l.capped]
        except Exception as e: r+=[type(e).__name__,None]
        finally: signal.alarm(0)
        if not l.capped: break
    return r
if __name__=='__main__':
    A=json.load(open('ach1.st.json')); ids=[i for f in sys.argv[2:] for i in map(int,open(f).read().split())]
    with mp.get_context('spawn').Pool(2) as p: R=p.map(go,[(i,A[i]['text']) for i in ids],chunksize=2)
    json.dump(R,open(sys.argv[1],'w')); print(len(R),'stopped at the limit',[r for r in R if len(r)>3 and r[2]],'no',[r for r in R if r[2] is None])
