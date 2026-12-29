"The stored kernels written with the fewest loops, then the fewest trips; and with the fewest loops alone."
import json,multiprocessing as mp,time,sys
import write as W, least as M
from cost import cost
def go(a):
    i,t=a; r=dict(at=i)
    for n,o in (('few',(2,0)),('fewkey',(2,))):
        try: x=W.write(t,M.Least(o)).text(); r[n]=cost(x)[:3]; r[n+'_body']=x
        except (W.No,M.Over) as e: r[n]=None
    return r
if __name__=='__main__':
    T=json.load(open('stored-texts.json')); R=[json.loads(l) for l in open('meas3.jsonl')]; t0=time.time()
    with mp.Pool(6) as p, open('meas4.jsonl','w') as f:
        N={r['at']:r for r in p.imap_unordered(go,[(r['at'],T[r['at']]['text']) for r in R if 'body' in r])}
        for r in R:
            r.update(N.get(r['at'],{}))
            if r.get('few_body'): r['body']=r['few_body']
            f.write(json.dumps(r)+'\n')
    print('written',sum(bool(v.get('few')) for v in N.values()),sum(bool(v.get('fewkey')) for v in N.values()),'of',len(N),round(time.time()-t0),'s')
