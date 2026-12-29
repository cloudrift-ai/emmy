"The stored kernels written once more in the order trips, loops, operations."
import json,multiprocessing as mp,time
import write as W, least as M
def go(a):
    i,t=a
    try: return i,W.write(t,M.Least((0,2,1))).text()
    except (W.No,M.Over): return i,None
if __name__=='__main__':
    T=json.load(open('stored-texts.json')); R=[json.loads(l) for l in open('meas2.jsonl')]; t0=time.time()
    with mp.Pool(6) as p: N=dict(p.imap_unordered(go,[(r['at'],T[r['at']]['text']) for r in R if 'body' in r]))
    with open('meas3.jsonl','w') as f:
        for r in R:
            if N.get(r['at']): r['body']=N[r['at']]
            f.write(json.dumps(r)+'\n')
    print('written',sum(v is not None for v in N.values()),'of',len(N),round(time.time()-t0),'s')
