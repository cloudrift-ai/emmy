import json,sys,time,collections,multiprocessing as mp
import write as W, least as M
from cost import cost
T=json.load(open('stored-texts.json')); K=[json.loads(l) for l in open('kernels.jsonl')]; O={}
for l in open('oldforms.jsonl'): r=json.loads(l); O[r['at']]=r.get('body')
ORD=dict(vlw=(0,2,1),vwl=(0,1,2),lvw=(2,0,1))
def go(i):
    r=dict(at=i,stored=cost(K[i]['body']),old=cost(O[i]) if O.get(i) else None,recur='recur(' in K[i]['body'])
    if 'text' not in T[i]: r['no']='no key'; return r
    try:
        p=W.write(T[i]['text']); r['greedy']=cost(p.text())
    except W.No as e: r['no']=str(e); return r
    except Exception as e: r['no']='CRASH '+repr(e)[:80]; return r
    for name,o in ORD.items():
        t=time.time(); l=M.Least(o)
        try:
            p=W.write(T[i]['text'],l); r[name]=[float(x) for x in p.cost]; r[name+'_ways']=p.ways; r[name+'_text']=cost(p.text()); r[name+'_capped']=l.capped
            if name=='vlw': r['body']=p.text()
        except M.Over: r[name+'_no']='over'
        except W.No as e: r[name+'_no']=str(e)
        except Exception as e: r[name+'_no']='CRASH '+repr(e)[:90]
        r[name+'_s']=round(time.time()-t,3)
    return r
if __name__=='__main__':
    t=time.time(); ids=[int(x) for x in sys.argv[1:]] or range(len(T))
    with mp.Pool(6) as p, open('meas2.jsonl','w') as f:
        for r in p.imap_unordered(go,ids,chunksize=4): f.write(json.dumps(r)+'\n'); f.flush()
    print('done',time.time()-t)
