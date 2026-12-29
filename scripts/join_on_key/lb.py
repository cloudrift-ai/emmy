import json,multiprocessing as mp,collections
from bound import bound
T=json.load(open('stored-texts.json')); R={r['at']:r for r in map(json.loads,open('meas2.jsonl'))}
def go(i):
    try: return i,float(bound(T[i]['text']))
    except Exception as e: return i,repr(e)[:80]
if __name__=='__main__':
    ids=[i for i,r in R.items() if 'vlw' in r]
    with mp.Pool(6) as p: B=dict(p.imap_unordered(go,ids,chunksize=8))
    json.dump(B,open('bounds.json','w')); bad=[i for i in B if isinstance(B[i],str)]; print('failed',len(bad),[B[i] for i in bad[:3]])
    ok=[i for i in B if i not in bad]
    for name,f in (('written',lambda r:r['vlw'][0]),('stored',lambda r:r['stored'][0]),('old',lambda r:r['old'] and r['old'][0])):
        q=[(f(R[i])/B[i],i) for i in ok if f(R[i]) and not R[i]['recur']]
        print(name,len(q),'tight',sum(abs(x-1)<1e-6 for x,_ in q),'within 2%',sum(x<1.02 for x,_ in q),'below',sum(x<1-1e-6 for x,_ in q),'over 2x',sum(x>2.01 for x,_ in q),sorted(q)[-5:],sorted(q)[:3])
    c=collections.Counter()
    for i in ok:
        r=R[i]
        if r['old'] and 'lvw' in r and r['lvw'][0]>1.01*r['vlw'][0]:
            o=r['old']; c[('old trips as ours' if o[0]<=1.02*r['vlw'][0] else 'old trips as most shared' if o[0]>=.98*r['lvw'][0] else 'between', 'old loops '+('fewer' if o[2]<r['vlw'][2] else 'same or more'))]+=1
    print('conflict kernels',c)
