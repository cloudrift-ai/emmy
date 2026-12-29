import json,collections
M=[json.loads(l) for l in open('meas4.jsonl')]; B={int(k):v for k,v in json.load(open('bounds.json')).items()}
ok=[r for r in M if r.get('fewkey') and r.get('few') and not r['recur']]; print(len(M),len(ok))
def rel(a,b,tol=.02): return 'same' if abs(a-b)<=tol*max(abs(b),1e-9) else 'less' if a<b else 'more'
for nm in('stored','old','greedy','few','vlw'):
    q=[r for r in ok if r.get(nm)]
    print(nm,len(q),{x:dict(collections.Counter(rel(r['fewkey'][j],r[nm][j],0 if j==2 else .02) for r in q)) for j,x in((2,'loops'),(0,'trips'),(1,'work'))},'work over 2x',sum(r['fewkey'][1]>2*r[nm][1] for r in q),'over 10x',sum(r['fewkey'][1]>10*r[nm][1] for r in q),'max',max((r['fewkey'][1]/max(r[nm][1],1),r['at']) for r in q),'work halved',sum(2*r['fewkey'][1]<r[nm][1] for r in q))
q=[r for r in ok if r['old'] and r['fewkey'][0]>1.02*r['old'][0]]
c=collections.Counter(); ex=collections.defaultdict(list)
for r in q:
    i=r['at']; k='recomputation' if r['old'][0]>=.98*B[i] and r['fewkey'][0]>1.02*B[i] and B[i]<=1.02*max(r['old'][0],1) else 'volume'; c[k]+=1; ex[k].append((round(r['fewkey'][0]/r['old'][0],2),i))
print('more trips than old',len(q),c,{k:sorted(v)[-6:] for k,v in ex.items()})
print('loops above stored',sum(r['fewkey'][2]>r['stored'][2] for r in ok),'recompute over the points: over 2x',sum(r['fewkey'][0]>2*B[r['at']] for r in ok),'exact',sum(r['fewkey'][0]<1.02*B[r['at']] for r in ok))
for r in sorted(ok,key=lambda r:-r['fewkey'][1]/max(r['stored'][1],1))[:6]: print('most work against stored',r['at'],round(r['fewkey'][1]/r['stored'][1],1),r['fewkey'],r['stored'][:3],r['old'] and r['old'][:3])
