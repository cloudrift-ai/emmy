import json,glob,collections
R={}
for f in glob.glob('nm/names.*.jsonl'):
    for l in open(f): r=json.loads(l); R[r['at']]=r
C=collections.Counter; q=[r for r in R.values() if 'error' not in r]; print(len(R),'errors',[(r['at'],r['error'][:90]) for r in R.values() if 'error' in r][:12])
a=[(r['at'],x) for r in q for x in r['arms']]; print('stored cuts',len(a),'the stored body today gives its pieces',sum(x is not None for _,x in a),'and all their names stand on the written body',sum(x is not None and x[1] for _,x in a))
print('not',[(i,x[0]) for i,x in a if x and not x[1]][:14], len({i for i,x in a if x and not x[1]}))
s=[(r['at'],n) for r in q for n in r['stored']]; print('names on offer on the stored bodies',len(s),'on the written too',sum(n in set(R[i]['new']) for i,n in s),'more on the written',sum(len(set(r['new'])-set(r['stored'])) for r in q)); 
v=[x for x in s if 'store.' not in x[1]]; print('   values alone',len(v),sum(n in set(R[i]['new']) for i,n in v))
print('loops_shared changes the written nest',sum(r['shared'] for r in q),[r['at'] for r in q if r['shared']][:30])
g=lambda r:r['rounds'][1]/max(r['rounds'][0],1); print('rounds in the maximal kernel, written over stored',C('same' if .98<g(r)<1.02 else 'less' if g(r)<1 else 'to 2x' if g(r)<2 else 'to 10x' if g(r)<10 else 'over 10x' for r in q)); x=sorted(((round(g(r),2),r['at']) for r in q),reverse=True); print(x[:24])
