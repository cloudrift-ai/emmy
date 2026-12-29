"Keys the bodies that a measurement wrote, and holds each to the key it was written from."
import json,sys,collections,root
from keyall import keyall
import write as W
T=json.load(open('stored-texts.json')); R=[json.loads(l) for l in open(sys.argv[1])]; R=sorted((r for r in R if 'body' in r),key=lambda r:r['at'])
K=[]
for r in R:
    bufs,_=W.parse(T[r['at']]['text']); K.append(dict(body=r['body'],buffers={k:v[0] for k,v in bufs.items() if v[0]!='?'},shapes={k:[None if x=='?' else int(x) for x in v[1].split('x')] for k,v in bufs.items() if v[1]}))
A=keyall(K,tag='b'); c=collections.Counter(); ex={}; out={}
for r,a in zip(R,A):
    t=T[r['at']]['text']
    if 'refused' in a: v='refused: '+a['refused'][:60]
    elif a['text']==t: v='SAME'
    else:
        x,y=root.causes(t,a['text']); v='other: rounding twice' if x and all(e.startswith('round to') for e in x) and not y else 'other: '+' / '.join(sorted(x)[:3])[:70]
    c[v]+=1; ex.setdefault(v,[]).append(r['at']); out[r['at']]=v
print(len(R)); [print(n,k,ex[k][:5]) for k,n in c.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 25)]; print('same',c['SAME'],'other',sum(n for k,n in c.items() if k.startswith('other')),'refused',sum(n for k,n in c.items() if k.startswith('refused')))
json.dump(out,open('back.json','w'))
