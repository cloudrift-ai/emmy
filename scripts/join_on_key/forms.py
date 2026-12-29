"The form cases' spellings: those of one key must be written as one text, and that text must have the key again."
import json,collections
from keyall import keyall
from try_ import run
P=json.load(open('formpairs.json')); ks=[dict(body=x) for p in P for x in p[2:4]]
R=keyall(ks,tag='f'); out,t=run(R,None,tag='g'); c=collections.Counter(); ex={}
for i,p in enumerate(P):
    a,b=R[2*i],R[2*i+1]
    if 'refused' in a or 'refused' in b: v='one is refused a key'
    elif a['text']!=b['text']: v='two keys'
    else:
        x,y=out[2*i],out[2*i+1]; one=len(x)>1 and len(y)>1 and x[1]==y[1]
        v='one key, '+('one written text, ' if one else '')+x[0]
    c[v]+=1; ex.setdefault(v,[]).append((i,p[0]))
for k,v in c.most_common(): print(v,k,ex[k][:3])
json.dump([dict(name=p[0],a=out[2*i][1] if len(out[2*i])>1 else None) for i,p in enumerate(P)],open('forms-written.json','w'))
