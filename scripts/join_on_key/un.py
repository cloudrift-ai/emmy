"Ends that stay apart: a sum with folds of one body and opposite sign that were not paired."
import json,sys,collections
import write as W
from t2txt import txt
T=json.load(open('stored-texts.json')); left=collections.Counter(); ex=[]
class B(W.Back):
    def nests(b,x):
        r=W.Back.nests(b,x)
        l=[W.Nest.of(t,q) for t,q in r.terms if len(t)==1 and t[0][1]==1 and t[0][0].k=='sum over trips']
        neg=[n for n in l if n.q<0]; pos=[n for n in l if n.q>0]
        if neg and pos and any(c.free for n in l for _,_,c in n.loops): ex.append((I,l))
        return r
for I,r in enumerate(T):
    if 'text' not in r: continue
    W.reset(); W.COUNT.clear(); _,s=W.parse(r['text']); k=B(W.at_most); m={}; n0=len(ex)
    for st in s: k.value(st[1],m)
    left[len(ex)>n0]+=1
print(left, sorted({i for i,_ in ex},key=lambda i:len(T[i]['text']))[:20])
for i,l in ex:
    if i in map(int,sys.argv[1:]):
        print('##',i)
        for n in l: print('  ',n.q,[(a,txt(b,1),txt(c,1)) for a,b,c in n.loops],'|',txt(n.body,1)[:260])
