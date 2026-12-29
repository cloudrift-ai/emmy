"Stored kernels with one loop turned, shifted or cut in two: one key gives one written text."
import json,re,collections,sys,random
from keyall import keyall
import write as W
src=open("/Users/dikobraz/Library/Application Support/Claude/side-session-notes/local_b28c4e22-5372-4d3f-bc09-c9b2e1d08d70/symbolic-key/harness/respell.py").read()
R=random.Random(1); exec(src[src.index('FOLD='):src.index('rows=[]')])
K=[json.loads(l) for l in open('kernels.jsonl')]; T=json.load(open('stored-texts.json')); rows=[]
for k in K:
    if k['at']==676 or 'text' not in T[k['at']]: continue
    for w,t in ways(k['body']).items(): rows.append((k['at'],w,t))
D=keyall([dict(body=t,buffers=K[i]['buffers'],shapes=K[i]['shapes']) for i,_,t in rows],tag='rs'); c=collections.Counter(); memo={}
def wr(t):
    if t not in memo:
        try: memo[t]=W.write(t).text()
        except W.No: memo[t]=None
    return memo[t]
for (i,w,t),r in zip(rows,D):
    if 'refused' in r: v='refused'
    elif r['text']!=T[i]['text']: v='two keys'
    else: a=wr(T[i]['text']); v='not written' if a is None else 'one key, one written text' if a==wr(r['text']) else 'ONE KEY TWO TEXTS'
    c[w,v]+=1
print(len(rows)); [print(k,v) for k,v in sorted(c.items())]
