"The key without its rule for two loops changed over: is a written body still of the stored kernel's key, and does one key of it still give one text?"
import json,glob,collections
import write as W
from keyall import keyall
from run import SET
S=SET.replace('folds=stcx','folds=stc'); T=json.load(open('stored-texts.json')); K=[json.loads(l) for l in open('kernels.jsonl')]
R=[r for r in map(json.loads,open('meas3.jsonl')) if 'body' in r]; B=json.load(open('back.json')); w=[]
for r in R:
    bufs,_=W.parse(T[r['at']]['text']); w.append(dict(body=r['body'],buffers={k:v[0] for k,v in bufs.items() if v[0]!='?'},shapes={k:[None if x=='?' else int(x) for x in v[1].split('x')] for k,v in bufs.items() if v[1]}))
a=keyall([K[r['at']] for r in R],setting=S,tag='x1'); b=keyall(w,setting=S,tag='x2'); c=collections.Counter()
for r,x,y in zip(R,a,b): c['refused' if 'refused' in x or 'refused' in y else 'same' if x['text']==y['text'] else 'other', 'was same' if B[str(r['at'])]=='SAME' else 'was other']+=1
print(dict(c))
F=[json.loads(l) for f in sorted(glob.glob('../fresh/out.*.jsonl')) for l in open(f)]; f=keyall([dict(body=k['body'],buffers=k['buffers'],shapes=k['shapes']) for k in F],setting=S,tag='x3'); at={r['at']:x for r,x in zip(R,a)}; c=collections.Counter()
for k,x in zip(F,f):
    s=at.get(k['stored'])
    if s: c['refused' if 'refused' in x or 'refused' in s else 'one key' if x['text']==s['text'] else 'another key']+=1
print('fresh against stored',dict(c))
