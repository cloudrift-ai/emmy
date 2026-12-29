"The compiler session's pairs of one key with other bodies: in how many of their programs do my fresh kernels have the stored key, and so one body?"
import json,glob,collections
from keyall import keyall
T=json.load(open('stored-texts.json')); F=[json.loads(l) for f in sorted(glob.glob('../fresh/out.*.jsonl')) for l in open(f)]
A=keyall([dict(body=k['body'],buffers=k['buffers'],shapes=k['shapes']) for k in F],tag='p6')
s=open('/private/tmp/claude-501/s/887249939262/scratchpad/usable/usable1.out').read(); d=json.JSONDecoder(); i=0; R=[]
while (i:=s.find('{"program"',i))>=0:
    try: o,i=d.raw_decode(s,i); R.append(o)
    except ValueError: i+=1
texts=collections.defaultdict(list)
stored={t['text'] for t in T if 'text' in t}
for k,a in zip(F,A): texts[k['program']].append('text' in a and a['text'] in stored)
c=collections.Counter()
for r in R:
    ds=[f['bodies']['differ'] for f in r['found'] if f.get('bodies') and f['bodies'].get('differ')]
    if not ds: continue
    m=texts.get(r['program']); c[ds[0],'program not lowered here' if m is None else 'all my kernels have a stored key' if all(m) else 'some have' if any(m) else 'none']+=1
print(sum(c.values())); [print(n,k) for k,n in sorted(c.items())]
print('fresh with the key of any stored kernel',sum(sum(v) for v in texts.values()),'of',len(F))
