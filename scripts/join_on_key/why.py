import json,re,collections
A=json.load(open('ach1.st.json')); F=json.load(open('ach1.fr.json')); L=json.load(open('cause.json'))['left']
FR=[json.loads(l) for n in range(6) for l in open('../../fresh/out.%d.jsonl'%n)]; K=[json.loads(l) for l in open('../kernels.jsonl')]
def kinds(t):
    c=collections.Counter()
    for l in t.split('\n'):
        m=re.match(r'v\d+ = (.*)$',l)
        if m: e=re.sub(r'v\d+|b\d+','_',m[1]); c[e if re.match(r'[a-z]',e) and len(e)<44 else 'sum/product']+=1
        elif l.startswith('store'): c['store']+=1
    return c
for i,s in L:
    a,b=F[i]['text'],A[s]['text']; x,y=kinds(a),kinds(b); d1={k:v for k,v in (x-y).items() if k!='sum/product'}; d2={k:v for k,v in (y-x).items() if k!='sum/product'}
    print(i,s,'bufs',a.count('\nb')+1,b.count('\nb')+1,'fresh+',str(d1)[:170],'stored+',str(d2)[:170])
