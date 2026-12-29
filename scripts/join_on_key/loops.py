"Outcomes over the stored kernels, and the loops of the written nest beside the stored body's (each call expanded once per set of arguments)."
import json,collections,re
from try_ import run
import root
T=json.load(open('stored-texts.json')); K=[json.loads(l) for l in open('kernels.jsonl')]
def loops(body):
    subs={};cur=None;main=[]
    for l in body.split('\n'):
        m=re.match(r'sub (\w+)\(',l)
        if m: cur=subs.setdefault(m[1],[]); continue
        if l and not l.startswith(' '): cur=None
        (main if cur is None else cur).append(l)
    memo={}
    def count(ls):
        n=0;seen=set()
        for l in ls:
            if re.match(r'\s*for ',l): n+=1
            m=re.search(r'call (\w+)\[(.*?)\]\((.*)\)',l)
            if m and m[0] not in seen:
                seen.add(m[0])
                if m[1] not in memo: memo[m[1]]=0; memo[m[1]]=count(subs.get(m[1],[]))
                n+=memo[m[1]]
        return n
    return count(main),sum(1 for l in body.split('\n') if re.match(r'\s*for ',l))
out,t=run(T,None,tag='l'); c=collections.Counter(); d=collections.Counter(); tot=[0,0,0]; worse=[]
for i,o in enumerate(out):
    v=o[0]
    if v=='other key':
        x,y=root.causes(T[i]['text'],o[2]['text'])
        v='other key: a rounding of a rounded number' if x and all(e.startswith('round to') for e in x) and not y else 'other key: the rest'
    c[v]+=1
    if len(o)>3:
        a,b=loops(K[i]['body']); w=o[3].loops; tot[0]+=a; tot[1]+=b; tot[2]+=w; d[(w>a)-(w<a)]+=1
        if w>a: worse.append((w-a,i))
for k,v in c.most_common(): print(v,k)
print('loops expanded/textual/written',tot,'fewer/equal/more',d[-1],d[0],d[1],sorted(worse)[-6:],t)
