"The table: every kernel with a key, from the body written before or again, keyed on the tip."
import json,sys,collections
from newkey import keyall
from rt import bufs
if __name__=='__main__':
    X=json.load(open('ach9.st.json')); F={r['at']:r for r in json.load(open('full_eight.json')) if r}; Z=json.load(open('back9.json')); st={int(i):v for i,v in Z['state'].items()}
    N={r['at']:r for r in map(json.loads,open('q9.jsonl'))}; W=[r for r in N.values() if 'body' in r]; B=keyall([dict(body=r['body'],buffers=bufs(X[r['at']]['text'])) for r in W],workers=4,secs=40)
    end={}
    for i,x in enumerate(X):
        if 'text' in x: end[i]=st[i] if st.get(i)=='SAME' and i not in N else 'not written: '+N[i]['no'][:30] if i in N and 'no' in N[i] else 'not tried again'
    for r,b in zip(W,B): end[r['at']]='SAME' if b.get('text')==X[r['at']]['text'] else b.get('refused') or 'OTHER'; r['text']=b.get('text')
    json.dump(dict(end=end,back={r['at']:r for r in W}),open('see9.json','w'))
    c=collections.defaultdict(list)
    for i,v in end.items(): c[v].append(i)
    for k,v in sorted(c.items(),key=lambda a:-len(a[1])): print(len(v),k,v if len(v)<70 else '')
