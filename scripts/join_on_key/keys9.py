"The stored kernels' keys on the compiler's tip, and which texts moved against the trial key."
import json
from newkey import keyall
if __name__=='__main__':
    K=[json.loads(l) for l in open('../kernels.jsonl')]; print(K[0].keys())
    X=keyall([dict(body=k['body'],buffers=k.get('buffers',{})) for k in K],workers=4,secs=30); json.dump(X,open('ach9.st.json','w'))
    A=json.load(open('ach8.st.json')); import collections
    print(collections.Counter(x.get('refused','key')[:90] for x in X))
    d=[i for i,(a,x) in enumerate(zip(A,X)) if a.get('text')!=x.get('text')]; print(len(d),'moved',d[:80]); print('distinct',len({x['text'] for x in X if 'text' in x}))
    print([(i,x['refused'][:70]) for i,x in enumerate(X) if 'refused' in x])
