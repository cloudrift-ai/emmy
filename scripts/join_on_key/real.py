"The guard: the branch's own key of each written body against the stored kernel's."
import json,sys,collections
from newkey import keyall
from rt import bufs
if __name__=='__main__':
    A=json.load(open(__import__('os').environ.get('REAL','new-stored.json'))); B=json.load(open(sys.argv[2])); R=[r for r in json.load(open(sys.argv[1])) if 'body' in r]
    X=keyall([dict(body=r['body'],buffers=bufs(B[r['at']]['text'])) for r in R]); out={}
    for r,x in zip(R,X): out[r['at']]='SAME' if x.get('text')==A[r['at']]['text'] else x.get('refused') or 'OTHER'
    print(collections.Counter(out.values())); json.dump(out,open(sys.argv[3],'w')); print([i for i,v in out.items() if v!='SAME' and next(r for r in R if r['at']==i)['back']=='SAME'][:60])
