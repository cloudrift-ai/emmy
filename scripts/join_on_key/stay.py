"What comes back under another key: is the key of what is written from that one again the same? stay.py FULL"
import json,sys,newkey,rt,collections,os
from rt import trip,bufs
if __name__=='__main__':
    R=[r for r in json.load(open(sys.argv[1])) if r.get('back') not in ('SAME',None)]; A=json.load(open(os.environ['KEYS']))
    from newkey import keyall
    ids=[r['at'] for r in R]; T={i:A[i] for i in ids}; body={r['at']:r['body'] for r in R}; left=ids
    for turn in range(1,6):
        B=dict(zip(left,keyall([dict(body=body[i],buffers=bufs(T[i]['text'])) for i in left])))
        C=trip(B,left,'stay.json'); done=[r['at'] for r in C if r.get('back')=='SAME']; no=[(r['at'],r['no']) for r in C if 'no' in r]
        print('written again',turn,'stays',len(done),done,'not written',no,flush=True)
        body={r['at']:r['body'] for r in C if 'body' in r}; T=B; left=[r['at'] for r in C if r.get('back')not in('SAME',None)]
        if not left: break
    print('still moves',left)
