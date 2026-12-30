"ap.py OUT ids : one kernel written with no shared loop (APART=1) or by joining, and keyed; one process for each"
import json,sys,time,newkey as N,gr9
from rt import bufs
X=json.load(open('ach9.st.json')); i=int(sys.argv[2]); r=gr9.go((i,X[i]['text']))
if 'no' in r: print(i,'no',r['no']); sys.exit()
N.init(); t=time.time(); b=N.one((dict(body=r['body'],buffers=bufs(X[i]['text'])),1<<22)); r['text']=b.get('text'); r['back']='SAME' if b.get('text')==X[i]['text'] else b.get('refused','OTHER'); print(i,r['back'],'key',round(time.time()-t,1),'lines',r['body'].count('\n'),flush=True); json.dump(r,open(f'{sys.argv[1]}.{i}.json','w'))
