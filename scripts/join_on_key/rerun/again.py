"""again.py CHECKOUT FOLDER SECONDS PART OF: after a change to write.py: writes part PART of OF of the kernels again with no known body, and says whose key comes back no more."""
import rerun,os,sys,json,time; os.environ['RERUN']=json.dumps(dict(checkout=sys.argv[1],golden='',folder=os.path.abspath(sys.argv[2]))); rerun.ready()
from concurrent.futures import ProcessPoolExecutor as Pool
A={r['at']:r for r in rerun.lines('keys.jsonl') if 'text' in r}; R={r['at']:r for r in rerun.lines('bodies.jsonl')}
if __name__=='__main__':
    seen=set(); ids=[i for i in sorted(A,key=lambda i:len(A[i]['text'])) if R[i].get('back')=='SAME' and not(A[i]['text'] in seen or seen.add(A[i]['text']))]; part,of=map(int,sys.argv[4:6]); ids=ids[part::of]; t=time.time(); n=same=0; bad=[]; other=[]
    from concurrent.futures import as_completed
    with Pool(4) as p:
        F={p.submit(rerun.written,(i,A[i]['text'],None)):i for i in ids}
        for f in as_completed(F):   # stops at the first that ends after the time
            i=F[f]; r=f.result(); n+=1
            if r.get('back')!='SAME': bad.append((i,r.get('back'),r.get('no'),R[i].get('how'))); print('worse',bad[-1],flush=True)
            elif r['body']!=R[i]['body']: other.append(i)
            if time.time()-t>float(sys.argv[3]): break
        print(n,'of',len(ids),'written again;',len(bad),'worse;',len(other),'another text with the same key:',other[:40],flush=True); [q.kill() for q in p._processes.values()]; os._exit(0)
