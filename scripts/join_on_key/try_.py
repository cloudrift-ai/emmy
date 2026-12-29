import json,collections,sys,time,traceback
import write as W
from keyall import keyall
def run(T,only=None,limit=40,tag='x'):
    "Writes each text, keys what was written, and compares: a verdict for each"
    out=[None]*len(T); K=[];at=[]; t0=time.time()
    for i,r in enumerate(T):
        if only is not None and i not in only: continue
        if 'text' not in r: out[i]=('no key',); continue
        try:
            p=W.write(r['text']); b=p.text()
        except W.No as e: out[i]=('not written: '+str(e),); continue
        except Exception as e:
            tb=traceback.extract_tb(sys.exc_info()[2])[-1]; out[i]=('CRASH %s %s:%d'%(type(e).__name__,tb.name,tb.lineno),str(e)[:80]); continue
        bufs={l:t for l,(t,_) in p.bufs.items()}; shapes={}
        for l,(_,s) in p.bufs.items(): shapes[l]=[None if x=='?' else int(x) for x in s.split('x')] if s else []
        K.append(dict(body=b,buffers={k:v for k,v in bufs.items() if v!='?'},shapes={k:v for k,v in shapes.items() if v})); at.append((i,p))
    t1=time.time(); R=keyall(K,tag=tag)
    for (i,p),k,r in zip(at,K,R):
        if 'refused' in r: v='refused when read: '+r['refused'].replace('the fingerprint is not told: ','')[:70]
        else: v='SAME' if r['text']==T[i]['text'] else 'other key'
        out[i]=(v,k['body'],r,p)
    return out,(t1-t0,time.time()-t1)
if __name__=='__main__':
    T=json.load(open('stored-texts.json')); only=set(map(int,sys.argv[1:])) or None
    out,t=run(T,only); c=collections.Counter(); ex={}
    for i,o in enumerate(out):
        if o: c[o[0]]+=1; ex.setdefault(o[0],[]).append(i)
    for k,v in c.most_common(): print(v,k,sorted(ex[k],key=lambda i:len(T[i].get('text','')))[:4])
    print(t)
    if only:
        for i in only: print(out[i][1] if len(out[i])>1 else ''); print(out[i][2].get('text',out[i][2]) if len(out[i])>2 else '')
