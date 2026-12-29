# keys of many kernels at once: chunks in parallel, a chunk that is too slow is split, so one slow kernel costs a few seconds
import json,subprocess,os,concurrent.futures as F
from run import B,SET
def parse(t):
    out={};cur=[]
    for l in t.split('\n'):
        if l.startswith('{"'):
            r=json.loads(l); out[r['at']]=dict(refused=r['refused']) if 'refused' in r else dict(text='\n'.join(cur).strip()); cur=[]
        else: cur.append(l)
    return out
def keyall(ks,setting=SET,workers=6,limit=6,tag='x'):
    ks=[dict(at=i,body=k['body'],buffers=k.get('buffers',{}),shapes=k.get('shapes',{})) for i,k in enumerate(ks)]
    n=[0]
    def go(part):
        n[0]+=1; f=f'tmp.{os.getpid()}.{tag}.{n[0]}.jsonl'
        open(f,'w').write('\n'.join(map(json.dumps,part))+'\n')
        try:
            r=parse(subprocess.run([B,'text',f,setting],capture_output=True,text=True,timeout=limit).stdout)
        except subprocess.TimeoutExpired as e: r=parse((e.stdout or b'').decode(errors='replace'))
        os.remove(f)
        rest=[k for k in part if k['at'] not in r]
        if rest:
            r[rest[0]['at']]=dict(refused='TIMEOUT or crash') if len(part)==1 or len(rest)<len(part) else None
            if r[rest[0]['at']] is None: del r[rest[0]['at']]; r.update(go(rest[:1]))
            if rest[1:]: r.update(go(rest[1:]))
        return r
    out={}
    chunks=[ks[i:i+25] for i in range(0,len(ks),25)]
    with F.ThreadPoolExecutor(workers) as X:
        for r in X.map(go,chunks): out.update(r)
    return [out[i] for i in range(len(ks))]
