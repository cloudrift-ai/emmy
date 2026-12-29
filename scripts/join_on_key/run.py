import json,subprocess,sys,os
S='/private/tmp/claude-501/s/080588337561/scratchpad/'
B=S+'fpt/target/release/fpt'
SET='over=free,sizes=free,plain=1,symbols=1,roles=1,one=1,whole=1,folds=stcx,digits=1'
def texts(bodies,setting=SET,bufs=None,timeout=100):
    f=S+'w/tmp.%d.jsonl'%os.getpid()
    with open(f,'w') as h:
        for i,b in enumerate(bodies):
            k=dict(at=i,body=b,buffers=(bufs[i][0] if bufs else {}),shapes=(bufs[i][1] if bufs else {}))
            h.write(json.dumps(k)+'\n')
    p=subprocess.run([B,'text',f,setting],capture_output=True,text=True,timeout=timeout)
    if p.returncode: print(p.stderr[-2000:])
    out=[];cur=[]
    for l in p.stdout.split('\n'):
        if l.startswith('{"'):
            r=json.loads(l); out.append(('refused',r['refused']) if 'refused' in r else ('ok','\n'.join(cur).strip())); cur=[]
        else: cur.append(l)
    return out
if __name__=='__main__':
    for b in open(sys.argv[1]).read().split('---\n'):
        print(b); r=texts([b]); print('=>',r[0][0]); print(r[0][1]); print()
