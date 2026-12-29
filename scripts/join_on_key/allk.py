"Keys of the stored and of the fresh kernels: allk.py OUT (ALT, SCRATCH_WHOLE in the environment)."
import json,sys,time,collections
from newkey import keyall
if __name__=='__main__':
    K=[json.loads(l) for l in open('../kernels.jsonl')]; F=[json.loads(l) for n in range(6) for l in open('../../fresh/out.%d.jsonl'%n)]
    t=time.time(); X=keyall(K+F); json.dump(dict(stored=X[:len(K)],fresh=X[len(K):]),open(sys.argv[1],'w'))
    print(sys.argv[1],round(time.time()-t,1),'s',collections.Counter((x.get('refused') or 'key')[:60] for x in X[:len(K)]),'texts',len({x['text'] for x in X[:len(K)] if 'text' in x}),'fresh',sum('text' in x for x in X[len(K):]))
