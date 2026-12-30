"The round trip for the kernels named, kept as they come so that a run that is cut off loses nothing."
import json,sys,os,multiprocessing as mp
from rt import go
if __name__=='__main__':
    out=sys.argv[1]; done={json.loads(l)['at'] for l in open(out)} if os.path.exists(out) else set()
    X=json.load(open('ach9.st.json')); ids=[int(i) for i in sys.argv[2:] if int(i) not in done]
    with mp.get_context('spawn').Pool(int(os.environ.get('JOBS','3'))) as p, open(out,'a') as f:
        for r in p.imap_unordered(go,[(i,X[i]['text'],(2,)) for i in ids]): f.write(json.dumps(r)+'\n'); f.flush()
