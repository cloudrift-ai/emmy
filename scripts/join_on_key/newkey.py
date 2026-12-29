"Keys by the compiler branch's own `labelled_key`, many at once: a pool of processes, a kernel over its time refused."
import sys,json,os,signal,multiprocessing as mp
N='/private/tmp/claude-501/s/080588337561/scratchpad/new'
def init():
    sys.path.insert(0,N); os.environ['EMMY_TUNE_DB']='/private/tmp/claude-501/s/080588337561/scratchpad/x.db'; os.environ['EMMY_GOLDEN_FILE']=''
    global ir; import importlib.util
    sp=importlib.util.spec_from_file_location('emmy_ir',(os.environ.get('ALT') or N+'/emmy')+'/emmy_ir.cpython-312-darwin.so'); ir=importlib.util.module_from_spec(sp); sp.loader.exec_module(ir)
    import warnings; warnings.simplefilter('ignore')
LIMIT=None
def one(a):
    k,limit=a
    try: b=ir.parse_body(k['body'])
    except BaseException as e: return dict(refused='not a body: '+str(e)[:150])
    try:
        h,t,l,s=ir.labelled_key(b,limit,k.get('buffers',{})); return dict(key=h,text=t,labels=l,sizes=s)
    except BaseException as e: return dict(refused=str(e)[:200])
def keyall(ks,limit=1<<22,workers=6,secs=20,tag=''):
    out=[None]*len(ks)
    with mp.get_context('spawn').Pool(workers,init) as p:
        rs=[p.apply_async(one,((k,limit),)) for k in ks]; bad=0
        for i,r in enumerate(rs):
            try: out[i]=r.get(secs if bad<workers else 1)
            except mp.TimeoutError: out[i]=dict(refused='TIMEOUT'); bad+=1
        p.terminate()
    return out
