"Fresh kernels of the golden's programs: body, buffers, shapes, and the stored kernel of the same program whose outputs each writes."
import sys,time,json,importlib,signal,collections
F=importlib.import_module('emmy.compiler.pipeline.search.golden.format'); R=importlib.import_module('emmy.compiler.pipeline.search.golden.restamp')
from emmy.compiler.context import Context
from emmy.compiler.specialize import specialize_program
import emmy; assert '/scratchpad/fresh/' in emmy.__file__
P='emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json'; part,of=int(sys.argv[1]),int(sys.argv[2])
doc=F.GoldenFile.load(P) if hasattr(F.GoldenFile,'load') else F.load(P); ctx=Context.from_target(tuple(doc.compute_cap),gpu_name=doc.gpu_name or None)
T=collections.defaultdict(list)
for k in doc.targets(): T[(k.traced,tuple(sorted(k.bindings.items())))].append(k)
G=sorted(T.items(),key=lambda x:len(json.dumps(doc.programs[x[0][0]])))[part::of]
def late(*_): raise TimeoutError
signal.signal(signal.SIGALRM,late); C=collections.Counter()
with open(f'out.{part}.jsonl','w') as f:
    for (at,bind),ks in G:
        signal.alarm(int(sys.argv[3])); t=time.time()
        try:
            lifted=R.lift_targets(specialize_program(doc.program(at),dict(bind)),ctx,origins={})
            for o,tile in lifted.items():
                g=R.definition(tile,traced=at).loop_ir; g=g if isinstance(g,dict) else json.loads(json.dumps(g,default=lambda x:x.__dict__))
                b={n[0]:n[1:3] for x in g['nodes'] for n in x['outputs']}; l=next(x for x in g['nodes'] if x['op']=='loop')
                st=next((k.ref for k in ks if R.wire_writes(k.loop_ir)<=o),None)
                f.write(json.dumps(dict(program=at,stored=st,body=(l['attrs']['body'] if isinstance(l['attrs']['body'],str) else '\n'.join(l['attrs']['body'])).rstrip()+'\n',buffers={n:v[0] for n,v in b.items()},shapes={n:v[1] for n,v in b.items()}))+'\n'); C['kernels']+=1
            C['programs']+=1
        except TimeoutError: C['late']+=1
        except Exception as e:
            C[type(e).__name__+' '+str(e)[:60]]+=1
        finally: signal.alarm(0)
        f.flush()
print(part,dict(C))
