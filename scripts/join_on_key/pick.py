# pick.py <kernel.json|rms>: a greedy compile with nothing measured; every kernel-set fork's arms with the placement
# prior's price and the fold rounds of the kernels each leaves (a named size counted 16), and the kernels picked
import sys,json,os,logging
os.environ['EMMY_TUNE_DB']=os.environ['PICKDB']
from emmy.compiler.graph import Graph
import emmy.compiler.ir.loop.ir
from emmy.compiler.context import Context
from emmy.compiler.ir.stmt import Accum, Loop
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.fork import leaf_knobs
from emmy.compiler.pipeline.pipeline import _is_structural_option
from emmy.compiler.pipeline.search.db import SearchDB
from emmy.compiler.pipeline.search.inventory import KernelInventory
from emmy.compiler.pipeline.search.policy import greedy
from emmy.compiler.wire import kernel_tile
def size(a):
    e=a.extent; return e.as_static() if e.is_static else 16
def work(t):
    grid={a.name:size(a) for a in t.place.free}; folds=0
    def walk(stmts,n):
        nonlocal folds
        for s in stmts:
            if isinstance(s,Loop): walk(s.body,n if s.axis.name in grid else n*size(s.axis))
            elif s.nested():
                for c in s.nested(): walk(c,n)
            elif isinstance(s,Accum): folds+=n
    g=1
    for v in grid.values(): g*=v
    walk(t.loop_body,g); return folds
def rounds(option,root):
    if not _is_structural_option(option): return [work(root)]
    return [work(n.op) for n in greedy._leaf_graph(option).nodes.values() if isinstance(n.op,TileOp)]
import emmy.compiler.pipeline.passes.tile._row as row
real=greedy.kernel_set_ranking
class Heard:
    def __init__(s,p): s.p=p; s.scores=None
    def mean_scores_features(s,f): s.scores=list(s.p.mean_scores_features(f)); return s.scores
def ranked(fp,prior,failed):
    leaves=fp.flat(); h=Heard(prior) if prior else None; out=real(fp,h,failed)
    if len(leaves)>1 and h and h.scores:
        print(f'FORK {fp.node_id} grid {[str(a.extent) for a in fp.root_op.place.free]} rounds {work(fp.root_op):.3g} arms {len(leaves)}',flush=True)
        rows=sorted(zip(h.scores,range(len(leaves))))
        for sc,i in rows:
            r=rounds(leaves[i],fp.root_op); k={a:b for a,b in leaf_knobs(leaves[i]).items() if a.startswith(('PLACE','REDUCE','LAYOUT'))}
            print(f"   {'PICK' if leaves[i] is out[0] else '    '} {sc:9.4f} rounds {sum(r):.3g} kernels {len(r)} {k if _is_structural_option(leaves[i]) else 'KEEP WHOLE'}",flush=True)
    return out
greedy.kernel_set_ranking=ranked
realr=greedy._route_candidates
def routed(fp,db):
    out=realr(fp,db)
    if db is not None and db.has_perf(fp.ctx):
        own=fp.root_op.identity_key(with_io=True); has=db._conn.execute('select 1 from kernel where exact_identity=?',(own,)).fetchone()
        tw=None if has or not hasattr(db,'same_as') else db.same_as(fp.root_op)
        said='its own stored row' if has else 'a stored kernel by its key '+str(tw)[:90] if tw else 'no stored kernel'
        arms=[(('KEEP WHOLE' if not _is_structural_option(o) else {a:b for a,b in leaf_knobs(o).items() if a.startswith(('PLACE','REDUCE'))}),round(u,3)) for o,u in out]
        print(f"EVIDENCE at {fp.node_id} {fp.root_op.name}: {said}; measured arms {arms}",flush=True)
    return out
greedy._route_candidates=routed
# pick.py stored|new ID, or norm ROWS (json of a graph's shape) stored|new : the stored body or the written one
sys.path[:0]=['/private/tmp/claude-501/s/080588337561/scratchpad/tip3']
from side import doc,with_body,named,Kernel,percell,rootnode
if sys.argv[1]=='norm':
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline import LOOP_PASSES
    import re
    from emmy.compiler.pipeline.search.bench_record import kernel_row
    n="{0} * torch.rsqrt(({0} * {0}).mean(-1, keepdim=True))"; sh=tuple(json.loads(sys.argv[2]))
    g,_,_=graph_from_code(f"(lambda a: {n.format('a')})(torch.randn{sh})")
    if sys.argv[3]=='new':
        o=Pipeline.build(LOOP_PASSES+['tile/lift']).run(g); t=[(o,x) for x in o.nodes.values() if isinstance(x.op,TileOp)]; assert len(t)==1
        k=kernel_row(t[0][1].op.with_io(*t[0])); w=k.loop_ir
        print([ (x['op'],list(x)) for x in w['nodes']])
        body=open(sys.argv[4]).read(); g=with_body(Kernel(loop_ir=w,formed=True),body).program({})
else:
    i=int(sys.argv[2]); k=doc.kernels[i]; g=(Kernel(loop_ir=k.loop_ir,formed=True) if sys.argv[1]=='stored' else with_body(k,named(i))).program({})
from emmy.compiler.ir.loop.ir import LoopOp
b=[x.op.body for x in g.nodes.values() if isinstance(x.op,LoopOp)]
def inbody(body):
    tot=0
    def walk(ss,n):
        nonlocal tot
        for s in ss:
            if isinstance(s,Loop): e=s.axis.extent; walk(s.body,n*(e.as_static() if e.is_static else 16))
            elif s.nested():
                for c in s.nested(): walk(c,n)
            elif isinstance(s,Accum): tot+=n
    from emmy.compiler.ir.stmt import written_out
    walk(written_out(body),1); return tot
for x in b: print('BODY rounds %.4g'%inbody(x))
heard=lambda parent,arm,pieces,ids: print('TAKEN',arm,'->',[f'{work(p):.3g}' for p in pieces if isinstance(p,TileOp)],flush=True)
db=SearchDB.for_compile(__import__('emmy.config',fromlist=['x']).tune_db_path()); ctx=Context.from_target((12,0),gpu_name=os.environ['Q2_GPU'])
P=CUDA_PASSES if os.environ.get('WHOLE') else CUDA_PASSES[:CUDA_PASSES.index('tile/cut')+1]  # the kernel set is decided ahead of any schedule
P=P[P.index('tile/lift'):] if not os.environ.get('FUSE') and not (sys.argv[1]=='norm' and sys.argv[3]!='new') else P  # a written body goes to the lift as it is
print('passes',P[:3],'...')
out=Pipeline.build(P).with_strategies(KernelInventory(on_routing=heard)).run(g,ctx=ctx,db=db)
print('rows in the tune DB', db._conn.execute('select count(*) from perf').fetchone()[0])
tot=0
for n in out.nodes.values():
    t=n.op if isinstance(n.op,TileOp) else kernel_tile(n.op) if type(n.op).__name__=='CudaOp' else None
    if t is not None: w=work(t); tot+=w; print('KERNEL',n.id,[str(a.extent) for a in t.place.free],f'rounds {w:.3g}',{k:v for k,v in dict(n.op.knobs or {}).items() if k.startswith(('TILE','REDUCE','WORK'))})
print(f'TOTAL {tot:.4g}')
