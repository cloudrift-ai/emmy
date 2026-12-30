"piece.py ID CUTNAME : the pieces of one cut of the written body, and each piece written again from its own key"
from side import *
import write as W, least as M
from emmy.compiler.pipeline.search.bench_record import kernel_row
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey
import importlib
def size(a): e=a.extent; return e.as_static() if e.is_static else 16
from emmy.compiler.ir.stmt import Accum,Loop
def work(t):
    grid={a.name:size(a) for a in t.place.free}; f=0
    def walk(ss,n):
        nonlocal f
        for s in ss:
            if isinstance(s,Loop): walk(s.body,n if s.axis.name in grid else n*size(s.axis))
            elif s.nested():
                for c in s.nested(): walk(c,n)
            elif isinstance(s,Accum): f+=n
    g=1
    for v in grid.values(): g*=v
    walk(t.loop_body,g); return f
def again(p,ids=(2,)):
    "The tile of `p` written again from its key."
    k=KernelKey.of(p); bufs=p.canonical_buffers(); m={'b%s'%l:n for n,l in zip(bufs,k.labels) if l is not None}; z={'N%d'%(j+1):n for j,n in enumerate(k.sizes)}
    b=W.write(k.text,M.Least(ids)).text(); b=re.sub(r'\b[bN]\d+\b',lambda x:m.get(x[0]) or z.get(x[0]) or x[0],b)
    from dataclasses import replace
    from emmy.compiler.ir.stmt import parse_body
    from emmy.compiler.pipeline.passes.tile._row import lift_kernel, io_shapes
    return lift_kernel(replace(p.loop,body=parse_body(b)),shapes=io_shapes(p)),b
if __name__=='__main__':
    i=int(sys.argv[1]); g,n=rootnode(with_body(doc.kernels[i],named(i))); t=n.op.with_io(g,n); print('whole',work(t),[str(a.extent) for a in t.place.free])
    for name,ps in cuts_of(t,n,g):
        if name!=sys.argv[2]: continue
        for p,_,_ in ps:
            q,b=again(p); print('piece %.3g'%work(p),[str(a.extent) for a in p.place.free],'written again %.3g'%work(q),[str(a.extent) for a in q.place.free],'')
            if len(sys.argv)>3: print(p.loop_body,'\n--\n'+b)
