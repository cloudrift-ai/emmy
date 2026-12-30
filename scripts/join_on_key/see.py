import importlib,sys
T=importlib.import_module('true'); from side import *
i=int(sys.argv[1]); s=sys.argv[2]; row=[r for r in doc.rows if r.kernel==i and r.measurements][0]; k=doc.kernels[i] if s=='stored' else with_body(doc.kernels[i],T.B[str(i)]['body'])
g=T.isolated_program(doc,k,row.bindings) if s=='stored' else k.program(row.bindings)
print(row.knobs,row.bindings)
o=T.run(g,row,'tile/lift'); [t]=[n.op for n in o.nodes.values() if isinstance(n.op,TileOp)]; print('LIFTED',[(a.name,str(a.extent)) for a in t.place.free]); print(t.loop_body)
if len(sys.argv)<4:
    g=T.isolated_program(doc,k,row.bindings) if s=='stored' else k.program(row.bindings); o=T.run(g,row,'lowering/kernel')
    for n in o.nodes.values():
        if hasattr(n.op,'body') and type(n.op).__name__=='KernelOp': print('KERNEL'); print(str(n.op.body))
