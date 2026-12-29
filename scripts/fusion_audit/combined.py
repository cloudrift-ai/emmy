"""The two halves of the stored-kernel sample and the form kernels in one table."""
import collections, json
H="./h/"; c=collections.Counter(); N=("decided","decided+digits","decided+cuts","all","noshort+digits")
for p in (0,1):
    a,b=(json.load(open(f"{H}{q}_s{p}.json"))["rows"] for q in "oq")
    for x,y in zip(a,b):
        for w in ("given","new","old"):
            if not x[w]["built"]: c["stored",x["kind"],w,"nb"]+=1; continue
            c["stored",x["kind"],w,"n"]+=1; c["stored",x["kind"],w,"nest"]+=x[w]["nest"]; c["stored",x["kind"],w,"dnest"]+=x[w]["digits"]
            for s,v in {**x[w]["keys"],**y[w]["keys"]}.items(): c["stored",x["kind"],w,s,v]+=1
for x in json.load(open(H+"o_forms.json"))["rows"]:
    for w in ("given","new","old"):
        if not x[w]["built"]: c["forms",x["kind"],w,"nb"]+=1; continue
        c["forms",x["kind"],w,"n"]+=1; c["forms",x["kind"],w,"nest"]+=x[w]["nest"]; c["forms",x["kind"],w,"dnest"]+=x[w]["digits"]
        for s,v in x[w]["keys"].items(): c["forms",x["kind"],w,s,v]+=1
for src in ("stored","forms"):
    kinds=sorted({k[1] for k in c if k[0]==src}); S=[s for s in (*N,"every") if any(k[0]==src and s in k for k in c)]
    print(f"\n{src}: one / two / refused\n{'kind':43}{'way':6}{'n':>5}{'nest':>6}{'digit':>6}"+"".join(f"{s:>16}" for s in S))
    for w in ("given","new","old"):
        for k in kinds+["ALL"]:
            g=lambda *z: sum(c[(src,q,w)+z] for q in (kinds if k=="ALL" else [k]))
            print(f"{k:43}{w:6}{g('n'):5}{g('nest'):6}{g('dnest'):6}"+"".join(f"{g(s,'one')}/{g(s,'two')}/{g(s,'refused')}".rjust(16) for s in S)+(f"  not built {g('nb')}" if g('nb') else ""))
