import json,glob,collections,sys
D=sys.argv[1] if len(sys.argv)>1 else 'tr'; R=list({r['row']:r for r in [json.loads(l) for f in glob.glob(D+'/true.*.jsonl') for l in open(f) if l.endswith('\n')]}.values())
C=collections.defaultdict(list)
def st(x): return 'late' if x.get('error')=='late' else 'error' if x.get('error') else 'no' if x.get('no') else 'off' if x.get('off') else 'ok'
def work(c): return sum(v for k,v in c.items() if k=='fold' or k.startswith('Mma') or 'gmma' in k)
def rel(a,b):
    if a==b: return 'same'
    if not a or not b: return 'one has none'
    q=b/a; return 'same' if abs(q-1)<.02 else 'more' if q>1 else 'less'
for r in R:
    a,b=r['stored'],r['new']; w=rel(a['whole'].get('fold',0),b['whole'].get('fold',0)) if 'whole' in a and 'whole' in b else '?'
    s=rel(work(a['row']),work(b['row'])) if 'row' in a and 'row' in b else '?'
    r['v']=(st(a),st(b),w,s,'text' if a.get('text') and a.get('text')==b.get('text') else ''); C[r['v']].append(r)
print(len(R),'rows',len({r['at'] for r in R}),'kernels')
for k,v in sorted(C.items(),key=lambda x:-len(x[1])): print(len(v),len({r['at'] for r in v}),k,[r['at'] for r in v][:10])
