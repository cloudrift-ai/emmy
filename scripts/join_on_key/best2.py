"best2.py A.json B.json OUT : of two bodies of a kernel the one with fewer loops, then the smaller volume (loops only, no operations); B on a tie."
import json,sys,re,collections
from cost import cost,val
def trips(body):
    "Definition A: the trips of the loops, each loop counted once at its own range times those around it that it is nested in is B; here the ranges alone, summed over the nests."
    return cost(body)[0]
L=lambda f:{r['at']:r for r in json.load(open(f))}
a,b=L(sys.argv[1]),L(sys.argv[2]); out=[]; c=collections.Counter()
for i in sorted(set(a)|set(b)):
    x,y=a.get(i),b.get(i)
    if not x or 'cost' not in x: out.append(y); c['only second']+=1; continue
    if not y or 'cost' not in y: out.append(x); c['only first']+=1; continue
    kx,ky=(x['cost'][2],trips(x['body'])),(y['cost'][2],trips(y['body']))
    out.append(x if kx<ky else y); c['first' if kx<ky else 'second' if ky<kx else 'tie']+=1
json.dump(out,open(sys.argv[3],'w')); print(c, collections.Counter(r.get('back') for r in out if r))
