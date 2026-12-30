"As bodies9.py, with loops of up to 8 trips kept: the bodies of the run before, by the trial key."
import json
from bodies9 import named
A=json.load(open('ach1.st.json')); F={r['at']:r for r in json.load(open('full_free.json')) if r}; print({r.get('back') for r in F.values()})
out={str(i):dict(body=named(A[i],r['body']),how='search') for i,r in F.items() if 'body' in r and str(r.get('back','')).startswith('SAME')}; json.dump(out,open('bodies1.json','w')); print(len(out))
