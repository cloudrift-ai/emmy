"One written body for each stored kernel whose key it has, under the stored kernel's own names."
import json,re,glob
A8,A9=(json.load(open(f)) for f in('ach8.st.json','ach9.st.json')); E=json.load(open('final9.json')); F={r['at']:r for r in json.load(open('full_eight.json')) if r}
new={}
for r in map(json.loads,open('q9.jsonl')): new[r['at']]=r
for r in json.load(open('gr9all.json')): new.setdefault(r['at'],r)
for f in glob.glob('ap.*.json'):
    r=json.load(open(f))
    if E['how'].get(str(r['at']))=='apart': new[r['at']]=r
def named(a,b):
    m={'b%s'%l:n for n,l in a['labels'].items() if l is not None}; z={'N%d'%(j+1):n for j,n in enumerate(a['sizes'])}
    return re.sub(r'\b[bN]\d+\b',lambda x:m.get(x[0]) or z.get(x[0]) or x[0],b)
out={}
for i,v in E['end'].items():
    j=int(i)
    if v!='SAME': continue
    r,a=(new[j],A9[j]) if j in new and 'body' in new[j] else (F[j],A8[j]); out[i]=dict(body=named(a,r['body']),how=E['how'][i])
json.dump(out,open('bodies9.json','w')); print(len(out))
