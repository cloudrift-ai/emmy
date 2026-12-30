"The bodies already written, keyed on the tip: which come back with the stored kernel's key, and which are to be written again."
import json,sys,collections
from newkey import keyall
from rt import bufs,show
if __name__=='__main__':
    X=json.load(open('ach9.st.json')); A=json.load(open('ach8.st.json')); F={r['at']:r for r in json.load(open('full_eight.json')) if r}
    ids=[i for i,x in enumerate(X) if 'text' in x]; old=[F[i] for i in ids if i in F and 'body' in F[i]]
    B=keyall([dict(body=r['body'],buffers=bufs(X[r['at']]['text'])) for r in old],workers=4)
    st={r['at']:('SAME' if b.get('text')==X[r['at']]['text'] else b.get('refused') or 'OTHER') for r,b in zip(old,B)}
    moved=[i for i in ids if A[i].get('text')!=X[i]['text']]
    print('old bodies',len(old),collections.Counter(st.values()))
    again=sorted(set(moved)|{i for i in ids if st.get(i)!='SAME'}); json.dump(dict(state=st,again=again,moved=moved),open('back9.json','w'))
    print(len(again),'again; moved and yet same',sum(st.get(i)=='SAME' for i in moved)); print('was same, now not, text not moved',[(i,st[i]) for i in st if i not in moved and st[i]!='SAME' and F[i]['back']=='SAME'])
    print('was other, now same',[i for i in st if st[i]=='SAME' and F[i]['back']!='SAME']); print('other',[i for i in st if st[i]!='SAME'])
    t=[F[i]['s'] for i in again if i in F]; f=[F[i]['s'] for i in ids if i in F]; print('seconds, again',round(sum(t)),'all',round(sum(f)),'slowest again',sorted(t)[-12:]); print('not written before',[(i,F[i]['no'][:30],F[i]['s']) for i in ids if i in F and 'no' in F[i]])
    print('text has f16 math, not again',sum('f16' in X[i]['text'] and i not in again for i in ids))
