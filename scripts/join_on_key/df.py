"The lines by which two texts differ, each value spelled out to a depth."
import json,sys,re
def tree(t):
    V={}; st=[]
    for l in t.split('\n'):
        if re.match(r'v\d+ = ',l): a,e=l.split(' = ',1); V[a]=e
        elif l.startswith('store'): st.append(l)
    return V,st
import hashlib
def hashes(V):
    "The hash of each value, its terms and factors in no order, and a sum in a product up to its sign."
    from fractions import Fraction as Q
    H={}; N={}   # N: node name -> (hash, sign) for a sum in a product
    md=lambda x:hashlib.md5(x.encode()).hexdigest()[:10]
    def sum_(e,g=1):
        ts=[]
        for p in e.split(' + '):
            q=Q(g); fs=[]
            for f in p.split('*'):
                if f[0]=='v':
                    a,_,k=f.partition('^'); k=int(k or 1)
                    if a in N: h,s=N[a]; q*=s**k
                    else: h=H.get(a,a)
                    fs.append((h,k))
                else: q*=Q(f)
            ts.append(str(sorted(fs))+str(q))
        return md('+'.join(sorted(ts)))
    for a,e in V.items():
        if e[0] in 'v-0123456789': H[a]=sum_(e)
        elif e[0]=='(':
            v=V[e[1:-1]]; x,y=sum_(v),sum_(v,-1); N[a]=(min(x,y),1 if x<=y else -1); H[a]=md('('+H[e[1:-1]]+')')
        else:
            parts=re.sub(r'v\d+',lambda m:H.get(m[0],m[0]),e)
            if e.startswith(('greatest(','equal(')): i=parts.index('('); parts=parts[:i]+str(sorted(re.split(r'[,;] ',parts[i+1:-1])))
            H[a]=md(parts)
    return H
def diff(x,y):
    (V,s),(U,r)=tree(x),tree(y); H,G=hashes(V),hashes(U); hv,gv=set(H.values()),set(G.values())
    def new(V,H,o): return [a+' = '+V[a] for a in V if H[a] not in o]
    return new(V,H,gv),new(U,G,hv),[a for a in s],[a for a in r]
if __name__=='__main__':
    A=json.load(open(__import__('os').environ.get('KEYS','new-stored.json'))); R={r['at']:r for r in json.load(open(sys.argv[1]))}
    for i in map(int,sys.argv[2:]):
        r=R[i]; print('=====',i,r.get('back')); 
        if not r.get('text'): continue
        a,b,s,t=diff(A[i]['text'],r['text']); print('\n'.join('  - '+x[:200] for x in a[:7])); print('\n'.join('  + '+x[:200] for x in b[:7]))
        if s!=t and not a: print(s,t)
